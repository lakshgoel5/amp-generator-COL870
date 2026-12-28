"""The peptide language model: a decoder-only transformer conditioned on (length, charge,
hydrophobic-moment) buckets, with the condition vector injected into every layer through a learned
gate (OmegAMP-style) and fixed per-residue physicochemical features added to the token embedding.

`LMConfig` carries every architectural choice, so a checkpoint is just (config, state_dict).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import ALPHABET
from .conditioning import CHARGE_CARD, LENGTH_CARD, MOMENT_CARD
from .descriptors import EISENBERG
from .lm import BLOCK, BOS, PAD, STOI, VOCAB, Block

# Kyte-Doolittle hydrophobicity.
KYTE_DOOLITTLE = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4, "H": -3.2,
    "I": 4.5, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5,
    "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}

# Chou-Fasman (1978) conformational parameters, P(alpha) and P(beta).
CHOU_FASMAN_ALPHA = {
    "A": 1.42, "C": 0.70, "D": 1.01, "E": 1.51, "F": 1.13, "G": 0.57, "H": 1.00,
    "I": 1.08, "K": 1.16, "L": 1.21, "M": 1.45, "N": 0.67, "P": 0.57, "Q": 1.11,
    "R": 0.98, "S": 0.77, "T": 0.83, "V": 1.06, "W": 1.08, "Y": 0.69,
}
CHOU_FASMAN_BETA = {
    "A": 0.83, "C": 1.19, "D": 0.54, "E": 0.37, "F": 1.38, "G": 0.75, "H": 0.87,
    "I": 1.60, "K": 0.74, "L": 1.30, "M": 1.05, "N": 0.89, "P": 0.55, "Q": 1.10,
    "R": 0.93, "S": 0.75, "T": 1.19, "V": 1.70, "W": 1.37, "Y": 1.47,
}

# Zamyatnin (1972) residue volumes, cubic angstroms.
VOLUME = {
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5, "Q": 143.8, "E": 138.4,
    "G": 60.1, "H": 153.2, "I": 166.7, "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9,
    "P": 112.7, "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0,
}
SIDE_CHARGE = {"K": 1.0, "R": 1.0, "H": 0.1, "D": -1.0, "E": -1.0}


def residue_feature_table() -> torch.Tensor:
    """(VOCAB, 6) standardised per-residue scales; special tokens are all zeros."""
    rows = np.array(
        [
            [EISENBERG[a], KYTE_DOOLITTLE[a], SIDE_CHARGE.get(a, 0.0), VOLUME[a],
             CHOU_FASMAN_ALPHA[a], CHOU_FASMAN_BETA[a]]
            for a in ALPHABET
        ]
    )
    rows = (rows - rows.mean(0)) / rows.std(0)
    table = np.zeros((VOCAB, rows.shape[1]), dtype=np.float32)
    for aa, i in STOI.items():
        table[i] = rows[ALPHABET.index(aa)]
    return torch.from_numpy(table)


@dataclass
class LMConfig:
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    dropout: float = 0.1
    cond_cards: tuple[int, ...] = (LENGTH_CARD, CHARGE_CARD, MOMENT_CARD)
    residue_features: bool = False
    cond_injection: str = "per_layer"
    tie_weights: bool = True

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cond_cards"] = list(self.cond_cards)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "LMConfig":
        d = dict(d)
        d["cond_cards"] = tuple(d["cond_cards"])
        return cls(**d)


class PeptideLM(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.tok = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(BLOCK, d)
        self.cond_emb = nn.ModuleList(nn.Embedding(card, d) for card in cfg.cond_cards)
        self.feat_proj = None
        if cfg.residue_features:
            self.register_buffer("feat_table", residue_feature_table(), persistent=False)
            self.feat_proj = nn.Linear(self.feat_table.shape[1], d, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(d, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_layers))
        if cfg.cond_injection == "input":
            for b in self.blocks:
                b.cond_gate.requires_grad_(False)
                b.cond_gate.data.zero_()
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, VOCAB, bias=False)
        if cfg.tie_weights:
            self.head.weight = self.tok.weight
        self.register_buffer(
            "causal", torch.triu(torch.ones(BLOCK, BLOCK, dtype=torch.bool), diagonal=1), persistent=False
        )
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def _cond_vector(self, cond: torch.Tensor) -> torch.Tensor:
        return sum(emb(cond[:, i]) for i, emb in enumerate(self.cond_emb)).unsqueeze(1)

    def hidden(self, idx: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        _, T = idx.shape
        c = self._cond_vector(cond)
        h = self.tok(idx) + self.pos(torch.arange(T, device=idx.device)).unsqueeze(0) + c
        if self.feat_proj is not None:
            h = h + self.feat_proj(self.feat_table[idx])
        h = self.drop(h)
        causal = self.causal[:T, :T]
        for block in self.blocks:
            h = block(h, c, causal)
        return self.ln_f(h)

    def forward(self, idx: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden(idx, cond))

    def loss(self, x, y, cond, label_smoothing: float = 0.0) -> torch.Tensor:
        logits = self(x, cond)
        return F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1), ignore_index=PAD,
                               label_smoothing=label_smoothing)

    def config(self) -> dict:
        return self.cfg.to_dict()


@torch.no_grad()
def embed(model: PeptideLM, sequences: list[str], batch_size: int = 512) -> np.ndarray:
    """Mean-pooled final hidden states with every condition field MASKed."""
    model.eval()
    out = []
    n_fields = len(model.cfg.cond_cards)
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start : start + batch_size]
        width = max(len(s) for s in batch) + 1
        idx = torch.full((len(batch), width), PAD, dtype=torch.long)
        idx[:, 0] = BOS
        for row, seq in enumerate(batch):
            idx[row, 1 : len(seq) + 1] = torch.tensor([STOI[c] for c in seq])
        h = model.hidden(idx, torch.zeros((len(batch), n_fields), dtype=torch.long))
        for row, seq in enumerate(batch):
            out.append(h[row, 1 : len(seq) + 1].mean(dim=0).cpu().float().numpy())
    return np.stack(out)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
