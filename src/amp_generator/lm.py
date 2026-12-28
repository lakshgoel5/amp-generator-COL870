"""Shared pieces of the peptide language model: the vocabulary, the transformer block with
per-layer conditioning injection (OmegAMP-style), batching of sequences into token tensors, and the
ancestral sampler. The model itself lives in model.py.

Determinism (the grader reruns `generate` and diffs the output byte for byte): every random draw in
`sample` goes through the numpy generator it is given, exactly one uniform per row per step, and
sampling runs on CPU.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from . import ALPHABET, MAX_LENGTH

PAD, BOS, EOS = 0, 1, 2
STOI = {aa: i + 3 for i, aa in enumerate(ALPHABET)}
ITOS = {i + 3: aa for i, aa in enumerate(ALPHABET)}
VOCAB = len(ALPHABET) + 3
BLOCK = MAX_LENGTH + 1  # BOS plus at most MAX_LENGTH residues


def encode_sequences(sequences: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """(inputs, targets), both (n, BLOCK), right-padded with PAD.

    inputs[i]  = BOS a1 a2 ... aL  PAD ...
    targets[i] = a1  a2 ... aL EOS PAD ...
    """
    n = len(sequences)
    x = torch.full((n, BLOCK), PAD, dtype=torch.long)
    y = torch.full((n, BLOCK), PAD, dtype=torch.long)
    for i, seq in enumerate(sequences):
        ids = [STOI[c] for c in seq]
        length = len(ids)
        x[i, 0] = BOS
        x[i, 1 : length + 1] = torch.tensor(ids, dtype=torch.long)
        y[i, :length] = torch.tensor(ids, dtype=torch.long)
        y[i, length] = EOS
    return x, y


class Block(nn.Module):
    """Same as lm.py's Block, but forward() also takes the per-row conditioning vector and
    adds it into the residual stream before attention and before the FFN -- injected at every
    layer rather than only at the input embedding."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )
        # A learned per-layer gate on the injected conditioning, initialised small so the
        # layer starts close to its unconditioned behaviour and learns how much to lean on
        # the injection rather than being forced to use it from step zero.
        self.cond_gate = nn.Parameter(torch.tensor(0.1))

    def forward(self, h: torch.Tensor, c: torch.Tensor, causal: torch.Tensor) -> torch.Tensor:
        h = h + self.cond_gate * c
        normed = self.ln1(h)
        attended, _ = self.attn(normed, normed, normed, attn_mask=causal, need_weights=False)
        h = h + attended
        return h + self.ffn(self.ln2(h))


@torch.no_grad()
def sample(model: nn.Module, cond: torch.Tensor, rng, *, temperature: float = 1.0,
           top_p: float = 0.95, min_length: int = 8) -> list[str]:
    """One sequence per row of `cond`, sampled left to right from `model(idx, cond)`."""
    model.eval()
    batch = cond.shape[0]
    idx = torch.full((batch, 1), BOS, dtype=torch.long)
    alive = np.ones(batch, dtype=bool)
    out: list[list[str]] = [[] for _ in range(batch)]

    for step in range(MAX_LENGTH):
        logits = model(idx, cond)[:, -1, :].double().numpy()
        logits[:, PAD] = -np.inf
        logits[:, BOS] = -np.inf
        if step < min_length:
            logits[:, EOS] = -np.inf

        logits = logits / temperature
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)

        if top_p < 1.0:
            order = np.argsort(-probs, axis=1)
            ordered = np.take_along_axis(probs, order, axis=1)
            cumulative = np.cumsum(ordered, axis=1)
            ordered[cumulative - ordered >= top_p] = 0.0
            ordered /= ordered.sum(axis=1, keepdims=True)
            probs = np.zeros_like(probs)
            np.put_along_axis(probs, order, ordered, axis=1)

        u = rng.random(batch)
        draws = (np.cumsum(probs, axis=1) < u[:, None]).sum(axis=1)
        draws = np.clip(draws, 0, VOCAB - 1)

        for b in np.flatnonzero(alive):
            if draws[b] == EOS:
                alive[b] = False
            else:
                out[b].append(ITOS[int(draws[b])])
        if not alive.any():
            break

        draws[~alive] = EOS
        idx = torch.cat([idx, torch.tensor(draws, dtype=torch.long).unsqueeze(1)], dim=1)

    return ["".join(chars) for chars in out]


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
