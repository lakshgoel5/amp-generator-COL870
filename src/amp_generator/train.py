"""`uv run train` -- trains PeptideLM (a conditional transformer with OmegAMP-style
per-layer conditioning injection, plus fixed per-residue physicochemical features, see model.py) from scratch on the corpus the grader
supplies, and writes checkpoint/lm.pt + checkpoint/cond.json.

Every argument has a default: the grader invokes this with no flags.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import MAX_LENGTH, MIN_LENGTH
from .conditioning import apply_mask
from .conditioning import fit as fit_conditioning
from .fasta import read_fasta
from .lm import encode_sequences, parameter_count
from .model import LMConfig, PeptideLM


def resolve_device(choice: str) -> torch.device:
    if choice != "auto":
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-fasta", type=Path, default=Path("data/training/training.fasta"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoint"))
    parser.add_argument("--seed", type=int, default=20260910)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--p-mask", type=float, default=0.3)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument(
        "--time-budget", type=float, default=9.0 * 3600.0,
        help="Stop training after this many seconds. The grader kills train at 12h.",
    )
    args = parser.parse_args()

    started = time.monotonic()
    if not args.training_fasta.exists():
        print(f"ERROR: training data not found at {args.training_fasta}", file=sys.stderr, flush=True)
        sys.exit(1)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = resolve_device(args.device)

    sequences = read_fasta(args.training_fasta)
    corpus = [s for s in sequences if MIN_LENGTH <= len(s) <= MAX_LENGTH]
    if not corpus:
        print(f"ERROR: no usable sequences in {args.training_fasta}", file=sys.stderr, flush=True)
        sys.exit(1)
    print(f"[train] {len(sequences)} sequences read, {len(corpus)} within the length window", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    conditioning = fit_conditioning(corpus)
    (args.out_dir / "cond.json").write_text(json.dumps(conditioning))
    conditions = np.asarray(conditioning["conditions"], dtype=np.int64)
    print(f"[train] conditions encoded ({time.monotonic()-started:.1f}s)", flush=True)

    x, y = encode_sequences(corpus)
    cond = torch.from_numpy(conditions)

    order = rng.permutation(len(corpus))
    n_val = max(1, int(args.val_fraction * len(corpus)))
    val_idx = torch.from_numpy(order[:n_val])
    train_idx = torch.from_numpy(order[n_val:])
    print(f"[train] {len(train_idx)} train / {len(val_idx)} val", flush=True)

    model = PeptideLM(LMConfig(
        d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads, dropout=args.dropout,
        residue_features=True,
    )).to(device)
    print(f"[train] {parameter_count(model):,} parameters on {device}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, len(train_idx) // args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=0.1
    )

    xv, yv, cv = x[val_idx].to(device), y[val_idx].to(device), cond[val_idx].to(device)
    best_val = float("inf")
    stopped_early = False

    for epoch in range(args.epochs):
        model.train()
        shuffled = train_idx[torch.from_numpy(rng.permutation(len(train_idx)))]
        total, seen = 0.0, 0
        for step in range(steps_per_epoch):
            batch = shuffled[step * args.batch_size : (step + 1) * args.batch_size]
            xb, yb = x[batch].to(device), y[batch].to(device)
            cb = apply_mask(cond[batch].numpy(), rng, p_mask=args.p_mask)
            cb = torch.from_numpy(cb).to(device)

            loss = model.loss(xb, yb, cb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(batch)
            seen += len(batch)

        model.eval()
        with torch.no_grad():
            val_loss = float(model.loss(xv, yv, cv).item())
        elapsed = time.monotonic() - started
        print(f"[train] epoch {epoch+1:3d}/{args.epochs}  train {total/seen:.4f}  val {val_loss:.4f}  {elapsed:.0f}s",
              flush=True)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {"state_dict": model.state_dict(), "config": model.config(), "val_loss": val_loss},
                args.out_dir / "lm.pt",
            )

        if elapsed > args.time_budget:
            print(f"[train] time budget of {args.time_budget:.0f}s reached; stopping early", flush=True)
            stopped_early = True
            break

    (args.out_dir / "meta.json").write_text(json.dumps({
        "generator": "residue_features_per_layer_conditioning", "n_train": len(corpus),
        "best_val_loss": best_val, "stopped_early": stopped_early, "seed": args.seed,
    }, indent=2))
    print(f"[train] best val loss {best_val:.4f}; wrote {args.out_dir}/ in {time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
