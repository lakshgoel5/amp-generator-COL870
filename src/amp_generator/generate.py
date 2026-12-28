"""`uv run generate` -- loads checkpoint/, writes exactly 1,000 valid, unique, novel sequences
to generate/library.fasta.

Pipeline: over-generate a pool with the peptide language model (property-conditioned on real training rows,
i.e. Subset Conditioning, with the charge bucket shifted up by one), filtered for
validity/uniqueness/non-overlap with antibacterial.fasta, then shortlist the pool down to 1,000
with a swap search over FBD(AMPs)/Authenticity/Conformity surrogates plus a proxy for FKEA, all
computed in the model's own embedding space (see select.py, fkea_proxy.py). Only training.fasta and
antibacterial.fasta are read: the generic background set is not staged at grading, so it is not used. Determinism: every random draw goes through numpy (never torch's global RNG),
sampling runs on CPU regardless of available hardware (GPU reduction ordering isn't
guaranteed identical across runs, and the grader reruns generate twice and diffs the output
byte for byte), and the shortlist runs a fixed number of proposals rather than a wall-clock
cutoff for the same reason.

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

from . import MIN_LENGTH
from .conditioning import N_CHARGE_BINS
from .descriptors import property_matrix
from .fasta import read_fasta, write_fasta
from .filtering import Filter
from .fkea_proxy import build_fkea_proxy
from .lm import sample
from .model import LMConfig, PeptideLM, embed
from .select import select

MAX_ROUNDS = 400


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sequences", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=20260910)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoint"))
    parser.add_argument("--antibacterial-fasta", type=Path, default=Path("data/antibacterial.fasta"))
    parser.add_argument("--training-fasta", type=Path, default=Path("data/training/training.fasta"))
    parser.add_argument("--out", type=Path, default=Path("generate/library.fasta"))
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--pool-size", type=int, default=8_000)
    parser.add_argument("--select-proposals", type=int, default=12_000)
    parser.add_argument("--reference-size", type=int, default=3_000)
    parser.add_argument("--charge-shift", type=int, default=1, help="shift each sampled charge bucket up by this many")
    parser.add_argument("--fkea-bandwidth-scale", type=float, default=0.10)
    parser.add_argument("--fkea-weight", type=int, default=1)
    parser.add_argument(
        "--time-budget", type=float, default=1.5 * 3600.0,
        help="Grader kills generate at 2h; bail out (with whatever pool exists) before that.",
    )
    args = parser.parse_args()

    started = time.monotonic()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    if not args.checkpoint.exists():
        print(f"ERROR: no checkpoint at {args.checkpoint}. Run `uv run train` first.", file=sys.stderr)
        sys.exit(1)

    forbidden: set[str] = set()
    if args.antibacterial_fasta.exists():
        forbidden = set(read_fasta(args.antibacterial_fasta))
    print(f"[generate] {len(forbidden)} forbidden sequences loaded", flush=True)

    blob = torch.load(args.checkpoint / "lm.pt", map_location="cpu", weights_only=True)
    model = PeptideLM(LMConfig.from_dict(blob["config"]))
    model.load_state_dict(blob["state_dict"])
    model.eval()
    print(f"[generate] loaded checkpoint (val loss {blob.get('val_loss', float('nan')):.4f})", flush=True)

    conditions = np.asarray(json.loads((args.checkpoint / "cond.json").read_text())["conditions"], dtype=np.int64)

    target = max(args.pool_size, args.n_sequences)
    sink = Filter(forbidden, target)
    for round_idx in range(MAX_ROUNDS):
        if sink.full:
            break
        if time.monotonic() - started > args.time_budget:
            print("[generate] time budget reached with a partial pool; proceeding to shortlist "
                  "whatever was collected rather than risking the 2h hard limit", file=sys.stderr)
            break
        rng = np.random.default_rng(args.seed + round_idx)
        picks = rng.choice(len(conditions), size=args.batch_size)
        rows = conditions[picks].copy()
        rows[:, 1] = np.clip(rows[:, 1] + args.charge_shift, 1, N_CHARGE_BINS)
        cond = torch.from_numpy(rows)
        sink.offer(sample(model, cond, rng, temperature=args.temperature, top_p=1.0, min_length=MIN_LENGTH))
        if (round_idx + 1) % 5 == 0 or sink.full:
            print(f"[generate] round {round_idx+1}: {len(sink.kept)}/{target} "
                  f"({time.monotonic()-started:.0f}s)", flush=True)

    pool = sink.kept
    if len(pool) < args.n_sequences:
        print(f"ERROR: only collected {len(pool)}/{args.n_sequences} valid sequences", file=sys.stderr)
        sys.exit(1)

    if len(pool) == args.n_sequences:
        final = pool
    else:
        print(f"[generate] shortlisting {len(pool)} -> {args.n_sequences}", flush=True)
        reference = read_fasta(args.training_fasta)
        rng = np.random.default_rng(args.seed)
        if len(reference) > args.reference_size:
            picks = rng.choice(len(reference), size=args.reference_size, replace=False)
            reference = [reference[i] for i in sorted(picks)]

        pool_emb = embed(model, pool).astype(np.float32)
        amp_emb = embed(model, reference)
        fkea = build_fkea_proxy(pool_emb, args.n_sequences, args.fkea_bandwidth_scale, args.seed, args.fkea_weight)
        idx = select(
            pool, pool_emb, amp_emb, property_matrix(reference), args.n_sequences, fkea,
            seed=args.seed, beta=1.0, n_proposals=args.select_proposals,
        )
        final = [pool[i] for i in idx]

    write_fasta(final, args.out)
    print(f"[generate] wrote {len(final)} sequences to {args.out} in {time.monotonic()-started:.1f}s")


if __name__ == "__main__":
    main()
