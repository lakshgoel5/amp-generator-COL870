"""Build the fasta files needed to calibrate the scorer's metrics.

The local scorer defaults --reference-amps-fasta to --training-fasta, so scoring a
library that was drawn from training compares a set against itself and produces
flattering, meaningless numbers. This script carves training.fasta into disjoint
pieces so a pretend library can be scored the way the grader will score a real one:
library disjoint from both the training set and the AMP reference.

It writes four files:

    library_amp.fasta      1,000 real AMPs -> the CEILING run (best achievable score)
    library_background.fasta  1,000 generic peptides -> the FLOOR run (learned protein, not AMP)
    train_ref.fasta        stands in for --training-fasta (drives Novelty)
    amp_ref.fasta          stands in for --reference-amps-fasta (drives FBD/Conformity)

Both pretend libraries are exactly 1,000 sequences because FBD and FKEA are
sample-size sensitive; a 43,911-sequence library is not comparable to the 1,000 the
grader actually scores.
"""

import sys
import random
from pathlib import Path
import argparse

from check_overlap import read_fasta

LIBRARY_SIZE = 1000


def write_fasta(path, seqs, prefix):
    """Write sequences with generated headers."""
    with open(path, "w") as f:
        for i, seq in enumerate(seqs, 1):
            f.write(f">{prefix}{i:06d}\n{seq}\n")
    print(f"  {path.name:<26} {len(seqs):>7} sequences")


def main():
    parser = argparse.ArgumentParser(
        description="Build disjoint fasta splits for calibrating the scorer's metrics."
    )
    parser.add_argument("--training", type=Path, required=True, help="Path to training.fasta")
    parser.add_argument("--background", type=Path, required=True, help="Path to background.fasta")
    parser.add_argument("--out-dir", type=Path, default=Path("calibration"),
                        help="Directory to write the split fasta files into")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the split")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    training = sorted(read_fasta(args.training))
    background = sorted(read_fasta(args.background))
    rng.shuffle(training)
    rng.shuffle(background)

    if len(training) < LIBRARY_SIZE * 3:
        sys.exit(f"training set too small to split: {len(training)} sequences")

    # Three disjoint pieces: the pretend library, then the remainder halved into a
    # stand-in training set and a stand-in AMP reference, mirroring grading day
    # where those two are also disjoint from each other.
    library = training[:LIBRARY_SIZE]
    rest = training[LIBRARY_SIZE:]
    mid = len(rest) // 2
    train_ref, amp_ref = rest[:mid], rest[mid:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"writing to {args.out_dir}/ (seed {args.seed})")
    write_fasta(args.out_dir / "library_amp.fasta", library, "CEIL")
    write_fasta(args.out_dir / "library_background.fasta", background[:LIBRARY_SIZE], "FLOOR")
    write_fasta(args.out_dir / "train_ref.fasta", train_ref, "TRAINREF")
    write_fasta(args.out_dir / "amp_ref.fasta", amp_ref, "AMPREF")

    # Cheap guarantee that the pieces really are disjoint.
    assert not (set(library) & set(train_ref)), "library overlaps train_ref"
    assert not (set(library) & set(amp_ref)), "library overlaps amp_ref"
    assert not (set(train_ref) & set(amp_ref)), "train_ref overlaps amp_ref"
    print("disjointness checks passed")


if __name__ == "__main__":
    sys.exit(main())
