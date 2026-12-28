"""Report peptide length statistics for the assignment's three fasta files."""

import sys
from pathlib import Path
import argparse
import statistics

from check_overlap import read_fasta


def lengths(seqs, exclude=None):
    """Return a list with one length per record, skipping sequences in `exclude`."""
    exclude = exclude or set()
    return [
        len(seq)
        for seq, headers in seqs.items()
        if seq not in exclude
        for _ in headers
    ]


def report(label, lens):
    """Print one statistics row."""
    if not lens:
        print(f"{label:<32} {'empty':>8}")
        return
    std = statistics.stdev(lens) if len(lens) > 1 else 0.0
    print(
        f"{label:<32} {len(lens):>8} {statistics.mean(lens):>7.1f} "
        f"{statistics.median(lens):>7.1f} {std:>7.1f} {min(lens):>5} {max(lens):>5}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Report peptide length statistics for the assignment's fasta files."
    )
    parser.add_argument(
        "--tr",
        type=Path,
        required=True,
        help="Path to training.fasta",
    )
    parser.add_argument(
        "--ab",
        type=Path,
        required=True,
        help="Path to antibacterial.fasta",
    )
    parser.add_argument(
        "--bg",
        type=Path,
        required=True,
        help="Path to background.fasta",
    )
    args = parser.parse_args()

    training = read_fasta(args.tr)
    antibacterial = read_fasta(args.ab)
    background = read_fasta(args.bg)

    print(f"{'subset':<32} {'n':>8} {'mean':>7} {'median':>7} {'std':>7} {'min':>5} {'max':>5}")
    report("training", lengths(training))
    report("antibacterial", lengths(antibacterial))
    report("background", lengths(background))
    report("training - antibacterial", lengths(training, set(antibacterial)))


if __name__ == "__main__":
    sys.exit(main())
