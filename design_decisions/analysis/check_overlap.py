"""Check for sequence overlap between background.fasta and training.fasta."""

import sys
from pathlib import Path
import argparse

def read_fasta(path):
    """Return {sequence: [headers]} for a fasta file."""
    seqs = {}
    header, chunks = None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    seqs.setdefault("".join(chunks).upper(), []).append(header)
                header, chunks = line[1:], []
            else:
                chunks.append(line)
    if header is not None:
        seqs.setdefault("".join(chunks).upper(), []).append(header)
    return seqs


def main():
    parser = argparse.ArgumentParser(
        description="Check for sequence overlap between background.fasta and training.fasta."
    )
    parser.add_argument(
        "--background",
        type=Path,
        help="Path to background.fasta",
    )
    parser.add_argument(
        "--training",
        type=Path,
        help="Path to training.fasta",
    )
    args = parser.parse_args()
    background = read_fasta(args.background)
    training = read_fasta(args.training)

    bg_records = sum(len(v) for v in background.values())
    tr_records = sum(len(v) for v in training.values())
    shared = sorted(set(background) & set(training))

    print(f"antibacterial: {bg_records} records, {len(background)} unique sequences")
    print(f"training:   {tr_records} records, {len(training)} unique sequences")
    print(f"overlap:    {len(shared)} unique sequences ({100 * len(shared) / len(training):.2f}% of training uniques)")


if __name__ == "__main__":
    sys.exit(main())
