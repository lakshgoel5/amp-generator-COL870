"""Net charge, hydrophobicity and amphiphilicity statistics for the assignment's fasta files.

The three properties here are what the Conformity metric scores, so these are the
distributions a generated library has to match. All are computed from the sequence
alone, which is what makes them usable on generated peptides (which carry no
annotations). `--validate` checks the charge function against the `charge=` values
annotated in antibacterial.fasta.
"""

import sys
import math
import re
from pathlib import Path
import argparse
import statistics

from check_overlap import read_fasta

# Henderson-Hasselbalch pKa values (Biopython ProtParam set, Cterm from EMBOSS).
POS_PKA = {"K": 10.0, "R": 12.0, "H": 5.98}
NEG_PKA = {"D": 4.05, "E": 4.45, "C": 9.0, "Y": 10.0}
NTERM_PKA, CTERM_PKA = 7.5, 3.65

# Eisenberg normalised consensus hydrophobicity, used for the hydrophobic moment.
EISENBERG = {
    "A": 0.62, "R": -2.53, "N": -0.78, "D": -0.90, "C": 0.29,
    "Q": -0.85, "E": -0.74, "G": 0.48, "H": -0.40, "I": 1.38,
    "L": 1.06, "K": -1.50, "M": 0.64, "F": 1.19, "P": 0.12,
    "S": -0.18, "T": -0.05, "W": 0.81, "Y": 0.26, "V": 1.08,
}

# Kyte-Doolittle hydropathy, averaged over the sequence to give GRAVY.
KYTE_DOOLITTLE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

HELIX_ANGLE = math.radians(100.0)  # residues per turn of an alpha helix
WINDOW = 11                        # standard window for the hydrophobic moment


def net_charge(seq, ph=7.0):
    """Net charge at the given pH, from ionisable side chains plus both termini."""
    charge = 1 / (1 + 10 ** (ph - NTERM_PKA)) - 1 / (1 + 10 ** (CTERM_PKA - ph))
    for aa, pka in POS_PKA.items():
        charge += seq.count(aa) / (1 + 10 ** (ph - pka))
    for aa, pka in NEG_PKA.items():
        charge -= seq.count(aa) / (1 + 10 ** (pka - ph))
    return charge


def gravy(seq):
    """Mean Kyte-Doolittle hydropathy; positive is hydrophobic overall."""
    return sum(KYTE_DOOLITTLE.get(aa, 0.0) for aa in seq) / len(seq)


def _moment(window):
    """Eisenberg hydrophobic moment of one window, residues placed on a helical wheel."""
    sin_sum = cos_sum = 0.0
    for i, aa in enumerate(window):
        h = EISENBERG.get(aa, 0.0)
        sin_sum += h * math.sin(i * HELIX_ANGLE)
        cos_sum += h * math.cos(i * HELIX_ANGLE)
    return math.hypot(sin_sum, cos_sum) / len(window)


def hydrophobic_moment(seq):
    """Largest moment over any WINDOW-residue stretch: the most amphipathic face.

    A high value means hydrophobic residues cluster on one side of the helix,
    which is the geometry that lets an AMP insert into a membrane.
    """
    if len(seq) <= WINDOW:
        return _moment(seq)
    return max(_moment(seq[i:i + WINDOW]) for i in range(len(seq) - WINDOW + 1))


def report(label, seqs):
    """Print one row of mean +/- std for each property."""
    if not seqs:
        print(f"{label:<26} {'empty':>8}")
        return
    charge = [net_charge(s) for s in seqs]
    grav = [gravy(s) for s in seqs]
    moment = [hydrophobic_moment(s) for s in seqs]
    cols = []
    for values in (charge, grav, moment):
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        cols.append(f"{statistics.mean(values):>7.2f} {std:>6.2f}")
    print(f"{label:<26} {len(seqs):>8}  " + "  ".join(cols))


def validate(antibacterial):
    """Compare computed charge against the charge= values annotated in the headers."""
    errors = []
    for seq, headers in antibacterial.items():
        for header in headers:
            match = re.search(r"charge=(-?[\d.]+)", header)
            if match:
                errors.append(abs(net_charge(seq) - float(match.group(1))))
    if not errors:
        print("no charge= annotations found, nothing to validate")
        return
    within = 100 * sum(e < 0.05 for e in errors) / len(errors)
    print(f"charge validation against {len(errors)} annotations: "
          f"mean abs error {statistics.mean(errors):.4f}, max {max(errors):.4f}, "
          f"{within:.1f}% within 0.05")


def main():
    parser = argparse.ArgumentParser(
        description="Charge, hydrophobicity and amphiphilicity stats for the assignment's fasta files."
    )
    parser.add_argument("--training", type=Path, required=True, help="Path to training.fasta")
    parser.add_argument("--antibacterial", type=Path, required=True, help="Path to antibacterial.fasta")
    parser.add_argument("--background", type=Path, required=True, help="Path to background.fasta")
    parser.add_argument("--validate", action="store_true", help="Check the charge function against antibacterial.fasta annotations")
    args = parser.parse_args()

    training = read_fasta(args.training)
    antibacterial = read_fasta(args.antibacterial)
    background = read_fasta(args.background)

    if args.validate:
        validate(antibacterial)
        print()

    header = f"{'subset':<26} {'n':>8}  {'charge':>7} {'sd':>6}  {'gravy':>7} {'sd':>6}  {'moment':>7} {'sd':>6}"
    print(header)
    report("training", list(training))
    report("antibacterial", list(antibacterial))
    report("background", list(background))
    report("training - antibacterial", [s for s in training if s not in antibacterial])


if __name__ == "__main__":
    sys.exit(main())
