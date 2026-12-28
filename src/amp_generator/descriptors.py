"""Physicochemical descriptors matching modlamp (and therefore the grader's ConformityScore).

Reimplemented rather than depending on modlamp so a `uv sync` failure on that package can't
cost the whole submission. Formulas and constants are the ones modlamp actually ships (its
'eisenberg' scale and Bjellqvist pKa table), not the paper-quoted values, which differ in the
third decimal. Ported from arnav-attempt/src/amp_gen/descriptors.py, which pins these against
modlamp in tests/test_descriptors.py.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

EISENBERG: dict[str, float] = {
    "A": 0.62, "C": 0.29, "D": -0.90, "E": -0.74, "F": 1.20, "G": 0.48, "H": -0.40,
    "I": 1.40, "K": -1.50, "L": 1.10, "M": 0.64, "N": -0.78, "P": 0.12, "Q": -0.85,
    "R": -2.50, "S": -0.18, "T": -0.05, "V": 1.10, "W": 0.81, "Y": 0.26,
}

POS_PKS = {"Nterm": 9.38, "K": 10.67, "R": 12.10, "H": 6.04}
NEG_PKS = {"Cterm": 2.15, "D": 3.71, "E": 4.15, "C": 8.14, "Y": 10.10}


def charge(seq: str, ph: float = 7.0) -> float:
    """Net charge at `ph`. Matches modlamp GlobalDescriptor.calculate_charge(ph)."""
    counts: Counter[str] = Counter(seq)
    counts["Nterm"] = 1
    counts["Cterm"] = 1

    pos = 0.0
    for aa, pk in POS_PKS.items():
        ratio = 10.0 ** (pk - ph)
        pos += counts[aa] * (ratio / (ratio + 1.0))

    neg = 0.0
    for aa, pk in NEG_PKS.items():
        ratio = 10.0 ** (ph - pk)
        neg += counts[aa] * (ratio / (ratio + 1.0))

    return round(pos - neg, 3)


def hydrophobic_moment(seq: str, window: int = 11, angle: int = 100) -> float:
    """Mean hydrophobic moment. Matches modlamp PeptideDescriptor.calculate_moment(modality='mean')."""
    n = len(seq)
    wdw = min(window, n)
    vals = np.fromiter((EISENBERG[a] for a in seq), dtype=float, count=n)
    rads = np.deg2rad(angle) * np.arange(wdw)
    cos, sin = np.cos(rads), np.sin(rads)

    moments = np.empty(n - wdw + 1, dtype=float)
    for i in range(n - wdw + 1):
        w = vals[i : i + wdw]
        moments[i] = np.hypot(w @ sin, w @ cos) / wdw

    return float(moments.mean())


def property_matrix(sequences: list[str], ph: float = 7.0) -> np.ndarray:
    """(n, 2) array of [hydrophobic moment, charge] — same column order the grader uses."""
    return np.array([[hydrophobic_moment(s), charge(s, ph)] for s in sequences], dtype=float)
