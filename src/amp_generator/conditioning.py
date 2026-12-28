"""Conditioning variables, all computed from the provided corpus.

We condition on the three quantities that the grading metrics respond to most
directly: sequence length (which drives the distance to the length-capped generic
background), net charge, and mean hydrophobic moment (the two axes of the Conformity
Score's kernel density estimate).

Charge and moment are bucketed by training-set quantiles rather than fixed cut points,
so each bucket holds a comparable share of the corpus. Following OmegAMP's masked
conditioning scheme, each field is independently replaced by a MASK bucket during
training, which lets generation specify any subset of the three at inference time.
"""

from __future__ import annotations

import numpy as np

from . import MAX_LENGTH, MIN_LENGTH
from .descriptors import charge, hydrophobic_moment

N_CHARGE_BINS = 16
N_MOMENT_BINS = 16

# Bucket index reserved for "unspecified".
MASK = 0
LENGTH_CARD = (MAX_LENGTH - MIN_LENGTH + 1) + 1
CHARGE_CARD = N_CHARGE_BINS + 1
MOMENT_CARD = N_MOMENT_BINS + 1


def fit_edges(values: np.ndarray, n_bins: int) -> list[float]:
    """Interior quantile edges. Returns n_bins-1 cut points."""
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    return [float(x) for x in np.quantile(values, qs)]


def bucketize(value: float, edges: list[float]) -> int:
    """Bucket index in 1..len(edges)+1. Index 0 is reserved for MASK."""
    return int(np.searchsorted(np.asarray(edges), value, side="right")) + 1


def length_bucket(length: int) -> int:
    return length - MIN_LENGTH + 1


def encode(
    sequences: list[str], charge_edges: list[float], moment_edges: list[float]
) -> np.ndarray:
    """(n, 3) int array of [length, charge, moment] bucket indices."""
    out = np.empty((len(sequences), 3), dtype=np.int64)
    for i, seq in enumerate(sequences):
        out[i, 0] = length_bucket(len(seq))
        out[i, 1] = bucketize(charge(seq), charge_edges)
        out[i, 2] = bucketize(hydrophobic_moment(seq), moment_edges)
    return out


def fit(sequences: list[str]) -> dict:
    """Fit bucket edges on the training corpus and return the encoded conditions."""
    charges = np.array([charge(s) for s in sequences])
    moments = np.array([hydrophobic_moment(s) for s in sequences])
    charge_edges = fit_edges(charges, N_CHARGE_BINS)
    moment_edges = fit_edges(moments, N_MOMENT_BINS)
    return {
        "charge_edges": charge_edges,
        "moment_edges": moment_edges,
        "conditions": encode(sequences, charge_edges, moment_edges).tolist(),
    }


def apply_mask(conditions: np.ndarray, rng: np.random.Generator, p_mask: float = 0.3) -> np.ndarray:
    """Independently blank each field with probability `p_mask`.

    Each field is dropped on its own rather than as a group, so the model sees every
    subset of the three conditions and can be steered on any of them alone.
    """
    masked = conditions.copy()
    drop = rng.random(conditions.shape) < p_mask
    masked[drop] = MASK
    return masked
