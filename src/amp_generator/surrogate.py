"""Closed-form numpy estimators used by the shortlist (select.py): Frechet distance, kernel density
log-likelihood, K-fold splits and pairwise distances. No pretrained models.

Their job is to *rank* candidate libraries the way the grader would, which is a weaker requirement
than reproducing its values.
"""

from __future__ import annotations

import numpy as np


def _psd_sqrt(matrix: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(matrix)
    return (v * np.sqrt(np.clip(w, 0.0, None))) @ v.T


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    """Frechet distance between Gaussians fitted to two embedding sets.

    Same estimator seqme uses for FBD, in our embedding space rather than ESM-2's. The
    cross term needs tr((Sa Sb)^(1/2)); since both are symmetric PSD, that equals the sum of
    the square roots of the eigenvalues of Sa^(1/2) Sb Sa^(1/2), which is symmetric and so
    solvable with eigh alone. That is both dependency-free and better conditioned than
    taking a general matrix square root of a non-symmetric product.
    """
    if a.shape[0] < 2 or b.shape[0] < 2:
        return float("nan")
    mu_a, sig_a = a.mean(0), np.cov(a, rowvar=False)
    mu_b, sig_b = b.mean(0), np.cov(b, rowvar=False)

    root_a = _psd_sqrt(sig_a)
    middle = root_a @ sig_b @ root_a
    cross = float(np.sqrt(np.clip(np.linalg.eigvalsh(middle), 0.0, None)).sum())

    diff = mu_a - mu_b
    return max(0.0, float(diff @ diff + np.trace(sig_a) + np.trace(sig_b) - 2.0 * cross))


def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise squared euclidean distances, via the expansion rather than a loop."""
    return np.maximum(
        (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * (a @ b.T), 0.0
    )


def silverman_bandwidth(n_samples: int, n_features: int) -> float:
    """scikit-learn's `bandwidth="silverman"`, which the grader's ConformityScore uses."""
    return float((n_samples * (n_features + 2) / 4.0) ** (-1.0 / (n_features + 4)))


def kde_log_density(points: np.ndarray, train: np.ndarray, bandwidth: float) -> np.ndarray:
    """Gaussian KDE log-density, matching sklearn.neighbors.KernelDensity."""
    d = train.shape[1]
    scaled = -0.5 * _sq_dists(points, train) / (bandwidth**2)
    peak = scaled.max(axis=1, keepdims=True)
    log_sum = (peak + np.log(np.exp(scaled - peak).sum(axis=1, keepdims=True))).ravel()
    return log_sum - np.log(len(train)) - d * np.log(bandwidth) - 0.5 * d * np.log(2.0 * np.pi)


def _kfold(n: int, n_splits: int, seed: int):
    """sklearn.model_selection.KFold(shuffle=True, random_state=seed) index order."""
    from numpy.random import RandomState

    indices = np.arange(n)
    RandomState(seed).shuffle(indices)
    sizes = np.full(n_splits, n // n_splits, dtype=int)
    sizes[: n % n_splits] += 1
    start = 0
    for size in sizes:
        val = indices[start : start + size]
        yield np.setdiff1d(indices, val, assume_unique=True), val
        start += size
