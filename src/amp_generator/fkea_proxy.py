"""A proxy for the grader's FKEA score, computed in the model's own embedding space.

FKEA at alpha=2 (the RKE score) is 1 / sum(eigenvalue^2) of the normalised kernel matrix of the
library. With a Gaussian kernel that equals n^2 / sum_ab k(x_a, x_b)^2, so it can be tracked
exactly while swapping candidates in and out (select.select keeps running row sums; one swap costs
O(1)). Only closed-form numpy: no pretrained model.

The kernel width matters a great deal. Measured against the real FKEA over ~60 libraries, the proxy
tracked it (Spearman +0.70) only at a width of 0.10 x the median pairwise squared distance; wider
kernels correlated negatively.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .surrogate import _sq_dists


@dataclass(frozen=True)
class FkeaProxy:
    """The pool's squared-kernel matrix K2 plus the constants that squash the RKE of a k-subset
    into (0, 1) as 'how much better than a random library'. `weight` repeats the term in the
    geometric mean, i.e. how hard the shortlist pushes on it."""

    k2: np.ndarray
    center: float
    scale: float
    weight: int = 1

    def squash(self, k: int, total_k2: float) -> float:
        rke_value = k * k / max(total_k2, 1e-12)
        return float(1.0 / (1.0 + np.exp(-(rke_value - self.center) / self.scale)))


def build_fkea_proxy(pool_emb: np.ndarray, k: int, bandwidth_scale: float, seed: int,
                     weight: int = 1, n_random: int = 30) -> FkeaProxy:
    d2 = _sq_dists(pool_emb, pool_emb)
    m = min(len(pool_emb), 2000)
    bandwidth = bandwidth_scale * float(np.median(d2[np.triu_indices(m, 1)]))
    k2 = np.exp(-2.0 * d2 / bandwidth).astype(np.float32)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_random):
        sub = rng.choice(len(pool_emb), size=k, replace=False)
        vals.append(k * k / float(k2[np.ix_(sub, sub)].sum()))
    return FkeaProxy(k2, float(np.mean(vals)), float(np.std(vals)) + 1e-9, weight)
