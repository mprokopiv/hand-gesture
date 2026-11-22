"""TOPSIS (technique for order preference by similarity to an ideal solution) and its weight grid.

``topsis`` is a pure function (docs/analysis_protocol.md section 4):

1. vector normalization ``r_ij = x_ij / sqrt(sum_i x_ij^2)``;
2. weighting ``v_ij = w_j * r_ij``;
3. ideal solution ``A*``: per criterion the maximum for a benefit and the
   minimum for a cost criterion; anti-ideal ``A°`` the other way round;
4. Euclidean distances ``D*_i = ||v_i - A*||`` and ``D°_i = ||v_i - A°||``;
5. closeness ``C_i = D°_i / (D*_i + D°_i)`` (1 = ideal); rank 1 = largest C.

``weight_grid`` enumerates the weight vectors of the sensitivity analysis:
every vector on the simplex with a given step and a minimum weight, built
with integer arithmetic so the sums are exact.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class TopsisResult:
    closeness: np.ndarray
    ranks: np.ndarray  # 1 = best; ties share the best rank ("min")
    d_best: np.ndarray
    d_worst: np.ndarray


def topsis(matrix: np.ndarray, weights: np.ndarray, benefit_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(closeness, ranks) of the alternatives (rows) over the criteria (columns)."""
    result = topsis_full(matrix, weights, benefit_mask)
    return result.closeness, result.ranks


def topsis_full(matrix: np.ndarray, weights: np.ndarray, benefit_mask: np.ndarray) -> TopsisResult:
    """TOPSIS with the distances to the ideal and anti-ideal solutions."""
    x = np.asarray(matrix, dtype=float)
    w = np.asarray(weights, dtype=float)
    benefit = np.asarray(benefit_mask, dtype=bool)
    if x.ndim != 2 or x.shape[1] != len(w) or len(w) != len(benefit):
        raise ValueError(f"shapes do not match: matrix {x.shape}, weights {w.shape}, benefit {benefit.shape}")
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("the decision matrix must be finite and non-negative")
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be non-negative with a positive sum")
    norms = np.sqrt((x**2).sum(axis=0))
    if (norms == 0).any():
        raise ValueError("a criterion column is all zeros")
    v = w * (x / norms)
    best = np.where(benefit, v.max(axis=0), v.min(axis=0))
    worst = np.where(benefit, v.min(axis=0), v.max(axis=0))
    d_best = np.sqrt(((v - best) ** 2).sum(axis=1))
    d_worst = np.sqrt(((v - worst) ** 2).sum(axis=1))
    total = d_best + d_worst
    closeness = np.divide(d_worst, total, out=np.full(len(x), 0.5), where=total > 0)  # all equal -> 0.5
    ranks = pd.Series(closeness).rank(ascending=False, method="min").astype(int).to_numpy()
    return TopsisResult(closeness, ranks, d_best, d_worst)


def weight_grid(n_criteria: int, step: float = 0.1, min_weight: float = 0.1) -> np.ndarray:
    """Every weight vector with weights in multiples of `step`, each >= min_weight, summing to 1."""
    units = round(1 / step)
    low = round(min_weight / step)
    if abs(units * step - 1) > 1e-9 or abs(low * step - min_weight) > 1e-9:
        raise ValueError(f"step {step} and min_weight {min_weight} must divide 1 exactly")
    grid = [c for c in itertools.product(range(low, units + 1), repeat=n_criteria) if sum(c) == units]
    if not grid:
        raise ValueError(f"no weight vector with {n_criteria} criteria, step {step}, min {min_weight}")
    return np.array(grid, dtype=float) / units


def sensitivity(matrix: np.ndarray, benefit_mask: np.ndarray, grid: np.ndarray) -> pd.DataFrame:
    """Per alternative (row order): share of weight vectors where it ranks first, min/max/mean rank."""
    ranks = np.array([topsis(matrix, w, benefit_mask)[1] for w in grid])  # (n_weights, n_alternatives)
    return pd.DataFrame({
        "n_combinations": len(grid),
        "share_first": (ranks == 1).mean(axis=0),
        "min_rank": ranks.min(axis=0),
        "max_rank": ranks.max(axis=0),
        "mean_rank": ranks.mean(axis=0),
    })  # fmt: skip
