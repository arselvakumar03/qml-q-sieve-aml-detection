from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def frobenius_squared_distances(
    left: np.ndarray, right: np.ndarray | None = None
) -> np.ndarray:
    left = np.asarray(left, dtype=float)
    right = left if right is None else np.asarray(right, dtype=float)
    if left.shape[1] % 3 != 0 or right.shape[1] != left.shape[1]:
        raise ValueError("Projected vectors must contain X/Y/Z triples per qubit.")
    left_norm = np.sum(left * left, axis=1)[:, None]
    right_norm = np.sum(right * right, axis=1)[None, :]
    euclidean = np.maximum(left_norm + right_norm - 2.0 * left @ right.T, 0.0)
    return 0.5 * euclidean


def median_heuristic_gamma(distances: np.ndarray) -> float:
    distances = np.asarray(distances, dtype=float)
    if distances.ndim != 2 or distances.shape[0] != distances.shape[1]:
        raise ValueError("Median heuristic requires a square training distance matrix.")
    off_diagonal = distances[~np.eye(len(distances), dtype=bool)]
    off_diagonal = off_diagonal[np.isfinite(off_diagonal)]
    if off_diagonal.size == 0:
        raise ValueError("No finite off-diagonal distances are available.")
    median = float(np.median(off_diagonal))
    if median <= 1e-12:
        nonzero = off_diagonal[off_diagonal > 1e-12]
        if nonzero.size == 0:
            raise ValueError(
                "Projected representation fully collapsed: all off-diagonal "
                "distances are zero."
            )
        median = float(np.median(nonzero))
    return 1.0 / median


def projected_kernel(
    left: np.ndarray, right: np.ndarray | None = None, gamma: float | None = None
) -> tuple[np.ndarray, float]:
    distances = frobenius_squared_distances(left, right)
    if gamma is None:
        if right is not None:
            raise ValueError("Gamma must be supplied for non-training kernel matrices.")
        gamma = median_heuristic_gamma(distances)
    if gamma <= 0 or not np.isfinite(gamma):
        raise ValueError("Kernel gamma must be finite and positive.")
    return np.exp(-gamma * distances), float(gamma)


@dataclass(frozen=True)
class GammaCandidate:
    gamma: float
    multiplier: float


def gamma_grid(
    distances: np.ndarray,
    multipliers: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
) -> list[GammaCandidate]:
    gamma0 = median_heuristic_gamma(distances)
    return [GammaCandidate(gamma0 * value, value) for value in multipliers]

