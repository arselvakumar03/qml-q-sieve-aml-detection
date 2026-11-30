from __future__ import annotations

import numpy as np
from scipy.linalg import fractional_matrix_power
from scipy.stats import spearmanr


def center_kernel(kernel: np.ndarray) -> np.ndarray:
    kernel = np.asarray(kernel, dtype=float)
    count = len(kernel)
    centering = np.eye(count) - np.ones((count, count)) / count
    return centering @ kernel @ centering


def centered_kta(kernel: np.ndarray, labels: np.ndarray) -> float:
    centered = center_kernel(kernel)
    target = np.outer(2 * np.asarray(labels) - 1, 2 * np.asarray(labels) - 1)
    centered_target = center_kernel(target)
    denominator = np.linalg.norm(centered) * np.linalg.norm(centered_target)
    return 0.0 if denominator == 0.0 else float(np.sum(centered * centered_target) / denominator)


def effective_rank(kernel: np.ndarray) -> float:
    eigenvalues = np.linalg.eigvalsh((kernel + kernel.T) / 2.0)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    if eigenvalues.sum() == 0.0:
        return 0.0
    probabilities = eigenvalues / eigenvalues.sum()
    probabilities = probabilities[probabilities > 0.0]
    return float(np.exp(-np.sum(probabilities * np.log(probabilities))))


def off_diagonal_summary(kernel: np.ndarray) -> dict[str, float]:
    values = np.asarray(kernel)[~np.eye(len(kernel), dtype=bool)]
    return {
        "minimum": float(np.min(values)),
        "q25": float(np.quantile(values, 0.25)),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "q75": float(np.quantile(values, 0.75)),
        "maximum": float(np.max(values)),
    }


def geometric_difference(
    quantum_kernel: np.ndarray, classical_kernel: np.ndarray, ridge: float = 1e-8
) -> float:
    quantum = np.asarray(quantum_kernel, dtype=float)
    classical = np.asarray(classical_kernel, dtype=float)
    root = fractional_matrix_power(quantum + ridge * np.eye(len(quantum)), 0.5)
    inverse = np.linalg.pinv(classical + ridge * np.eye(len(classical)))
    value = root @ inverse @ root
    return float(np.sqrt(max(np.linalg.norm(value, ord=2), 0.0)))


def margin_correlation(reference: np.ndarray, candidate: np.ndarray) -> float:
    result = spearmanr(reference, candidate)
    return float(result.statistic)

