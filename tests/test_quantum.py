import numpy as np

from src.quantum.backends import StatevectorBackend
from src.quantum.circuit import normalized_entangling_phase
from src.quantum.pqk import (
    frobenius_squared_distances,
    median_heuristic_gamma,
    projected_kernel,
)


def test_entangling_phase_is_normalized():
    phase = normalized_entangling_phase(-np.pi, -np.pi, alpha=1.0)

    assert np.isclose(phase, np.pi)


def test_projected_distance_and_median_kernel():
    vectors = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0],
        ]
    )
    distances = frobenius_squared_distances(vectors)
    gamma = median_heuristic_gamma(distances)
    kernel, selected = projected_kernel(vectors)

    assert distances.shape == (3, 3)
    assert np.allclose(np.diag(distances), 0.0)
    assert gamma == selected
    assert np.allclose(np.diag(kernel), 1.0)
    assert np.allclose(kernel, kernel.T)


def test_median_heuristic_uses_nonzero_pairs_when_duplicates_dominate():
    distances = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 2.0],
            [0.0, 0.0, 0.0, 0.0, 2.0],
            [0.0, 0.0, 0.0, 0.0, 2.0],
            [0.0, 0.0, 0.0, 0.0, 2.0],
            [2.0, 2.0, 2.0, 2.0, 0.0],
        ]
    )

    assert median_heuristic_gamma(distances) == 0.5


def test_median_heuristic_rejects_full_collapse():
    with np.testing.assert_raises_regex(ValueError, "fully collapsed"):
        median_heuristic_gamma(np.zeros((3, 3)))


def test_statevector_returns_xyz_per_qubit():
    encoded = np.zeros((2, 3))

    projected = StatevectorBackend(layers=1).extract(encoded)

    assert projected.shape == (2, 9)
    assert np.all(np.isfinite(projected))
    assert np.all(np.abs(projected) <= 1.0 + 1e-9)

