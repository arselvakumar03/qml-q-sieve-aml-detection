import numpy as np

from src.sieve.model import select_recall_threshold


def test_recall_threshold_maximizes_benign_removal():
    labels = np.array([1, 1, 0, 0, 0])
    scores = np.array([0.9, 0.7, 0.8, 0.6, 0.1])

    result = select_recall_threshold(labels, scores, minimum_recall=1.0)

    assert result.threshold == 0.7
    assert result.recall == 1.0
    assert np.isclose(result.benign_removed, 2 / 3)

