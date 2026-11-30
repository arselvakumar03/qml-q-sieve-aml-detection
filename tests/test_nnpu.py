import numpy as np

from src.models.nnpu import NNPULinearClassifier, hide_positive_labels


def test_nnpu_fits_positive_and_unlabeled_samples():
    values = np.array(
        [[-2.0], [-1.0], [-0.5], [0.5], [1.0], [2.0]], dtype=float
    )
    labels = np.array([0, 0, 0, 1, 1, 1])
    observed = hide_positive_labels(labels, hidden_rate=1 / 3, random_state=7)
    model = NNPULinearClassifier(
        positive_prior=0.5, epochs=100, learning_rate=0.05
    ).fit(values, observed)

    probabilities = model.predict_proba(values)[:, 1]
    assert probabilities[-1] > probabilities[0]
    assert observed.sum() == 2

