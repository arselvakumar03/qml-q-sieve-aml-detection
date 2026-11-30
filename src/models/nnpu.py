from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def hide_positive_labels(
    labels: np.ndarray, hidden_rate: float, random_state: int = 42
) -> np.ndarray:
    if not 0.0 <= hidden_rate < 1.0:
        raise ValueError("Hidden-positive rate must be in [0, 1).")
    observed = np.asarray(labels, dtype=int).copy()
    positives = np.flatnonzero(observed == 1)
    rng = np.random.default_rng(random_state)
    hidden = rng.choice(
        positives, size=int(round(len(positives) * hidden_rate)), replace=False
    )
    observed[hidden] = 0
    return observed


@dataclass
class NNPULinearClassifier:
    positive_prior: float
    epochs: int = 300
    learning_rate: float = 0.03
    l2: float = 0.001

    def fit(self, values: np.ndarray, observed_labels: np.ndarray):
        if not 0.0 < self.positive_prior < 1.0:
            raise ValueError("Positive prior must be in (0, 1).")
        values = np.asarray(values, dtype=float)
        labels = np.asarray(observed_labels, dtype=int)
        positive = labels == 1
        unlabeled = labels == 0
        if not positive.any() or not unlabeled.any():
            raise ValueError("nnPU training requires positive and unlabeled samples.")
        self.mean_ = values.mean(axis=0)
        self.scale_ = values.std(axis=0)
        self.scale_[self.scale_ < 1e-9] = 1.0
        x = (values - self.mean_) / self.scale_
        self.weights_ = np.zeros(x.shape[1])
        self.bias_ = 0.0

        for _ in range(self.epochs):
            scores = x @ self.weights_ + self.bias_
            pos_scores = scores[positive]
            unl_scores = scores[unlabeled]
            pos_x = x[positive]
            unl_x = x[unlabeled]

            pos_positive_grad = -1.0 / (1.0 + np.exp(pos_scores))
            pos_negative_grad = 1.0 / (1.0 + np.exp(-pos_scores))
            unl_negative_grad = 1.0 / (1.0 + np.exp(-unl_scores))

            positive_component = self.positive_prior * pos_positive_grad
            negative_risk = np.mean(np.logaddexp(0.0, unl_scores)) - (
                self.positive_prior * np.mean(np.logaddexp(0.0, pos_scores))
            )

            grad_w = self.positive_prior * np.mean(
                pos_positive_grad[:, None] * pos_x, axis=0
            )
            grad_b = float(np.mean(positive_component))
            if negative_risk > 0.0:
                grad_w += np.mean(
                    unl_negative_grad[:, None] * unl_x, axis=0
                ) - self.positive_prior * np.mean(
                    pos_negative_grad[:, None] * pos_x, axis=0
                )
                grad_b += float(
                    np.mean(unl_negative_grad)
                    - self.positive_prior * np.mean(pos_negative_grad)
                )
            grad_w += self.l2 * self.weights_
            self.weights_ -= self.learning_rate * grad_w
            self.bias_ -= self.learning_rate * grad_b
        return self

    def decision_function(self, values: np.ndarray) -> np.ndarray:
        normalized = (np.asarray(values) - self.mean_) / self.scale_
        return normalized @ self.weights_ + self.bias_

    def predict_proba(self, values: np.ndarray) -> np.ndarray:
        scores = np.clip(self.decision_function(values), -40.0, 40.0)
        positive = 1.0 / (1.0 + np.exp(-scores))
        return np.column_stack([1.0 - positive, positive])

