from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest


class MahalanobisOODGate:
    def __init__(self, quantile: float = 0.99) -> None:
        if not 0.5 < quantile < 1.0:
            raise ValueError("OOD quantile must be between 0.5 and 1.")
        self.quantile = quantile
        self.model = LedoitWolf()
        self.threshold_: float | None = None

    def fit(self, train: np.ndarray, calibration: np.ndarray) -> "MahalanobisOODGate":
        self.model.fit(train)
        distances = self.distances(calibration)
        self.threshold_ = float(np.quantile(distances, self.quantile))
        return self

    def distances(self, values: np.ndarray) -> np.ndarray:
        centered = np.asarray(values) - self.model.location_
        squared = np.einsum(
            "ij,jk,ik->i", centered, self.model.precision_, centered, optimize=True
        )
        return np.sqrt(np.maximum(squared, 0.0))

    def in_distribution(self, values: np.ndarray) -> np.ndarray:
        if self.threshold_ is None:
            raise RuntimeError("OOD gate must be fitted before prediction.")
        return self.distances(values) <= self.threshold_


def fit_isolation_forest(
    values: np.ndarray, contamination: float = 0.01, random_state: int = 42
) -> IsolationForest:
    return IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    ).fit(values)

