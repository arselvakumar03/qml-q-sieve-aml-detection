from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import QuantileTransformer


@dataclass
class QuantumFeatureEncoder:
    feature_count: int = 12
    quantization_bins: int = 4096
    random_state: int = 42

    def fit(
        self, values: np.ndarray, labels: np.ndarray, feature_names: list[str]
    ) -> "QuantumFeatureEncoder":
        values = np.asarray(values, dtype=float)
        labels = np.asarray(labels, dtype=int)
        if values.shape[1] < self.feature_count:
            raise ValueError(
                f"Need at least {self.feature_count} candidate features; "
                f"received {values.shape[1]}."
            )
        variances = np.nanvar(values, axis=0)
        valid = np.flatnonzero(np.isfinite(variances) & (variances > 1e-12))
        if len(valid) < self.feature_count:
            raise ValueError("Too few non-constant features for quantum encoding.")
        clean = np.nan_to_num(values[:, valid], nan=0.0, posinf=0.0, neginf=0.0)
        if np.unique(labels).size == 2:
            importance = mutual_info_classif(
                clean, labels, random_state=self.random_state
            )
        else:
            importance = variances[valid]
        order = np.argsort(-importance, kind="stable")[: self.feature_count]
        self.selected_indices_ = valid[order]
        self.selected_feature_names_ = [
            feature_names[index] for index in self.selected_indices_
        ]
        selected = np.nan_to_num(
            values[:, self.selected_indices_], nan=0.0, posinf=0.0, neginf=0.0
        )
        self.transformer_ = QuantileTransformer(
            n_quantiles=min(1000, len(selected)),
            output_distribution="uniform",
            random_state=self.random_state,
        ).fit(selected)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if not hasattr(self, "transformer_"):
            raise RuntimeError("Encoder must be fitted before transform.")
        selected = np.nan_to_num(
            np.asarray(values, dtype=float)[:, self.selected_indices_],
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        uniform = np.clip(self.transformer_.transform(selected), 0.0, 1.0)
        angles = uniform * (2.0 * np.pi) - np.pi
        if self.quantization_bins > 1:
            step = 2.0 * np.pi / (self.quantization_bins - 1)
            angles = np.round((angles + np.pi) / step) * step - np.pi
        return np.clip(angles, -np.pi, np.pi)

    def fit_transform(
        self, values: np.ndarray, labels: np.ndarray, feature_names: list[str]
    ) -> np.ndarray:
        return self.fit(values, labels, feature_names).transform(values)

