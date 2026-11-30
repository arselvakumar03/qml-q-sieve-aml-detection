from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import recall_score


@dataclass(frozen=True)
class ThresholdResult:
    threshold: float
    recall: float
    benign_removed: float


def make_sieve(random_state: int = 42):
    try:
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
    except ImportError:
        return HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=200,
            max_leaf_nodes=31,
            class_weight="balanced",
            random_state=random_state,
        )


def select_recall_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    minimum_recall: float = 0.95,
) -> ThresholdResult:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if labels.sum() == 0:
        raise ValueError("Threshold calibration requires at least one positive sample.")
    candidates = np.unique(np.concatenate(([0.0], scores, [1.0])))
    best: ThresholdResult | None = None
    negatives = labels == 0
    for threshold in candidates:
        predictions = scores >= threshold
        recall = recall_score(labels, predictions, zero_division=0)
        if recall + 1e-12 < minimum_recall:
            continue
        benign_removed = float((~predictions[negatives]).mean()) if negatives.any() else 0.0
        candidate = ThresholdResult(float(threshold), float(recall), benign_removed)
        if best is None or candidate.benign_removed > best.benign_removed:
            best = candidate
    if best is None:
        raise ValueError(f"No threshold achieved recall >= {minimum_recall:.3f}.")
    return best


def positive_scores(model, features: np.ndarray) -> np.ndarray:
    probabilities = model.predict_proba(features)
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("Sieve model was not trained with positive examples.")
    return probabilities[:, classes.index(1)]

