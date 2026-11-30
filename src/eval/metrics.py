from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix


def metrics_at_recall(
    labels: np.ndarray,
    scores: np.ndarray,
    recalls: tuple[float, ...] = (0.80, 0.85, 0.90, 0.95),
) -> dict[str, object]:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    positives = int(labels.sum())
    negatives = int((labels == 0).sum())
    if positives == 0:
        raise ValueError("Evaluation requires at least one positive sample.")

    order = np.argsort(-scores, kind="stable")
    sorted_labels = labels[order]
    true_positives = np.cumsum(sorted_labels)
    false_positives = np.cumsum(1 - sorted_labels)
    output: dict[str, object] = {
        "pr_auc": float(average_precision_score(labels, scores))
    }
    for target in recalls:
        required = int(np.ceil(target * positives))
        index = int(np.searchsorted(true_positives, required, side="left"))
        index = min(index, len(scores) - 1)
        threshold = float(scores[order[index]])
        predictions = scores >= threshold
        tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
        output[f"recall_{int(target * 100)}"] = {
            "threshold": threshold,
            "precision": float(tp / max(tp + fp, 1)),
            "fpr": float(fp / max(negatives, 1)),
            "alert_count": int(predictions.sum()),
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        }
    return output


def block_bootstrap_pr_auc(
    labels: np.ndarray,
    scores: np.ndarray,
    iterations: int = 200,
    blocks: int = 20,
    random_state: int = 42,
) -> tuple[float, float]:
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    indices = np.array_split(np.arange(len(labels)), min(blocks, len(labels)))
    rng = np.random.default_rng(random_state)
    estimates: list[float] = []
    for _ in range(iterations):
        sampled = rng.choice(len(indices), size=len(indices), replace=True)
        rows = np.concatenate([indices[index] for index in sampled])
        if np.unique(labels[rows]).size == 2:
            estimates.append(float(average_precision_score(labels[rows], scores[rows])))
    if not estimates:
        raise ValueError("Bootstrap samples did not contain both classes.")
    return tuple(float(value) for value in np.quantile(estimates, [0.025, 0.975]))
