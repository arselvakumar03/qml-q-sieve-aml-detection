from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.data.schema import load_transactions
from src.data.splitter import chronological_split
from src.sieve.graph_features import build_feature_frame
from src.sieve.model import make_sieve, positive_scores, select_recall_threshold
from src.sieve.ood import MahalanobisOODGate


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def prepare_data(config: dict, data_path: str | None = None, max_rows: int | None = None):
    configured = config["data"].get("csv_path")
    loaded = load_transactions(
        data_path or configured,
        max_rows=max_rows if max_rows is not None else config["data"].get("max_rows"),
    )
    feature_config = config["features"]
    features = build_feature_frame(
        loaded.frame,
        windows=feature_config["windows"],
        max_local_degree=feature_config["max_local_degree"],
        max_bfs_visits=feature_config["max_bfs_visits"],
    )
    split = chronological_split(
        features,
        (
            config["split"]["train"],
            config["split"]["val_a"],
            config["split"]["val_b"],
            config["split"]["test"],
        ),
    )
    feature_names = [
        column
        for column in features.columns
        if column not in {"is_laundering", "timestamp", "original_row_id"}
    ]
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_raw = split.train[feature_names].to_numpy()
    train_imputed = imputer.fit_transform(train_raw)
    scaler.fit(train_imputed)

    def arrays(frame):
        raw = imputer.transform(frame[feature_names].to_numpy())
        return scaler.transform(raw), frame["is_laundering"].to_numpy(dtype=int)

    return {
        "loaded": loaded,
        "features": features,
        "split": split,
        "feature_names": feature_names,
        "imputer": imputer,
        "scaler": scaler,
        "train": arrays(split.train),
        "val_a": arrays(split.val_a),
        "val_b": arrays(split.val_b),
        "test": arrays(split.test),
    }


def write_json(path: str | Path, value: object) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def require_two_classes(name: str, labels: np.ndarray) -> None:
    if np.unique(labels).size < 2:
        raise ValueError(
            f"{name} contains only one class. Increase --max-rows or use the full "
            "chronological dataset; random sampling would invalidate the experiment."
        )


def prepare_boundary_data(config: dict, prepared: dict) -> dict:
    train_x, train_y = prepared["train"]
    val_a_x, val_a_y = prepared["val_a"]
    require_two_classes("Train", train_y)
    require_two_classes("Val-A", val_a_y)
    model = make_sieve(config["sieve"]["random_state"]).fit(train_x, train_y)
    val_a_scores = positive_scores(model, val_a_x)
    threshold = select_recall_threshold(
        val_a_y, val_a_scores, config["sieve"]["minimum_recall"]
    )
    train_boundary = positive_scores(model, train_x) >= threshold.threshold
    val_a_boundary = val_a_scores >= threshold.threshold
    if train_boundary.sum() < 3 or val_a_boundary.sum() < 2:
        raise ValueError("Too few Stage 1 candidates to calibrate the OOD gate.")
    gate = MahalanobisOODGate(config["ood"]["quantile"]).fit(
        train_x[train_boundary], val_a_x[val_a_boundary]
    )

    output = {
        "threshold": threshold,
        "sieve_model": model,
        "ood_gate": gate,
    }
    for name in ("train", "val_b", "test"):
        values, labels = prepared[name]
        sieve_mask = positive_scores(model, values) >= threshold.threshold
        in_distribution = np.zeros(len(values), dtype=bool)
        in_distribution[sieve_mask] = gate.in_distribution(values[sieve_mask])
        mask = sieve_mask & in_distribution
        if mask.sum() == 0:
            raise ValueError(
                f"{name} has no in-distribution Stage 1 boundary samples. "
                "Use a longer chronological window or inspect drift diagnostics."
            )
        output[name] = (values[mask], labels[mask])
        output[f"{name}_counts"] = {
            "rows": len(values),
            "sieve_boundary": int(sieve_mask.sum()),
            "in_distribution_boundary": int(mask.sum()),
        }
    return output

