from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.metrics import average_precision_score

from scripts.pipeline_common import (
    load_config,
    prepare_boundary_data,
    prepare_data,
    require_two_classes,
    write_json,
)
from src.eval.diagnostics import margin_correlation
from src.models.nnpu import NNPULinearClassifier, hide_positive_labels
from src.quantum.backends import (
    CalibratedNoiseBackend,
    ShotSimulatorBackend,
    StatevectorBackend,
)
from src.quantum.encoder import QuantumFeatureEncoder


def cap(values, labels, limit, random_state=42):
    if len(values) <= limit:
        return values, labels
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    rng = np.random.default_rng(random_state)
    positive_count = min(len(positives), max(2, limit // 4))
    keep_positive = rng.choice(positives, size=positive_count, replace=False)
    keep_negative = rng.choice(
        negatives, size=limit - positive_count, replace=False
    )
    chosen = np.sort(np.concatenate([keep_positive, keep_negative]))
    return values[chosen], labels[chosen]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Q-Sieve AML Milestone 3.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data")
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--output", default="artifacts/milestone3.json")
    args = parser.parse_args()
    config = load_config(args.config)
    prepared = prepare_data(config, args.data, args.max_rows)
    boundary = prepare_boundary_data(config, prepared)
    limit = config["quantum"]["max_boundary_samples"]
    source_train_x, source_train_y = boundary["train"]
    source_test_x, source_test_y = boundary["test"]
    train_x, train_y = cap(source_train_x, source_train_y, limit)
    test_x, test_y = cap(source_test_x, source_test_y, limit)
    require_two_classes("Train", train_y)
    require_two_classes("Test", test_y)

    encoder = QuantumFeatureEncoder(
        config["quantum"]["qubits"],
        config["quantum"]["angle_quantization_bins"],
    )
    train_angles = encoder.fit_transform(
        train_x, train_y, prepared["feature_names"]
    )
    test_angles = encoder.transform(test_x)
    quantum = config["quantum"]
    exact_backend = StatevectorBackend(quantum["layers"], quantum["alpha"])
    shot_backend = ShotSimulatorBackend(
        quantum["shots"]["development"],
        quantum["layers"],
        quantum["alpha"],
    )
    noise_backend = CalibratedNoiseBackend(
        quantum["shots"]["development"],
        layers=quantum["layers"],
        alpha=quantum["alpha"],
    )
    exact_train = exact_backend.extract(train_angles)
    exact_test = exact_backend.extract(test_angles)
    shot_test = shot_backend.extract(test_angles)
    noisy_test = noise_backend.extract(test_angles)

    prior = float(source_train_y.mean())
    results = {}
    for hidden_rate in config["nnpu"]["hidden_positive_rates"]:
        observed = hide_positive_labels(train_y, hidden_rate)
        model = NNPULinearClassifier(
            positive_prior=prior,
            epochs=config["nnpu"]["epochs"],
            learning_rate=config["nnpu"]["learning_rate"],
            l2=config["nnpu"]["l2"],
        ).fit(exact_train, observed)
        results[str(hidden_rate)] = {
            "observed_positives": int(observed.sum()),
            "test_pr_auc": float(
                average_precision_score(
                    test_y, model.predict_proba(exact_test)[:, 1]
                )
            ),
        }
    output = {
        "positive_prior": prior,
        "sampling": {
            "scope": "deterministic_stratified_quantum_diagnostic_cohort",
            "population_representative": False,
            "source_prevalence": {
                "train": float(source_train_y.mean()),
                "test": float(source_test_y.mean()),
            },
            "cohort_prevalence": {
                "train": float(train_y.mean()),
                "test": float(test_y.mean()),
            },
        },
        "stage1_boundary_counts": {
            "train": boundary["train_counts"],
            "val_b": boundary["val_b_counts"],
            "test": boundary["test_counts"],
        },
        "hidden_positive_experiments": results,
        "representation_correlations": {
            "ideal_vs_shot": margin_correlation(
                exact_test.ravel(), shot_test.ravel()
            ),
            "ideal_vs_calibrated_noise": margin_correlation(
                exact_test.ravel(), noisy_test.ravel()
            ),
        },
        "evaluation_valid": (
            len(test_y) >= 30
            and int(test_y.sum()) >= 5
            and int((test_y == 0).sum()) >= 5
        ),
        "evaluation_warning": (
            None
            if (
                len(test_y) >= 30
                and int(test_y.sum()) >= 5
                and int((test_y == 0).sum()) >= 5
            )
            else "Smoke result only: the OOD-filtered Test set is too small for a performance claim."
        ),
        "qbraid": {
            "status": "credential-gated",
            "instruction": "Use QBraidAdapter.discover_devices(), select an allowed device, then submit 15-25 circuits per batch.",
        },
    }
    write_json(args.output, output)
    print(f"Milestone 3 complete: {args.output}")


if __name__ == "__main__":
    main()
