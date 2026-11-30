from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.metrics.pairwise import rbf_kernel

from scripts.pipeline_common import (
    load_config,
    prepare_boundary_data,
    prepare_data,
    require_two_classes,
    write_json,
)
from src.eval.diagnostics import (
    centered_kta,
    effective_rank,
    geometric_difference,
    off_diagonal_summary,
)
from src.models.baselines import (
    make_polynomial_svm,
    make_precomputed_svm,
    make_rbf_svm,
)
from src.quantum.backends import StatevectorBackend
from src.quantum.encoder import QuantumFeatureEncoder
from src.quantum.pqk import (
    frobenius_squared_distances,
    gamma_grid,
    projected_kernel,
)


def capped(values, labels, limit, random_state=42):
    if len(values) <= limit:
        return values, labels
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    positive_count = min(len(positives), max(1, limit // 4))
    negative_count = limit - positive_count
    rng = np.random.default_rng(random_state)
    chosen = np.concatenate(
        [
            rng.choice(positives, size=positive_count, replace=False),
            rng.choice(negatives, size=negative_count, replace=False),
        ]
    )
    chosen.sort()
    return values[chosen], labels[chosen]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Q-Sieve AML Milestone 2.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data")
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--output", default="artifacts/milestone2.json")
    args = parser.parse_args()
    config = load_config(args.config)
    prepared = prepare_data(config, args.data, args.max_rows)
    boundary = prepare_boundary_data(config, prepared)
    source_train_x, source_train_y = boundary["train"]
    source_val_x, source_val_y = boundary["val_b"]
    source_test_x, source_test_y = boundary["test"]
    train_x, train_y = source_train_x, source_train_y
    val_x, val_y = source_val_x, source_val_y
    test_x, test_y = source_test_x, source_test_y
    for name, labels in (("Train", train_y), ("Val-B", val_y), ("Test", test_y)):
        require_two_classes(name, labels)

    limit = config["quantum"]["max_boundary_samples"]
    train_x, train_y = capped(train_x, train_y, limit)
    val_x, val_y = capped(val_x, val_y, limit)
    test_x, test_y = capped(test_x, test_y, limit)
    encoder = QuantumFeatureEncoder(
        feature_count=config["quantum"]["qubits"],
        quantization_bins=config["quantum"]["angle_quantization_bins"],
    )
    train_angles = encoder.fit_transform(
        train_x, train_y, prepared["feature_names"]
    )
    val_angles = encoder.transform(val_x)
    test_angles = encoder.transform(test_x)
    backend = StatevectorBackend(
        layers=config["quantum"]["layers"], alpha=config["quantum"]["alpha"]
    )
    train_rdm = backend.extract(train_angles)
    val_rdm = backend.extract(val_angles)
    test_rdm = backend.extract(test_angles)

    distances = frobenius_squared_distances(train_rdm)
    off_diagonal_distances = distances[
        ~np.eye(len(distances), dtype=bool)
    ]
    finite_off_diagonal = off_diagonal_distances[
        np.isfinite(off_diagonal_distances)
    ]
    zero_distance_fraction = float(
        np.mean(finite_off_diagonal <= 1e-12)
    )
    bandwidth_strategy = (
        "median_nonzero_off_diagonal"
        if float(np.median(finite_off_diagonal)) <= 1e-12
        else "median_off_diagonal"
    )
    best = None
    for candidate in gamma_grid(
        distances, tuple(config["kernel"]["gamma_multipliers"])
    ):
        train_kernel, _ = projected_kernel(train_rdm, gamma=candidate.gamma)
        val_kernel, _ = projected_kernel(
            val_rdm, train_rdm, gamma=candidate.gamma
        )
        for c_value in config["kernel"]["c_values"]:
            model = make_precomputed_svm(c_value).fit(train_kernel, train_y)
            score = average_precision_score(
                val_y, model.decision_function(val_kernel)
            )
            if best is None or score > best["val_pr_auc"]:
                best = {
                    "gamma": candidate.gamma,
                    "gamma_multiplier": candidate.multiplier,
                    "c": c_value,
                    "val_pr_auc": float(score),
                }
    train_kernel, _ = projected_kernel(train_rdm, gamma=best["gamma"])
    test_kernel, _ = projected_kernel(test_rdm, train_rdm, gamma=best["gamma"])
    pqk_model = make_precomputed_svm(best["c"]).fit(train_kernel, train_y)
    pqk_score = average_precision_score(
        test_y, pqk_model.decision_function(test_kernel)
    )
    baselines = {}
    for name, model in (
        ("rbf", make_rbf_svm(best["c"])),
        ("polynomial", make_polynomial_svm(best["c"])),
    ):
        model.fit(train_angles, train_y)
        baselines[name] = float(
            average_precision_score(test_y, model.decision_function(test_angles))
        )
    angle_distances = frobenius_squared_distances(train_angles)
    angle_off_diagonal = angle_distances[
        ~np.eye(len(angle_distances), dtype=bool)
    ]
    classical_gamma = 1.0 / np.median(angle_off_diagonal[angle_off_diagonal > 0])
    classical_kernel = rbf_kernel(train_angles, gamma=classical_gamma)
    minimum_test_samples = 30
    minimum_test_positives = 5
    evaluation_valid = (
        len(test_y) >= minimum_test_samples
        and int(test_y.sum()) >= minimum_test_positives
        and int((test_y == 0).sum()) >= minimum_test_positives
    )
    output = {
        "selected_features": encoder.selected_feature_names_,
        "samples": {
            "train": len(train_y),
            "val_b": len(val_y),
            "test": len(test_y),
        },
        "sampling": {
            "scope": "deterministic_stratified_quantum_diagnostic_cohort",
            "population_representative": False,
            "source_prevalence": {
                "train": float(source_train_y.mean()),
                "val_b": float(source_val_y.mean()),
                "test": float(source_test_y.mean()),
            },
            "cohort_prevalence": {
                "train": float(train_y.mean()),
                "val_b": float(val_y.mean()),
                "test": float(test_y.mean()),
            },
        },
        "stage1_boundary_counts": {
            "train": boundary["train_counts"],
            "val_b": boundary["val_b_counts"],
            "test": boundary["test_counts"],
        },
        "best": best,
        "bandwidth_initialization": {
            "strategy": bandwidth_strategy,
            "zero_off_diagonal_fraction": zero_distance_fraction,
        },
        "test_pr_auc": {"pqk": float(pqk_score), **baselines},
        "evaluation_valid": evaluation_valid,
        "evaluation_warning": (
            None
            if evaluation_valid
            else "Smoke result only: the OOD-filtered Test set is too small for a performance claim."
        ),
        "kernel_health": {
            "centered_kta": centered_kta(train_kernel, train_y),
            "effective_rank": effective_rank(train_kernel),
            "off_diagonal": off_diagonal_summary(train_kernel),
            "g_classical_to_quantum": geometric_difference(
                train_kernel, classical_kernel
            ),
        },
    }
    write_json(args.output, output)
    print(f"Milestone 2 complete: {args.output}")


if __name__ == "__main__":
    main()

