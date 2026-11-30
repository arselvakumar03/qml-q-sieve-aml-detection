from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.metrics import block_bootstrap_pr_auc, metrics_at_recall
from src.sieve.model import make_sieve, positive_scores, select_recall_threshold
from src.sieve.ood import MahalanobisOODGate
from scripts.pipeline_common import (
    load_config,
    prepare_data,
    require_two_classes,
    write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Q-Sieve AML Milestone 1.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data")
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--output", default="artifacts/milestone1.json")
    args = parser.parse_args()

    config = load_config(args.config)
    prepared = prepare_data(config, args.data, args.max_rows)
    train_x, train_y = prepared["train"]
    val_a_x, val_a_y = prepared["val_a"]
    test_x, test_y = prepared["test"]
    for name, labels in (("Train", train_y), ("Val-A", val_a_y), ("Test", test_y)):
        require_two_classes(name, labels)

    model = make_sieve(config["sieve"]["random_state"])
    model.fit(train_x, train_y)
    val_scores = positive_scores(model, val_a_x)
    threshold = select_recall_threshold(
        val_a_y, val_scores, config["sieve"]["minimum_recall"]
    )
    train_scores = positive_scores(model, train_x)
    train_boundary = train_scores >= threshold.threshold
    val_boundary = val_scores >= threshold.threshold
    if train_boundary.sum() < 3 or val_boundary.sum() < 2:
        raise ValueError("Too few Stage 1 boundary samples to calibrate OOD.")
    ood = MahalanobisOODGate(config["ood"]["quantile"]).fit(
        train_x[train_boundary], val_a_x[val_boundary]
    )

    test_scores = positive_scores(model, test_x)
    test_boundary = test_scores >= threshold.threshold
    in_distribution = ood.in_distribution(test_x[test_boundary])
    metrics = metrics_at_recall(test_y, test_scores)
    metrics["pr_auc_ci_95"] = block_bootstrap_pr_auc(test_y, test_scores)
    output = {
        "source": str(prepared["loaded"].source_path),
        "source_fingerprint": prepared["loaded"].source_fingerprint,
        "rows": len(prepared["features"]),
        "split_boundaries": prepared["split"].boundaries,
        "feature_count": len(prepared["feature_names"]),
        "threshold": threshold.__dict__,
        "test_boundary_count": int(test_boundary.sum()),
        "test_boundary_in_distribution": int(in_distribution.sum()),
        "metrics": metrics,
    }
    write_json(args.output, output)
    print(f"Milestone 1 complete: {args.output}")


if __name__ == "__main__":
    main()

