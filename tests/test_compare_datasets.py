import pytest

from scripts.compare_datasets import comparison_rows, performance_change


def _run(value: float, valid: bool = True):
    return {
        1: {
            "threshold": {"recall": value, "benign_removed": value},
            "test_boundary_in_distribution": 10,
            "metrics": {
                "pr_auc": value,
                "recall_80": {"precision": value, "fpr": value},
            },
        },
        2: {
            "evaluation_valid": valid,
            "test_pr_auc": {"pqk": value, "rbf": value, "polynomial": value},
            "kernel_health": {"centered_kta": value, "effective_rank": value},
        },
        3: {
            "evaluation_valid": valid,
            "hidden_positive_experiments": {
                key: {"test_pr_auc": value} for key in ("0.2", "0.5", "0.8")
            },
            "representation_correlations": {
                "ideal_vs_shot": value,
                "ideal_vs_calibrated_noise": value,
            },
        },
    }


def test_performance_change_respects_direction():
    assert performance_change(1.0, 0.8, "higher") == pytest.approx(-20.0)
    assert performance_change(1.0, 0.8, "lower") == pytest.approx(20.0)
    assert performance_change(1.0, 0.8, "neutral") is None


def test_comparison_flags_large_drop_and_invalid_source():
    rows = comparison_rows(
        _run(1.0, valid=False), _run(0.8), _run(0.7)
    )
    pqk = next(row for row in rows if row["metric"] == "PQK Test PR-AUC")

    assert pqk["medium_vs_li_drop_gt_10_percent"] is True
    assert pqk["high_vs_li_drop_gt_10_percent"] is True
    assert pqk["medium_vs_li_comparison_valid"] is False
    assert pqk["high_vs_medium_relative_performance_change_percent"] == pytest.approx(
        -12.5
    )
    assert pqk["high_vs_medium_comparison_valid"] is True
    assert "LI-Small" in pqk["note"]
