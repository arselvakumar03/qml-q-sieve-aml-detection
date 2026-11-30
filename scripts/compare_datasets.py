from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Metric:
    section: str
    name: str
    path: tuple[str, ...]
    direction: str = "higher"
    milestone: int = 1
    percent: bool = False


METRICS = (
    Metric("1. Classical sieve and OOD routing", "Val-A recall", ("threshold", "recall"), percent=True),
    Metric(
        "1. Classical sieve and OOD routing",
        "Benign transactions removed",
        ("threshold", "benign_removed"),
        percent=True,
    ),
    Metric("1. Classical sieve and OOD routing", "Test PR-AUC", ("metrics", "pr_auc")),
    Metric(
        "1. Classical sieve and OOD routing",
        "OOD-accepted Test boundary",
        ("test_boundary_in_distribution",),
        direction="neutral",
    ),
    Metric(
        "1. Classical sieve and OOD routing",
        "Precision at 80% recall",
        ("metrics", "recall_80", "precision"),
        percent=True,
    ),
    Metric(
        "1. Classical sieve and OOD routing",
        "FPR at 80% recall",
        ("metrics", "recall_80", "fpr"),
        direction="lower",
        percent=True,
    ),
    Metric(
        "2. Projected quantum kernel comparison",
        "PQK Test PR-AUC",
        ("test_pr_auc", "pqk"),
        milestone=2,
    ),
    Metric(
        "2. Projected quantum kernel comparison",
        "RBF Test PR-AUC",
        ("test_pr_auc", "rbf"),
        milestone=2,
    ),
    Metric(
        "2. Projected quantum kernel comparison",
        "Polynomial Test PR-AUC",
        ("test_pr_auc", "polynomial"),
        milestone=2,
    ),
    Metric(
        "2. Projected quantum kernel comparison",
        "Centered KTA",
        ("kernel_health", "centered_kta"),
        milestone=2,
    ),
    Metric(
        "2. Projected quantum kernel comparison",
        "Effective rank",
        ("kernel_health", "effective_rank"),
        direction="neutral",
        milestone=2,
    ),
    Metric(
        "3. Hidden-positive nnPU robustness",
        "nnPU PR-AUC (20% hidden)",
        ("hidden_positive_experiments", "0.2", "test_pr_auc"),
        milestone=3,
    ),
    Metric(
        "3. Hidden-positive nnPU robustness",
        "nnPU PR-AUC (50% hidden)",
        ("hidden_positive_experiments", "0.5", "test_pr_auc"),
        milestone=3,
    ),
    Metric(
        "3. Hidden-positive nnPU robustness",
        "nnPU PR-AUC (80% hidden)",
        ("hidden_positive_experiments", "0.8", "test_pr_auc"),
        milestone=3,
    ),
    Metric(
        "4. Noise robustness",
        "Ideal vs finite-shot correlation",
        ("representation_correlations", "ideal_vs_shot"),
        milestone=3,
    ),
    Metric(
        "4. Noise robustness",
        "Ideal vs calibrated-noise correlation",
        ("representation_correlations", "ideal_vs_calibrated_noise"),
        milestone=3,
    ),
)


def load_run(directory: Path) -> dict[int, dict[str, Any]]:
    artifacts: dict[int, dict[str, Any]] = {}
    for milestone in (1, 2, 3):
        path = directory / f"milestone{milestone}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing required artifact: {path}")
        try:
            with path.open("r", encoding="utf-8") as handle:
                artifacts[milestone] = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON artifact: {path}") from exc
    return artifacts


def nested_value(data: dict[str, Any], path: tuple[str, ...]) -> float | int | None:
    value: Any = data
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def performance_change(
    baseline: float | int | None,
    candidate: float | int | None,
    direction: str,
) -> float | None:
    if (
        baseline is None
        or candidate is None
        or direction == "neutral"
        or baseline == 0
    ):
        return None
    sign = 1.0 if direction == "higher" else -1.0
    return sign * (float(candidate) - float(baseline)) / abs(float(baseline)) * 100.0


def milestone_valid(artifact: dict[str, Any], milestone: int) -> bool:
    return milestone == 1 or artifact.get("evaluation_valid") is True


def comparison_rows(
    small: dict[int, dict[str, Any]],
    medium: dict[int, dict[str, Any]],
    high: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for metric in METRICS:
        small_value = nested_value(small[metric.milestone], metric.path)
        medium_value = nested_value(medium[metric.milestone], metric.path)
        high_value = nested_value(high[metric.milestone], metric.path)
        medium_change = performance_change(
            small_value, medium_value, metric.direction
        )
        high_change = performance_change(small_value, high_value, metric.direction)
        high_vs_medium_change = performance_change(
            medium_value, high_value, metric.direction
        )
        small_valid = milestone_valid(small[metric.milestone], metric.milestone)
        medium_source_valid = milestone_valid(
            medium[metric.milestone], metric.milestone
        )
        high_source_valid = milestone_valid(
            high[metric.milestone], metric.milestone
        )
        medium_valid = small_valid and medium_source_valid
        high_valid = small_valid and high_source_valid
        high_vs_medium_valid = medium_source_valid and high_source_valid
        invalid_runs = [
            label
            for label, valid in (
                ("LI-Small", small_valid),
                ("LI-Medium", milestone_valid(medium[metric.milestone], metric.milestone)),
                ("HI-Small", milestone_valid(high[metric.milestone], metric.milestone)),
            )
            if not valid
        ]
        rows.append(
            {
                "section": metric.section,
                "metric": metric.name,
                "direction": metric.direction,
                "li_small": small_value,
                "li_medium": medium_value,
                "hi_small": high_value,
                "medium_vs_li_relative_performance_change_percent": medium_change,
                "medium_vs_li_drop_gt_10_percent": (
                    medium_change is not None and medium_change < -10.0
                ),
                "medium_vs_li_comparison_valid": medium_valid,
                "high_vs_li_relative_performance_change_percent": high_change,
                "high_vs_li_drop_gt_10_percent": (
                    high_change is not None and high_change < -10.0
                ),
                "high_vs_li_comparison_valid": high_valid,
                "high_vs_medium_relative_performance_change_percent": (
                    high_vs_medium_change
                ),
                "high_vs_medium_drop_gt_10_percent": (
                    high_vs_medium_change is not None
                    and high_vs_medium_change < -10.0
                ),
                "high_vs_medium_comparison_valid": high_vs_medium_valid,
                "note": (
                    ""
                    if not invalid_runs
                    else "Raw comparison only; invalid evaluation: "
                    + ", ".join(invalid_runs)
                    + "."
                ),
                "percent": metric.percent,
            }
        )
    return rows


def format_value(value: float | int | None, percent: bool = False) -> str:
    if value is None:
        return "N/A"
    if percent:
        return f"{float(value) * 100:.2f}%"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{float(value):.6g}"


def format_change(value: float | None) -> str:
    return "N/A" if value is None else f"{value:+.2f}%"


def sampling_note(artifact: dict[str, Any], label: str) -> str:
    sampling = artifact.get("sampling")
    if not isinstance(sampling, dict):
        return (
            f"- **{label}:** sampling metadata is absent; treat legacy Stage 2/3 "
            "metrics according to their `evaluation_valid` flag."
        )
    source = sampling.get("source_prevalence", {})
    cohort = sampling.get("cohort_prevalence", {})
    return (
        f"- **{label}:** `population_representative={str(sampling.get('population_representative')).lower()}`; "
        f"source Test prevalence={format_value(source.get('test'), percent=True)}, "
        f"cohort Test prevalence={format_value(cohort.get('test'), percent=True)}."
    )


def verdict(
    small: dict[int, dict[str, Any]],
    medium: dict[int, dict[str, Any]],
    high: dict[int, dict[str, Any]],
) -> str:
    small_valid = milestone_valid(small[2], 2) and milestone_valid(small[3], 3)
    medium_valid = milestone_valid(medium[2], 2) and milestone_valid(medium[3], 3)
    high_valid = milestone_valid(high[2], 2) and milestone_valid(high[3], 3)

    valid_labels = [
        label
        for label, valid in (
            ("LI-Small", small_valid),
            ("LI-Medium", medium_valid),
            ("HI-Small", high_valid),
        )
        if valid
    ]
    parts = []
    if valid_labels:
        parts.append(
            f"Valid Stage 2/3 evaluations are available for {', '.join(valid_labels)}."
        )
    if not small_valid:
        parts.append(
            "LI-Small Stage 2/3 results are smoke-only and must not be used to "
            "claim relative model performance."
        )
    for label, run, valid in (
        ("LI-Medium", medium, medium_valid),
        ("HI-Small", high, high_valid),
    ):
        scores = [
            nested_value(run[2], ("test_pr_auc", model))
            for model in ("pqk", "rbf", "polynomial")
        ]
        if valid and all(score is not None for score in scores):
            pqk, rbf, polynomial = scores
            winner = max(
                (("PQK", pqk), ("RBF", rbf), ("Polynomial", polynomial)),
                key=lambda item: item[1],
            )[0]
            parts.append(f"On {label}, {winner} is the strongest diagnostic-cohort kernel.")
    parts.append(
        "Stage 2/3 cohorts are stratified diagnostics rather than population-level "
        "AML estimates; repeated temporal cohorts and larger landmark runs remain required."
    )
    return " ".join(parts)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "section",
        "metric",
        "direction",
        "li_small",
        "li_medium",
        "hi_small",
        "medium_vs_li_relative_performance_change_percent",
        "medium_vs_li_drop_gt_10_percent",
        "medium_vs_li_comparison_valid",
        "high_vs_li_relative_performance_change_percent",
        "high_vs_li_drop_gt_10_percent",
        "high_vs_li_comparison_valid",
        "high_vs_medium_relative_performance_change_percent",
        "high_vs_medium_drop_gt_10_percent",
        "high_vs_medium_comparison_valid",
        "note",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})


def write_markdown(
    path: Path,
    rows: list[dict[str, Any]],
    small: dict[int, dict[str, Any]],
    medium: dict[int, dict[str, Any]],
    high: dict[int, dict[str, Any]],
) -> None:
    lines = [
        "# LI-Small vs LI-Medium vs HI-Small Comparison",
        "",
        "> Relative performance changes include LI-Small-baseline columns and a "
        "direct HI-Small vs LI-Medium column. "
        "Positive values improve in the metric's preferred direction. "
        "**DROP >10%** flags a relative performance decrease greater than 10%.",
        "",
    ]
    current_section = None
    for row in rows:
        if row["section"] != current_section:
            current_section = row["section"]
            lines.extend(
                [
                    f"## {current_section}",
                    "",
                    "| Metric | LI-Small | LI-Medium | HI-Small | Medium vs LI | Medium flag | HI vs LI | HI flag | HI vs Medium | HI/Medium flag |",
                    "|---|---:|---:|---:|---:|:---:|---:|:---:|---:|:---:|",
                ]
            )
        medium_flag = (
            "**DROP >10%**" if row["medium_vs_li_drop_gt_10_percent"] else ""
        )
        high_flag = "**DROP >10%**" if row["high_vs_li_drop_gt_10_percent"] else ""
        if not row["medium_vs_li_comparison_valid"]:
            medium_flag = f"{medium_flag} invalid".strip()
        if not row["high_vs_li_comparison_valid"]:
            high_flag = f"{high_flag} invalid".strip()
        high_vs_medium_flag = (
            "**DROP >10%**"
            if row["high_vs_medium_drop_gt_10_percent"]
            else ""
        )
        if not row["high_vs_medium_comparison_valid"]:
            high_vs_medium_flag = f"{high_vs_medium_flag} invalid".strip()
        lines.append(
            f"| {row['metric']} | {format_value(row['li_small'], row['percent'])} "
            f"| {format_value(row['li_medium'], row['percent'])} "
            f"| {format_value(row['hi_small'], row['percent'])} "
            f"| {format_change(row['medium_vs_li_relative_performance_change_percent'])} "
            f"| {medium_flag} "
            f"| {format_change(row['high_vs_li_relative_performance_change_percent'])} "
            f"| {high_flag} "
            f"| {format_change(row['high_vs_medium_relative_performance_change_percent'])} "
            f"| {high_vs_medium_flag} |"
        )
        next_rows = rows[rows.index(row) + 1 :]
        if not next_rows or next_rows[0]["section"] != current_section:
            lines.append("")

    lines.extend(
        [
            "## 5. Scientific qualification",
            "",
            sampling_note(small[2], "LI-Small"),
            sampling_note(medium[2], "LI-Medium"),
            sampling_note(high[2], "HI-Small"),
            (
                f"- LI-Small Stage 2 evaluation valid: "
                f"`{str(small[2].get('evaluation_valid')).lower()}`; "
                f"Stage 3 valid: `{str(small[3].get('evaluation_valid')).lower()}`."
            ),
            (
                f"- LI-Medium Stage 2 evaluation valid: "
                f"`{str(medium[2].get('evaluation_valid')).lower()}`; "
                f"Stage 3 valid: `{str(medium[3].get('evaluation_valid')).lower()}`."
            ),
            (
                f"- HI-Small Stage 2 evaluation valid: "
                f"`{str(high[2].get('evaluation_valid')).lower()}`; "
                f"Stage 3 valid: `{str(high[3].get('evaluation_valid')).lower()}`."
            ),
            "- Flags attached to invalid comparisons expose raw numerical drops but are not evidence of model regression.",
            "",
            "## Verdict",
            "",
            verdict(small, medium, high),
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare saved LI-Small, LI-Medium, and HI-Small artifacts."
    )
    parser.add_argument("--small-dir", type=Path, default=Path("artifacts/small"))
    parser.add_argument("--medium-dir", type=Path, default=Path("artifacts/medium"))
    parser.add_argument("--high-dir", type=Path, default=Path("artifacts/high"))
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path("results/cross_dataset_comparison.md"),
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=Path("results/cross_dataset_comparison.csv"),
    )
    args = parser.parse_args()

    small = load_run(args.small_dir)
    medium = load_run(args.medium_dir)
    high = load_run(args.high_dir)
    rows = comparison_rows(small, medium, high)
    write_markdown(args.markdown_output, rows, small, medium, high)
    write_csv(args.csv_output, rows)
    print(f"Markdown comparison: {args.markdown_output}")
    print(f"CSV comparison: {args.csv_output}")


if __name__ == "__main__":
    main()
