"""Compute percent agreement and Cohen's kappa between LLM judge and human hand labels."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from eu_reg_assistant.eval.review_io import load_jsonl

MIN_CALIBRATION_SAMPLES = 30


def cohens_kappa(y_true: Sequence[bool], y_pred: Sequence[bool]) -> tuple[float, float]:
    """Return (percent_agreement, cohens_kappa) for two binary label sequences."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("Label sequences must be non-empty and of equal length.")

    n = len(y_true)
    tp = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a and b)
    tn = sum(1 for a, b in zip(y_true, y_pred, strict=True) if not a and not b)
    fp = sum(1 for a, b in zip(y_true, y_pred, strict=True) if not a and b)
    fn = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a and not b)

    p_o = (tp + tn) / n
    p_yes = ((tp + fn) / n) * ((tp + fp) / n)
    p_no = ((tn + fp) / n) * ((tn + fn) / n)
    p_e = p_yes + p_no

    if abs(1.0 - p_e) < 1e-12:
        kappa = 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)
    return round(p_o, 4), round(kappa, 4)


def compute_judge_agreement(labels_path: Path) -> dict[str, Any]:
    """Compute faithfulness and correctness agreement from a human-labeled JSONL file."""
    rows = load_jsonl(labels_path)

    faith_pairs = [
        (bool(r["human_faithful"]), bool(r["judge_faithful"]))
        for r in rows
        if r.get("human_faithful") is not None and r.get("judge_faithful") is not None
    ]
    corr_pairs = [
        (bool(r["human_correct"]), bool(r["judge_correct"]))
        for r in rows
        if r.get("human_correct") is not None and r.get("judge_correct") is not None
    ]

    result: dict[str, Any] = {
        "labels_path": str(labels_path),
        "total_rows": len(rows),
        "min_required_samples": MIN_CALIBRATION_SAMPLES,
    }
    if faith_pairs:
        pct, k = cohens_kappa([a for a, _ in faith_pairs], [b for _, b in faith_pairs])
        result["faithfulness"] = {
            "n_labeled": len(faith_pairs),
            "meets_min_30": len(faith_pairs) >= MIN_CALIBRATION_SAMPLES,
            "percent_agreement": pct,
            "cohens_kappa": k,
        }
    else:
        result["faithfulness"] = {"n_labeled": 0, "meets_min_30": False}

    if corr_pairs:
        pct, k = cohens_kappa([a for a, _ in corr_pairs], [b for _, b in corr_pairs])
        result["correctness"] = {
            "n_labeled": len(corr_pairs),
            "meets_min_30": len(corr_pairs) >= MIN_CALIBRATION_SAMPLES,
            "percent_agreement": pct,
            "cohens_kappa": k,
        }
    else:
        result["correctness"] = {"n_labeled": 0, "meets_min_30": False}

    return result


def main() -> None:
    """CLI entry point to report LLM-judge vs. human agreement."""
    parser = argparse.ArgumentParser(description="Compare LLM judge with human hand labels.")
    parser.add_argument("labels_path", type=Path, default=Path("eval/human_labels.jsonl"))
    args = parser.parse_args()
    print(json.dumps(compute_judge_agreement(args.labels_path), indent=2))


if __name__ == "__main__":
    main()
