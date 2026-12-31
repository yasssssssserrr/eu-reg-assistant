"""Phase 4 unit tests: citation precision/recall, Cohen's kappa, and Markdown table rendering."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eu_reg_assistant.eval.judge_agreement import cohens_kappa, compute_judge_agreement
from eu_reg_assistant.eval.render_results import (
    RESULTS_END,
    RESULTS_START,
    render_full_eval_markdown,
    update_readme_results,
)
from eu_reg_assistant.eval.review_io import load_jsonl, save_jsonl_atomic
from eu_reg_assistant.eval.run_full_eval import (
    citation_precision_recall,
    export_human_calibration_sheet,
)


def test_citation_precision_and_recall() -> None:
    """Provision-level citation precision and recall handle partial, exact, and empty sets."""
    assert citation_precision_recall({"a", "b"}, {"a", "b"}) == (1.0, 1.0)
    assert citation_precision_recall({"a", "x"}, {"a", "b"}) == (0.5, 0.5)
    assert citation_precision_recall(set(), {"a"}) == (0.0, 0.0)


def test_cohens_kappa_and_agreement_report(tmp_path: Path) -> None:
    """Cohen's kappa computes exact agreement and flags when <30 samples are labeled."""
    pct, k = cohens_kappa([True, True, False, False], [True, True, False, False])
    assert pct == 1.0
    assert k == 1.0

    # 3/4 agreement with balanced marginals -> expected chance = 0.5 -> kappa = 0.5
    pct2, k2 = cohens_kappa([True, True, False, False], [True, False, False, False])
    assert pct2 == 0.75
    assert k2 == pytest.approx(0.5, abs=0.01)

    labels_file = tmp_path / "labels.jsonl"
    rows = [
        {
            "id": f"q{i}",
            "human_faithful": True,
            "judge_faithful": True,
            "human_correct": i % 2 == 0,
            "judge_correct": i % 2 == 0,
        }
        for i in range(30)
    ]
    labels_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    report = compute_judge_agreement(labels_file)
    assert report["faithfulness"]["meets_min_30"] is True
    assert report["faithfulness"]["cohens_kappa"] == 1.0
    assert report["correctness"]["meets_min_30"] is True
    assert report["correctness"]["cohens_kappa"] == 1.0


def test_export_calibration_sheet_and_render_full_eval(tmp_path: Path) -> None:
    """Calibration sheet exports stratified rows and Markdown renderer formats full eval JSON."""
    records = [
        {
            "id": f"q{i}",
            "category": "direct_lookup" if i % 2 == 0 else "amended_2026",
            "language": "en",
            "answerable": True,
            "question": f"Q{i}?",
            "key_answer_points": ["pt"],
            "refused": False,
            "claims": [],
            "cited_provisions": ["ai_act:art_6:2"],
            "judge_faithful": True,
            "judge_correct": True,
            "judge_rationale": "ok",
        }
        for i in range(35)
    ]
    sheet = tmp_path / "sheet.jsonl"
    n_written = export_human_calibration_sheet(records, sheet, sample_size=30)
    assert n_written == 30
    assert len(sheet.read_text(encoding="utf-8").splitlines()) == 30

    md = render_full_eval_markdown(
        {
            "generated_at": "2026-12-24T00:00:00+00:00",
            "config": {
                "split": "dev",
                "verified_only": False,
                "retrieval_mode": "hybrid_rerank",
                "top_k": 8,
                "generator_provider": "ollama",
                "generator_model": "qwen2.5:7b",
                "judge_model": "qwen2.5:7b",
                "same_model_judge_warning": True,
            },
            "summary": {
                "n_total": 50,
                "n_answerable": 41,
                "n_unanswerable": 9,
                "unretrieved_citations_total": 0,
                "language_match_rate": 1.0,
                "citation_precision": 0.8,
                "citation_recall": 0.85,
                "faithfulness_llm_judge": 0.9,
                "correctness_llm_judge": 0.82,
                "refusal_accuracy": 0.92,
                "latency_p50_ms": 5000.0,
                "latency_p95_ms": 12000.0,
                "cost_per_question_usd": 0.0,
            },
            "by_category": {
                "direct_lookup": {
                    "count": 8,
                    "refusal_accuracy": 1.0,
                    "citation_precision": 0.9,
                    "citation_recall": 1.0,
                    "faithfulness": 1.0,
                    "correctness": 0.95,
                }
            },
        }
    )
    assert "Unretrieved citations (must be 0) | 0 |" in md
    assert "`direct_lookup`" in md

    readme = tmp_path / "README.md"
    readme.write_text(
        f"# Title\n{RESULTS_START}\nold\n{RESULTS_END}\nFooter\n",
        encoding="utf-8",
    )
    update_readme_results(readme, md)
    updated = readme.read_text(encoding="utf-8")
    assert "old" not in updated
    assert "`direct_lookup`" in updated
    assert "Footer" in updated

    jsonl_file = tmp_path / "review.jsonl"
    save_jsonl_atomic(jsonl_file, [{"id": "q001", "verified_by_human": True}])
    assert load_jsonl(jsonl_file) == [{"id": "q001", "verified_by_human": True}]
