"""Regenerate Markdown results tables directly from saved eval/runs/*.json files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def render_ablation_markdown(run_payload: dict[str, Any]) -> str:
    """Render a Markdown table from a saved retrieval ablation JSON payload."""
    cfg = run_payload["config"]
    status = (
        "Verified questions only"
        if cfg["verified_only"]
        else "PRELIMINARY — includes unverified draft questions (pending human review)"
    )
    lines = [
        f"### Retrieval Ablations (`{cfg['split']}` split, n={cfg['n_questions']})",
        "",
        f"- **Status:** {status}",
        f"- **Models:** `{cfg['embed_model']}` + `{cfg['rerank_model']}` on `{cfg['device']}`",
        f"- **Run timestamp:** `{run_payload['generated_at']}`",
        "",
        (
            "| Setup | Chunking | Citation Lookup | Recall@5 | Recall@10 "
            "| MRR | nDCG@10 | p50 (ms) | p95 (ms) |"
        ),
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in run_payload["results"]:
        cite = "yes" if row["use_citation_lookup"] else "no"
        lines.append(
            f"| `{row['name']}` | {row['chunking']} | {cite} "
            f"| {row['recall_5']:.3f} | {row['recall_10']:.3f} "
            f"| {row['mrr']:.3f} | {row['ndcg_10']:.3f} "
            f"| {row['p50_ms']:.1f} | {row['p95_ms']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def render_full_eval_markdown(run_payload: dict[str, Any]) -> str:
    """Render Markdown summary and per-category tables from a saved full eval JSON payload."""
    cfg = run_payload["config"]
    s = run_payload["summary"]
    status = (
        "Verified questions only"
        if cfg["verified_only"]
        else "PRELIMINARY — includes unverified draft questions (pending human review)"
    )
    judge_note = (
        f"`{cfg['judge_model']}` (same model as generator — uncalibrated until >=30 human labels)"
        if cfg.get("same_model_judge_warning")
        else f"`{cfg['judge_model']}`"
    )
    lines = [
        f"### End-to-End RAG Evaluation (`{cfg['split']}` split, n={s['n_total']})",
        "",
        f"- **Status:** {status}",
        f"- **Retrieval:** `{cfg['retrieval_mode']}` (top_k={cfg['top_k']})",
        f"- **Generator:** `{cfg['generator_provider']}/{cfg['generator_model']}`",
        f"- **Judge:** {judge_note}",
        f"- **Run timestamp:** `{run_payload['generated_at']}`",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Unretrieved citations (must be 0) | {s['unretrieved_citations_total']} |",
        f"| Language match rate | {s['language_match_rate']:.3f} |",
        (
            f"| Citation precision (answerable, n={s['n_answerable']}) "
            f"| {s['citation_precision']:.3f} |"
        ),
        f"| Citation recall (answerable, n={s['n_answerable']}) | {s['citation_recall']:.3f} |",
        f"| Faithfulness (LLM judge) | {s['faithfulness_llm_judge']:.3f} |",
        f"| Correctness (LLM judge) | {s['correctness_llm_judge']:.3f} |",
        f"| Refusal accuracy (all, n={s['n_total']}) | {s['refusal_accuracy']:.3f} |",
        f"| Latency p50 / p95 (ms) | {s['latency_p50_ms']:.1f} / {s['latency_p95_ms']:.1f} |",
        f"| Cost per question (USD) | ${s['cost_per_question_usd']:.4f} |",
        "",
        (
            "| Category | n | Refusal Acc | Cite Prec | Cite Rec "
            "| Faithfulness (judge) | Correctness (judge) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cat, m in run_payload["by_category"].items():
        cp = f"{m['citation_precision']:.3f}" if m["citation_precision"] is not None else "—"
        cr = f"{m['citation_recall']:.3f}" if m["citation_recall"] is not None else "—"
        fa = f"{m['faithfulness']:.3f}" if m["faithfulness"] is not None else "—"
        co = f"{m['correctness']:.3f}" if m["correctness"] is not None else "—"
        lines.append(
            f"| `{cat}` | {m['count']} | {m['refusal_accuracy']:.3f} | {cp} | {cr} | {fa} | {co} |"
        )
    return "\n".join(lines) + "\n"


RESULTS_START = "<!-- RESULTS:START -->"
RESULTS_END = "<!-- RESULTS:END -->"


def update_readme_results(readme_path: Path, rendered_markdown: str) -> None:
    """Replace the delimited RESULTS block inside README.md with script-generated tables."""
    text = readme_path.read_text(encoding="utf-8")
    start_idx = text.find(RESULTS_START)
    end_idx = text.find(RESULTS_END)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        raise ValueError(f"{readme_path} must contain {RESULTS_START} and {RESULTS_END} markers.")
    updated = (
        text[: start_idx + len(RESULTS_START)]
        + "\n\n"
        + rendered_markdown.strip()
        + "\n\n"
        + text[end_idx:]
    )
    readme_path.write_text(updated, encoding="utf-8")


def main() -> None:
    """CLI entry point to render saved ablation and full-eval JSON files into Markdown."""
    parser = argparse.ArgumentParser(description="Render evaluation results tables from JSON runs.")
    parser.add_argument(
        "run_files",
        type=Path,
        nargs="*",
        default=[
            Path("eval/runs/retrieval_ablation_dev_draft_unverified.json"),
            Path("eval/runs/full_eval_dev_draft_unverified.json"),
        ],
    )
    parser.add_argument(
        "--write-readme",
        type=Path,
        default=None,
        help="Write rendered tables into the <!-- RESULTS:START/END --> block of README.md.",
    )
    args = parser.parse_args()
    sections: list[str] = []
    for path in args.run_files:
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if "results" in data:
            sections.append(render_ablation_markdown(data))
        elif "summary" in data:
            sections.append(render_full_eval_markdown(data))

    combined = "\n".join(sections)
    if args.write_readme is not None:
        update_readme_results(args.write_readme, combined)
        print(f"Updated {args.write_readme} from {len(sections)} run file(s).")
    else:
        print(combined)


if __name__ == "__main__":
    main()
