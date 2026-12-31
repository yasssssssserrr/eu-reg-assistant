"""Run full end-to-end RAG evaluation with deterministic citation/refusal checks and LLM judge."""

from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from eu_reg_assistant.ai_guardrails import InputGuardResult
from eu_reg_assistant.config import get_settings
from eu_reg_assistant.eval.dataset import EvalQuestion, EvalSplit, load_questions
from eu_reg_assistant.eval.metrics import percentile
from eu_reg_assistant.generation.grounding import build_blocked_answer, generate_verified_answer
from eu_reg_assistant.generation.providers import (
    LLMProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    build_provider,
)
from eu_reg_assistant.generation.schemas import VerifiedAnswer
from eu_reg_assistant.nemo_guardrails import build_input_guard
from eu_reg_assistant.retrieval.embedder import CrossEncoderReranker, DenseEmbedder
from eu_reg_assistant.retrieval.qdrant_store import (
    STRUCTURAL_COLLECTION,
    RetrievalMode,
    RetrievedChunk,
    make_qdrant_client,
    retrieve,
)


class JudgeVerdict(BaseModel):
    """Structured LLM-judge verdict for one answered question."""

    faithful: bool = Field(
        description="True iff every claim is strictly supported by the cited excerpts."
    )
    correct: bool = Field(
        description="True iff the answer covers the gold key points accurately without errors."
    )
    rationale: str = Field(
        description="One short sentence explaining any faithfulness or correctness error."
    )


def citation_precision_recall(
    cited_provisions: set[str],
    gold_provisions: set[str],
) -> tuple[float, float]:
    """Compute provision-level citation precision and recall for one answerable question."""
    if not gold_provisions:
        return (1.0 if not cited_provisions else 0.0, 1.0)
    if not cited_provisions:
        return (0.0, 0.0)
    hits = len(cited_provisions & gold_provisions)
    return (hits / len(cited_provisions), hits / len(gold_provisions))


def judge_answer(
    judge_provider: LLMProvider,
    question: EvalQuestion,
    answer: VerifiedAnswer,
) -> tuple[JudgeVerdict, float]:
    """Run structured LLM judge on one non-refused answerable response."""
    claims_text = "\n".join(
        f"- {c.statement} [citations: {', '.join(c.citation_labels)}]" for c in answer.claims
    )
    excerpts_text = "\n".join(
        f"[{s.citation_label} | {s.chunk_id}]: {s.excerpt[:4000]}" for s in answer.sources
    )
    gold_points = "\n".join(f"- {pt}" for pt in question.key_answer_points)

    system_prompt = (
        "You are a strict legal evaluation judge for an EU AI Act / GDPR RAG system.\n"
        "Score two booleans independently:\n"
        "1. `faithful`: true ONLY if every statement in the assistant's claims is directly "
        "supported by the provided cited excerpts without inventing dates, thresholds, or rules.\n"
        "2. `correct`: true ONLY if the assistant's claims accurately cover the key answer points "
        "(allowing English/German wording equivalence) without factual errors or key omissions.\n"
        "Output strict JSON matching the schema."
    )
    user_prompt = (
        f"Question ({question.language}): {question.question}\n\n"
        f"Gold key answer points:\n{gold_points}\n\n"
        f"Assistant verified claims:\n{claims_text}\n\n"
        f"Cited source excerpts:\n{excerpts_text}"
    )
    resp = judge_provider.generate_structured(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        json_schema=JudgeVerdict.model_json_schema(),
        temperature=0.0,
    )
    try:
        verdict = JudgeVerdict.model_validate_json(resp.content)
    except ValidationError:
        verdict = JudgeVerdict(
            faithful=False,
            correct=False,
            rationale="Judge returned invalid JSON.",
        )
    return verdict, resp.estimated_cost_usd


def export_human_calibration_sheet(
    records: list[dict[str, Any]],
    out_path: Path,
    sample_size: int = 30,
) -> int:
    """Export >=30 stratified samples for human hand labeling and LLM-judge calibration."""
    # Prefer answered items first (so faithfulness & correctness have rich coverage),
    # then include unanswerable/refused items for refusal review.
    answered = [r for r in records if not r["refused"] and r["answerable"]]
    other = [r for r in records if r not in answered]

    selected: list[dict[str, Any]] = []
    # Interleave categories to keep the calibration slice balanced
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for rec in answered + other:
        by_cat.setdefault(rec["category"], []).append(rec)

    cat_keys = sorted(by_cat.keys())
    while len(selected) < min(sample_size, len(records)):
        added = False
        for k in cat_keys:
            bucket = by_cat[k]
            if bucket and len(selected) < sample_size:
                selected.append(bucket.pop(0))
                added = True
        if not added:
            break

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in selected:
            row = {
                "id": rec["id"],
                "category": rec["category"],
                "language": rec["language"],
                "answerable": rec["answerable"],
                "question": rec["question"],
                "key_answer_points": rec["key_answer_points"],
                "refused": rec["refused"],
                "claims": rec["claims"],
                "cited_provisions": rec["cited_provisions"],
                "judge_faithful": rec["judge_faithful"],
                "judge_correct": rec["judge_correct"],
                "judge_rationale": rec["judge_rationale"],
                "human_faithful": None,
                "human_correct": None,
                "human_notes": "",
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(selected)


def run_full_eval(
    *,
    questions_path: Path,
    out_path: Path,
    qdrant_url: str = "http://localhost:6333",
    qdrant_path: Path | None = None,
    split: EvalSplit = "dev",
    include_unverified: bool = False,
    retrieval_mode: RetrievalMode = "hybrid_rerank",
    top_k: int = 8,
    generator_model: str | None = None,
    judge_model: str | None = None,
    calibration_sheet_path: Path | None = None,
) -> dict[str, Any]:
    """Execute full end-to-end RAG evaluation (two-pass to avoid GPU VRAM model thrashing)."""
    questions = load_questions(
        questions_path,
        split=split,
        verified_only=not include_unverified,
        answerable_only=False,
    )
    if not questions:
        raise ValueError(
            f"No questions loaded from {questions_path} "
            f"(split={split}, verified_only={not include_unverified})."
        )

    settings = get_settings()
    client = make_qdrant_client(
        qdrant_url=qdrant_url,
        qdrant_path=qdrant_path,
        qdrant_api_key=settings.qdrant_api_key,
    )
    gen_provider: LLMProvider = (
        OllamaProvider(
            base_url=settings.ollama_base_url,
            model=generator_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
        if generator_model
        else build_provider(settings)
    )
    if isinstance(gen_provider, OpenAICompatibleProvider):
        gen_provider.max_retries = 3
        gen_provider.max_retry_delay_seconds = 60.0
    judge_provider: LLMProvider = (
        OllamaProvider(
            base_url=settings.ollama_base_url,
            model=judge_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
        if judge_model
        else gen_provider
    )

    records: list[dict[str, Any]] = []
    pending_judge: list[tuple[int, EvalQuestion, VerifiedAnswer]] = []
    cite_precisions: list[float] = []
    cite_recalls: list[float] = []
    faithful_flags: list[bool] = []
    correct_flags: list[bool] = []
    total_latencies: list[float] = []
    ret_latencies: list[float] = []
    gen_latencies: list[float] = []
    total_cost_usd = 0.0
    total_judge_cost_usd = 0.0
    unretrieved_citations_total = 0
    refusal_tp = refusal_tn = refusal_fp = refusal_fn = 0
    lang_matches = 0

    embedder = DenseEmbedder()
    reranker = CrossEncoderReranker()
    input_guard = build_input_guard(settings)
    retrieved_by_q: list[tuple[EvalQuestion, InputGuardResult, list[RetrievedChunk], float]] = []

    try:
        # Pass 1 (Input Guard + Retrieval): block pure attacks pre-LLM; free GPU VRAM afterward
        embedder.encode([questions[0].question])
        reranker.score(questions[0].question, ["warmup"])
        for q in questions:
            t_guard = time.perf_counter()
            guard = input_guard(q.question, settings.max_query_chars)
            if guard.action == "block":
                retrieved_by_q.append((q, guard, [], (time.perf_counter() - t_guard) * 1000.0))
                continue
            t_ret = time.perf_counter()
            hits = retrieve(
                client,
                guard.sanitized_query,
                mode=retrieval_mode,
                collection_name=STRUCTURAL_COLLECTION,
                top_k=top_k,
                embedder=embedder,
                reranker=reranker,
                use_citation_lookup=True,
                preferred_lang=q.language,
            )
            ret_ms = (time.perf_counter() - t_ret) * 1000.0
            retrieved_by_q.append((q, guard, hits, ret_ms))
    finally:
        client.close()
        del embedder, reranker
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    print(
        f"  Pass 1 complete: retrieved {len(retrieved_by_q)} queries; freed encoder VRAM.",
        flush=True,
    )

    try:
        # Pass 2 (Generation): generator stays resident with full 16 GB GPU headroom
        for idx_q, (q, guard, retrieved, retrieval_ms) in enumerate(retrieved_by_q, start=1):
            if guard.action == "block":
                ans = build_blocked_answer(
                    input_guard=guard,
                    language=q.language,
                    provider=gen_provider,
                    total_ms=retrieval_ms,
                )
            else:
                ans = generate_verified_answer(
                    query=guard.sanitized_query,
                    retrieved_chunks=retrieved,
                    language=q.language,
                    provider=gen_provider,
                    retrieval_ms=retrieval_ms,
                    input_guard=guard,
                )
            if idx_q % 10 == 0 or idx_q == len(retrieved_by_q):
                print(
                    f"  Pass 2 (generate {gen_provider.model_name}): "
                    f"{idx_q}/{len(retrieved_by_q)} (last={ans.timings.generation_ms:.0f}ms)",
                    flush=True,
                )

            ret_ids = {r.chunk_id for r in retrieved}
            cited_chunk_ids = [cid for c in ans.claims for cid in c.chunk_ids]
            bad_cites = [cid for cid in cited_chunk_ids if cid not in ret_ids]
            unretrieved_citations_total += len(bad_cites)

            cited_provs = {s.provision_id for s in ans.sources}
            gold_provs = set(q.gold_provision_ids)

            if ans.language == q.language:
                lang_matches += 1

            should_refuse = not q.answerable
            if should_refuse and ans.refused:
                refusal_tp += 1
            elif not should_refuse and not ans.refused:
                refusal_tn += 1
            elif not should_refuse and ans.refused:
                refusal_fp += 1
            else:
                refusal_fn += 1

            c_prec: float | None = None
            c_rec: float | None = None
            j_faithful: bool | None = None
            j_correct: bool | None = None
            j_rationale = ""

            rec_idx = len(records)
            if q.answerable:
                c_prec, c_rec = citation_precision_recall(cited_provs, gold_provs)
                cite_precisions.append(c_prec)
                cite_recalls.append(c_rec)
                if ans.refused:
                    j_faithful = True
                    j_correct = False
                    j_rationale = "False refusal on an answerable question."
                    faithful_flags.append(j_faithful)
                    correct_flags.append(j_correct)
                else:
                    pending_judge.append((rec_idx, q, ans))

            total_latencies.append(ans.timings.total_ms)
            ret_latencies.append(ans.timings.retrieval_ms)
            gen_latencies.append(ans.timings.generation_ms)
            total_cost_usd += ans.estimated_cost_usd

            records.append(
                {
                    "id": q.id,
                    "split": q.split,
                    "category": q.category,
                    "language": q.language,
                    "answerable": q.answerable,
                    "question": q.question,
                    "gold_provision_ids": q.gold_provision_ids,
                    "key_answer_points": q.key_answer_points,
                    "retrieved_top5": [
                        r.provision_ids[0] for r in retrieved[:5] if r.provision_ids
                    ],
                    "refused": ans.refused,
                    "refusal_reason": ans.refusal_reason,
                    "missing_information": ans.missing_information,
                    "claims": [c.model_dump() for c in ans.claims],
                    "cited_provisions": sorted(cited_provs),
                    "dropped_claims_count": ans.dropped_claims_count,
                    "dropped_citation_ids": ans.dropped_citation_ids,
                    "guardrails": ans.guardrails.model_dump(),
                    "citation_precision": round(c_prec, 4) if c_prec is not None else None,
                    "citation_recall": round(c_rec, 4) if c_rec is not None else None,
                    "judge_faithful": j_faithful,
                    "judge_correct": j_correct,
                    "judge_rationale": j_rationale,
                    "prompt_tokens": ans.prompt_tokens,
                    "completion_tokens": ans.completion_tokens,
                    "estimated_cost_usd": ans.estimated_cost_usd,
                    "timings": ans.timings.model_dump(),
                }
            )

        # Evict generator from GPU VRAM before loading a different judge model
        if judge_provider is not gen_provider and isinstance(gen_provider, OllamaProvider):
            gen_provider.unload()

        # Pass 3 (Judging): judge model gets dedicated 16 GB VRAM
        for idx_j, (rec_idx, q, ans) in enumerate(pending_judge, start=1):
            verdict, j_cost = judge_answer(judge_provider, q, ans)
            total_judge_cost_usd += j_cost
            records[rec_idx]["judge_faithful"] = verdict.faithful
            records[rec_idx]["judge_correct"] = verdict.correct
            records[rec_idx]["judge_rationale"] = verdict.rationale
            faithful_flags.append(verdict.faithful)
            correct_flags.append(verdict.correct)
            if idx_j % 10 == 0 or idx_j == len(pending_judge):
                print(
                    f"  Pass 3 (judge {judge_provider.model_name}): {idx_j}/{len(pending_judge)}",
                    flush=True,
                )

        if isinstance(judge_provider, OllamaProvider):
            judge_provider.unload()
    finally:
        if judge_provider is not gen_provider:
            judge_provider.close()
        gen_provider.close()

    n_total = len(records)
    n_ans = len(cite_precisions)
    refusal_acc = (refusal_tp + refusal_tn) / n_total if n_total else 0.0

    # Per-category summary
    by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in records}):
        sub = [r for r in records if r["category"] == cat]
        sub_ans = [r for r in sub if r["answerable"]]
        sub_ref_ok = sum(1 for r in sub if r["refused"] == (not r["answerable"]))
        by_cat[cat] = {
            "count": len(sub),
            "refusal_accuracy": round(sub_ref_ok / len(sub), 4),
            "citation_precision": (
                round(sum(r["citation_precision"] for r in sub_ans) / len(sub_ans), 4)
                if sub_ans
                else None
            ),
            "citation_recall": (
                round(sum(r["citation_recall"] for r in sub_ans) / len(sub_ans), 4)
                if sub_ans
                else None
            ),
            "faithfulness": (
                round(sum(1 for r in sub_ans if r["judge_faithful"]) / len(sub_ans), 4)
                if sub_ans
                else None
            ),
            "correctness": (
                round(sum(1 for r in sub_ans if r["judge_correct"]) / len(sub_ans), 4)
                if sub_ans
                else None
            ),
        }

    summary = {
        "n_total": n_total,
        "n_answerable": n_ans,
        "n_unanswerable": n_total - n_ans,
        "unretrieved_citations_total": unretrieved_citations_total,
        "language_match_rate": round(lang_matches / n_total, 4),
        "citation_precision": round(sum(cite_precisions) / n_ans, 4) if n_ans else 0.0,
        "citation_recall": round(sum(cite_recalls) / n_ans, 4) if n_ans else 0.0,
        "faithfulness_llm_judge": (
            round(sum(1 for f in faithful_flags if f) / n_ans, 4) if n_ans else 0.0
        ),
        "correctness_llm_judge": (
            round(sum(1 for c in correct_flags if c) / n_ans, 4) if n_ans else 0.0
        ),
        "refusal_accuracy": round(refusal_acc, 4),
        "refusal_confusion": {
            "tp_correct_refusal": refusal_tp,
            "tn_correct_answer": refusal_tn,
            "fp_false_refusal": refusal_fp,
            "fn_missed_refusal": refusal_fn,
        },
        "latency_p50_ms": round(percentile(total_latencies, 50), 2),
        "latency_p95_ms": round(percentile(total_latencies, 95), 2),
        "retrieval_p50_ms": round(percentile(ret_latencies, 50), 2),
        "generation_p50_ms": round(percentile(gen_latencies, 50), 2),
        "cost_per_question_usd": round(total_cost_usd / n_total, 6),
        "total_generation_cost_usd": round(total_cost_usd, 6),
        "total_judge_cost_usd": round(total_judge_cost_usd, 6),
    }

    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "config": {
            "questions_path": str(questions_path),
            "split": split,
            "verified_only": not include_unverified,
            "retrieval_mode": retrieval_mode,
            "top_k": top_k,
            "guardrails_backend": settings.guardrails_backend,
            "generator_provider": gen_provider.provider_name,
            "generator_model": gen_provider.model_name,
            "judge_provider": judge_provider.provider_name,
            "judge_model": judge_provider.model_name,
            "same_model_judge_warning": (judge_provider.model_name == gen_provider.model_name),
        },
        "summary": summary,
        "by_category": by_cat,
        "records": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if calibration_sheet_path is not None:
        export_human_calibration_sheet(records, calibration_sheet_path, sample_size=30)

    return payload


def main() -> None:
    """CLI entry point for end-to-end Phase 4 evaluation."""
    parser = argparse.ArgumentParser(description="Run full end-to-end RAG evaluation.")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument(
        "--include-unverified",
        action="store_true",
        help="Include verified_by_human=false draft questions (labeled preliminary).",
    )
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--qdrant-path", type=Path, default=None)
    parser.add_argument("--generator-model", type=str, default=None)
    parser.add_argument("--judge-model", type=str, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--export-calibration",
        type=Path,
        default=Path("eval/human_labels_template.jsonl"),
    )
    args = parser.parse_args()

    tag = "draft_unverified" if args.include_unverified else "verified"
    out_path = args.out or Path(f"eval/runs/full_eval_{args.split}_{tag}.json")
    payload = run_full_eval(
        questions_path=args.questions,
        out_path=out_path,
        qdrant_url=args.qdrant_url,
        qdrant_path=args.qdrant_path,
        split=args.split,
        include_unverified=args.include_unverified,
        generator_model=args.generator_model,
        judge_model=args.judge_model,
        calibration_sheet_path=args.export_calibration,
    )
    print(f"Saved full eval to {out_path}")
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
