"""Run reproducible retrieval ablations and save config + metrics per run."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eu_reg_assistant.config import get_settings
from eu_reg_assistant.eval.dataset import EvalSplit, load_questions
from eu_reg_assistant.eval.metrics import ndcg_at_k, percentile, recall_at_k, reciprocal_rank
from eu_reg_assistant.retrieval.embedder import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_RERANK_MODEL,
    CrossEncoderReranker,
    DenseEmbedder,
)
from eu_reg_assistant.retrieval.qdrant_store import (
    BASELINE_COLLECTION,
    STRUCTURAL_COLLECTION,
    RetrievalMode,
    make_qdrant_client,
    retrieve,
)

ABLATION_SETUPS: tuple[dict[str, Any], ...] = (
    {
        "name": "structural_keyword",
        "collection": STRUCTURAL_COLLECTION,
        "chunking": "structural",
        "mode": "keyword",
        "use_citation_lookup": False,
    },
    {
        "name": "structural_dense",
        "collection": STRUCTURAL_COLLECTION,
        "chunking": "structural",
        "mode": "dense",
        "use_citation_lookup": False,
    },
    {
        "name": "structural_hybrid",
        "collection": STRUCTURAL_COLLECTION,
        "chunking": "structural",
        "mode": "hybrid",
        "use_citation_lookup": False,
    },
    {
        "name": "structural_hybrid_citation",
        "collection": STRUCTURAL_COLLECTION,
        "chunking": "structural",
        "mode": "hybrid",
        "use_citation_lookup": True,
    },
    {
        "name": "structural_hybrid_rerank",
        "collection": STRUCTURAL_COLLECTION,
        "chunking": "structural",
        "mode": "hybrid_rerank",
        "use_citation_lookup": True,
    },
    {
        "name": "fixed_baseline_hybrid",
        "collection": BASELINE_COLLECTION,
        "chunking": "fixed_1200_200",
        "mode": "hybrid",
        "use_citation_lookup": False,
    },
    {
        "name": "fixed_baseline_hybrid_rerank",
        "collection": BASELINE_COLLECTION,
        "chunking": "fixed_1200_200",
        "mode": "hybrid_rerank",
        "use_citation_lookup": False,
    },
)


def run_ablations(
    *,
    questions_path: Path,
    out_path: Path,
    qdrant_url: str = "http://localhost:6333",
    qdrant_path: Path | None = None,
    split: EvalSplit = "dev",
    include_unverified: bool = False,
    top_k: int = 10,
) -> dict[str, Any]:
    """Run all retrieval ablation setups and persist config + metrics JSON."""
    questions = load_questions(
        questions_path,
        split=split,
        verified_only=not include_unverified,
        answerable_only=True,
    )
    if not questions:
        raise ValueError(
            f"No answerable questions loaded from {questions_path} "
            f"(split={split}, verified_only={not include_unverified})."
        )

    client = make_qdrant_client(
        qdrant_url=qdrant_url,
        qdrant_path=qdrant_path,
        qdrant_api_key=get_settings().qdrant_api_key,
    )
    try:
        embedder = DenseEmbedder(model_name=DEFAULT_EMBED_MODEL)
        reranker = CrossEncoderReranker(model_name=DEFAULT_RERANK_MODEL)

        # Warm up models once so first-query load time does not distort latency stats
        embedder.encode([questions[0].question])
        reranker.score(questions[0].question, ["warmup passage"])

        setup_results: list[dict[str, Any]] = []
        for setup in ABLATION_SETUPS:
            mode: RetrievalMode = setup["mode"]
            collection: str = setup["collection"]
            use_cite: bool = setup["use_citation_lookup"]

            r5_vals: list[float] = []
            r10_vals: list[float] = []
            mrr_vals: list[float] = []
            ndcg_vals: list[float] = []
            latencies_ms: list[float] = []
            by_cat: dict[str, dict[str, list[float]]] = {}

            for q in questions:
                t0 = time.perf_counter()
                hits = retrieve(
                    client,
                    q.question,
                    mode=mode,
                    collection_name=collection,
                    top_k=top_k,
                    embedder=embedder if mode != "keyword" else None,
                    reranker=reranker if mode == "hybrid_rerank" else None,
                    use_citation_lookup=use_cite,
                    preferred_lang=q.language,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                prov_lists = [h.provision_ids for h in hits]
                r5 = recall_at_k(prov_lists, q.gold_provision_ids, 5)
                r10 = recall_at_k(prov_lists, q.gold_provision_ids, 10)
                mrr = reciprocal_rank(prov_lists, q.gold_provision_ids, 10)
                ndcg = ndcg_at_k(prov_lists, q.gold_provision_ids, 10)

                r5_vals.append(r5)
                r10_vals.append(r10)
                mrr_vals.append(mrr)
                ndcg_vals.append(ndcg)
                latencies_ms.append(elapsed_ms)

                cat_bucket = by_cat.setdefault(
                    q.category, {"recall_5": [], "recall_10": [], "mrr": [], "ndcg_10": []}
                )
                cat_bucket["recall_5"].append(r5)
                cat_bucket["recall_10"].append(r10)
                cat_bucket["mrr"].append(mrr)
                cat_bucket["ndcg_10"].append(ndcg)

            n = len(questions)
            cat_summary = {
                cat: {
                    "count": len(vals["recall_5"]),
                    "recall_5": round(sum(vals["recall_5"]) / len(vals["recall_5"]), 4),
                    "recall_10": round(sum(vals["recall_10"]) / len(vals["recall_10"]), 4),
                    "mrr": round(sum(vals["mrr"]) / len(vals["mrr"]), 4),
                    "ndcg_10": round(sum(vals["ndcg_10"]) / len(vals["ndcg_10"]), 4),
                }
                for cat, vals in sorted(by_cat.items())
            }

            setup_results.append(
                {
                    "name": setup["name"],
                    "chunking": setup["chunking"],
                    "mode": mode,
                    "use_citation_lookup": use_cite,
                    "n_questions": n,
                    "recall_5": round(sum(r5_vals) / n, 4),
                    "recall_10": round(sum(r10_vals) / n, 4),
                    "mrr": round(sum(mrr_vals) / n, 4),
                    "ndcg_10": round(sum(ndcg_vals) / n, 4),
                    "p50_ms": round(percentile(latencies_ms, 50), 2),
                    "p95_ms": round(percentile(latencies_ms, 95), 2),
                    "by_category": cat_summary,
                }
            )
    finally:
        client.close()

    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "config": {
            "questions_path": str(questions_path),
            "split": split,
            "verified_only": not include_unverified,
            "n_questions": len(questions),
            "top_k": top_k,
            "embed_model": DEFAULT_EMBED_MODEL,
            "rerank_model": DEFAULT_RERANK_MODEL,
            "device": embedder.device,
        },
        "results": setup_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    """CLI entry point for retrieval ablations."""
    parser = argparse.ArgumentParser(description="Run retrieval ablations on eval/questions.jsonl")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument(
        "--include-unverified",
        action="store_true",
        help="Include verified_by_human=false draft questions (labeled clearly as preliminary).",
    )
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--qdrant-path", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    tag = "draft_unverified" if args.include_unverified else "verified"
    out_path = args.out or Path(f"eval/runs/retrieval_ablation_{args.split}_{tag}.json")
    payload = run_ablations(
        questions_path=args.questions,
        out_path=out_path,
        qdrant_url=args.qdrant_url,
        qdrant_path=args.qdrant_path,
        split=args.split,
        include_unverified=args.include_unverified,
    )
    print(f"Saved ablation results to {out_path} ({payload['config']['n_questions']} questions)")


if __name__ == "__main__":
    main()
