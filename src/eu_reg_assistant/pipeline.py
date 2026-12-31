"""End-to-end grounded RAG pipeline tying retrieval, LLM generation, and citation verification."""

from __future__ import annotations

import contextlib
import json
import threading
import time
from pathlib import Path

from qdrant_client import QdrantClient

from eu_reg_assistant.ai_guardrails import inspect_input
from eu_reg_assistant.config import Settings, get_settings
from eu_reg_assistant.generation.grounding import (
    build_blocked_answer,
    detect_language,
    generate_verified_answer,
)
from eu_reg_assistant.generation.providers import LLMProvider, build_provider
from eu_reg_assistant.generation.schemas import AnswerLanguage, VerifiedAnswer
from eu_reg_assistant.nemo_guardrails import InputGuardFn, build_input_guard
from eu_reg_assistant.observability import log_answer_metrics
from eu_reg_assistant.retrieval.embedder import (
    CrossEncoderReranker,
    EmbedderProtocol,
    build_embedder,
)
from eu_reg_assistant.retrieval.qdrant_store import (
    STRUCTURAL_COLLECTION,
    RetrievalMode,
    RetrievedChunk,
    make_qdrant_client,
    retrieve,
)


class RAGPipeline:
    """Explicit, inspectable RAG pipeline with strict post-generation citation validation."""

    def __init__(
        self,
        *,
        qdrant_client: QdrantClient,
        provider: LLMProvider,
        embedder: EmbedderProtocol | None = None,
        reranker: CrossEncoderReranker | None = None,
        retrieval_mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 8,
        collection_name: str = STRUCTURAL_COLLECTION,
        max_query_chars: int = 1000,
        input_guard: InputGuardFn | None = None,
        qdrant_lock: threading.Lock | None = None,
    ) -> None:
        self.qdrant_client = qdrant_client
        self.provider = provider
        self.embedder = embedder
        self.reranker = reranker
        self.retrieval_mode = retrieval_mode
        self.top_k = top_k
        self.collection_name = collection_name
        self.max_query_chars = max_query_chars
        self.input_guard: InputGuardFn = input_guard or (
            lambda q, limit: inspect_input(q, max_chars=limit)
        )
        self._qdrant_lock = qdrant_lock

    def close(self) -> None:
        """Release Qdrant file locks and provider/embedder HTTP connections."""
        if self.embedder is not None:
            close_fn = getattr(self.embedder, "close", None)
            if callable(close_fn):
                close_fn()
        self.provider.close()
        self.qdrant_client.close()

    def __enter__(self) -> RAGPipeline:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def answer(
        self,
        query: str,
        *,
        language: AnswerLanguage | None = None,
        request_id: str | None = None,
    ) -> tuple[VerifiedAnswer, list[RetrievedChunk]]:
        """Answer a user query with input/context/output guardrails and verified citations."""
        t_guard = time.perf_counter()
        guard = self.input_guard(query, self.max_query_chars)
        lang = language or detect_language(guard.sanitized_query)

        if guard.action == "block":
            blocked = build_blocked_answer(
                input_guard=guard,
                language=lang,
                provider=self.provider,
                total_ms=(time.perf_counter() - t_guard) * 1000.0,
                request_id=request_id,
            )
            log_answer_metrics(blocked, retrieved_count=0, query_char_len=len(query))
            return blocked, []

        t_ret = time.perf_counter()
        with self._qdrant_lock or contextlib.nullcontext():
            retrieved = retrieve(
                self.qdrant_client,
                guard.sanitized_query,
                mode=self.retrieval_mode,
                collection_name=self.collection_name,
                top_k=self.top_k,
                embedder=self.embedder,
                reranker=self.reranker,
                use_citation_lookup=True,
                preferred_lang=lang,
            )
        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

        verified = generate_verified_answer(
            query=guard.sanitized_query,
            retrieved_chunks=retrieved,
            language=lang,
            provider=self.provider,
            retrieval_ms=retrieval_ms,
            request_id=request_id,
            input_guard=guard,
        )
        log_answer_metrics(
            verified,
            retrieved_count=len(retrieved),
            query_char_len=len(query),
        )
        return verified, retrieved


def build_default_pipeline(
    settings: Settings | None = None,
    *,
    qdrant_path: Path | None = None,
) -> RAGPipeline:
    """Create the configured RAGPipeline from environment settings."""
    cfg = settings or get_settings()
    resolved_path = qdrant_path or (Path(cfg.qdrant_path) if cfg.qdrant_path else None)
    client = make_qdrant_client(
        qdrant_url=cfg.qdrant_url,
        qdrant_path=resolved_path,
        qdrant_api_key=cfg.qdrant_api_key,
    )
    reranker = CrossEncoderReranker() if cfg.enable_reranker else None
    mode: RetrievalMode = "hybrid_rerank" if cfg.enable_reranker else "hybrid"
    return RAGPipeline(
        qdrant_client=client,
        provider=build_provider(cfg),
        embedder=build_embedder(cfg),
        reranker=reranker,
        retrieval_mode=mode,
        top_k=8,
        max_query_chars=cfg.max_query_chars,
        input_guard=build_input_guard(cfg),
        qdrant_lock=threading.Lock() if resolved_path is not None else None,
    )


def main() -> None:
    """CLI smoke entry point to ask one question end-to-end."""
    import argparse

    parser = argparse.ArgumentParser(description="Ask a grounded question about EU AI Act / GDPR.")
    parser.add_argument("question", type=str)
    parser.add_argument("--qdrant-path", type=Path, default=Path("data/qdrant_local"))
    args = parser.parse_args()

    with build_default_pipeline(qdrant_path=args.qdrant_path) as pipeline:
        answer, _ = pipeline.answer(args.question)
    print(json.dumps(answer.model_dump(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
