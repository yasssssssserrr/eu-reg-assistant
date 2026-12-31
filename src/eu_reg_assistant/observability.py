"""Structured JSON operational logging with strict non-PII guarantees."""

from __future__ import annotations

import json
import logging
from typing import Any

from eu_reg_assistant.generation.schemas import VerifiedAnswer

logger = logging.getLogger("eu_reg_assistant.ops")


def log_answer_metrics(
    answer: VerifiedAnswer,
    *,
    retrieved_count: int,
    query_char_len: int,
) -> dict[str, Any]:
    """Emit a structured non-PII JSON log line for one completed RAG request."""
    payload: dict[str, Any] = {
        "event": "rag_answer",
        "request_id": answer.request_id,
        "language": answer.language,
        "query_char_len": query_char_len,
        "retrieved_count": retrieved_count,
        "refused": answer.refused,
        "verified_claims_count": len(answer.claims),
        "verified_sources_count": len(answer.sources),
        "dropped_claims_count": answer.dropped_claims_count,
        "dropped_citations_count": len(answer.dropped_citation_ids),
        "guardrail_input_action": answer.guardrails.input_action,
        "guardrail_pii_redacted": answer.guardrails.pii_redacted,
        "guardrail_flags": answer.guardrails.flags,
        "provider": answer.provider,
        "model": answer.model,
        "prompt_tokens": answer.prompt_tokens,
        "completion_tokens": answer.completion_tokens,
        "estimated_cost_usd": answer.estimated_cost_usd,
        "retrieval_ms": answer.timings.retrieval_ms,
        "generation_ms": answer.timings.generation_ms,
        "validation_ms": answer.timings.validation_ms,
        "total_ms": answer.timings.total_ms,
    }
    logger.info(json.dumps(payload, sort_keys=True))
    return payload
