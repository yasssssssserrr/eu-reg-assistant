"""Pydantic schemas for structured LLM outputs and verified citation responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

AnswerLanguage = Literal["en", "de"]


class RawClaim(BaseModel):
    """Single factual claim emitted by the LLM before citation verification."""

    statement: str = Field(
        description="One concise factual statement directly supported by the cited chunks."
    )
    chunk_ids: list[str] = Field(
        description="Exact chunk_id values from <retrieved_sources> supporting this statement."
    )


class RawGeneratedAnswer(BaseModel):
    """Strict JSON schema enforced on the LLM response."""

    answer_language: AnswerLanguage = Field(
        description="Must match the requested language ('en' or 'de')."
    )
    refused: bool = Field(
        description="True if the retrieved sources do not support answering the question."
    )
    refusal_reason: str | None = Field(
        default=None,
        description="Short explanation in answer_language when refused is True; null otherwise.",
    )
    missing_information: str | None = Field(
        default=None,
        description="What legal source or information is missing when refused is True.",
    )
    claims: list[RawClaim] = Field(
        default_factory=list,
        description="Grounded claims with exact retrieved chunk_ids. Must be empty when refused.",
    )


class CitationSource(BaseModel):
    """Resolved source metadata and visible passage for a verified citation."""

    chunk_id: str
    provision_id: str
    citation_label: str
    eurlex_url: str
    source_act: str
    version_date: str
    language: str
    excerpt: str


class VerifiedClaim(BaseModel):
    """A claim whose every cited chunk_id has been verified against retrieved chunks."""

    statement: str
    chunk_ids: list[str]
    citation_labels: list[str]


class StageTimings(BaseModel):
    """Per-stage latency measurements in milliseconds."""

    retrieval_ms: float
    generation_ms: float
    validation_ms: float
    total_ms: float


class GuardrailReport(BaseModel):
    """Non-PII audit summary of input, context, and output safety guardrails."""

    input_action: Literal["allow", "sanitize", "block"] = "allow"
    pii_redacted: list[str] = Field(default_factory=list)
    injection_detected: bool = False
    output_checks_passed: bool = True
    flags: list[str] = Field(default_factory=list)


class VerifiedAnswer(BaseModel):
    """Final verified response guaranteed to cite only genuinely retrieved chunks."""

    request_id: str
    language: AnswerLanguage
    refused: bool
    refusal_reason: str | None = None
    missing_information: str | None = None
    claims: list[VerifiedClaim] = Field(default_factory=list)
    sources: list[CitationSource] = Field(default_factory=list)
    dropped_claims_count: int = 0
    dropped_citation_ids: list[str] = Field(default_factory=list)
    guardrails: GuardrailReport = Field(default_factory=GuardrailReport)
    disclaimer: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    timings: StageTimings
