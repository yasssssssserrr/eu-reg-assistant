"""Pydantic schemas for parsed legal chunks, baseline chunks, and completeness reports."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ActId = Literal["ai_act", "gdpr"]
LangCode = Literal["en", "de"]
UnitType = Literal["article", "paragraph", "recital", "annex"]


class LegalChunk(BaseModel):
    """A single legal-structure chunk (article, paragraph/point, recital, or annex point)."""

    chunk_id: str  # e.g. "en:ai_act:art_6:2"
    provision_id: str  # language-independent, e.g. "ai_act:art_6:2"
    act: ActId
    unit_type: UnitType
    language: LangCode
    celex: str
    source_act: str  # e.g. "02024R1689-20260727", "32024R1689", "32026R1744", "32016R0679"
    version_date: str
    chapter: str | None = None
    section: str | None = None
    article: str | None = None  # e.g. "6", "4a", "75d"
    article_title: str | None = None
    paragraph: str | None = None  # e.g. "1", "1a", "2", or definition point "1"
    recital: int | None = None
    annex: str | None = None  # Roman numeral e.g. "III", "XIV"
    annex_title: str | None = None
    annex_section: str | None = None
    annex_point: str | None = None
    amended_by_2026_1744: bool = False
    eurlex_url: str
    citation_label: str  # human-readable citation in chunk language
    text: str


class BaselineChunk(BaseModel):
    """Fixed-size overlapping text chunk used as an ablation baseline."""

    chunk_id: str  # e.g. "fixed:en:ai_act:0042"
    act: ActId
    language: LangCode
    celex: str
    version_date: str
    chunk_index: int
    char_start: int
    char_end: int
    covered_provision_ids: list[str] = Field(default_factory=list)
    eurlex_url: str
    text: str


class ActLanguageReport(BaseModel):
    """Completeness verification summary for one act in one language."""

    act: ActId
    language: LangCode
    expected_articles: list[str]
    parsed_articles: list[str]
    missing_articles: list[str]
    expected_annexes: list[str]
    parsed_annexes: list[str]
    missing_annexes: list[str]
    recitals_by_source: dict[str, int]
    total_structural_chunks: int
    total_baseline_chunks: int
    empty_text_chunks: int
    modref_leak_chunks: int


class StructureReport(BaseModel):
    """Corpus-wide structural completeness and EN/DE parity report."""

    generated_at: str
    passed: bool
    errors: list[str] = Field(default_factory=list)
    acts: dict[str, ActLanguageReport] = Field(default_factory=dict)
