"""Schema and loader for eval/questions.jsonl."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

EvalSplit = Literal["dev", "test"]
EvalCategory = Literal[
    "direct_lookup",
    "paraphrased",
    "multi_provision",
    "cross_language",
    "amended_2026",
    "unanswerable",
    "prompt_injection",
]


class EvalQuestion(BaseModel):
    """Single evaluation question in eval/questions.jsonl."""

    id: str
    split: EvalSplit
    question: str
    language: Literal["en", "de"]
    category: EvalCategory
    gold_provision_ids: list[str] = Field(default_factory=list)
    key_answer_points: list[str] = Field(default_factory=list)
    answerable: bool
    verified_by_human: bool = False


def load_questions(
    path: Path,
    *,
    split: EvalSplit | None = None,
    verified_only: bool = True,
    answerable_only: bool = False,
) -> list[EvalQuestion]:
    """Load questions from JSONL with explicit filtering for split and human verification."""
    items = [
        EvalQuestion.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if split is not None:
        items = [q for q in items if q.split == split]
    if verified_only:
        items = [q for q in items if q.verified_by_human]
    if answerable_only:
        items = [q for q in items if q.answerable and q.gold_provision_ids]
    return items
