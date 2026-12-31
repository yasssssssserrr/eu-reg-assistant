"""Deterministic EN & DE direct legal reference parser for metadata lookup."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

ActId = Literal["ai_act", "gdpr"]


class LegalReference(BaseModel):
    """Structured legal reference extracted directly from a user query."""

    act: ActId | None = None
    unit_type: Literal["article", "recital", "annex"]
    article: str | None = None
    paragraph: str | None = None
    recital: int | None = None
    annex: str | None = None
    annex_point: str | None = None
    prefer_2026_1744: bool = False


AI_ACT_HINT_RE = re.compile(
    r"\b(?:ai\s*act|artificial\s+intelligence\s+act|ki[-\s]?vo|ki[-\s]?verordnung|"
    r"2024/1689|32024R1689|2026/1744|32026R1744|digital\s+omnibus)\b",
    re.IGNORECASE,
)
GDPR_HINT_RE = re.compile(
    r"\b(?:gdpr|general\s+data\s+protection\s+regulation|dsgvo|"
    r"datenschutz[-\s]?grundverordnung|2016/679|32016R0679)\b",
    re.IGNORECASE,
)
AMENDING_2026_RE = re.compile(r"\b(?:2026/1744|32026R1744|digital\s+omnibus)\b", re.IGNORECASE)

# Articles: "Art. 6(2)", "Article 4a(1)", "Art. 6 Abs. 2", "Artikel 17 Absatz 1", "Art. 113"
ARTICLE_RE = re.compile(
    r"\b(?:Art(?:icle|ikel)?\.?)\s+(\d+[a-z]?)"
    r"(?:"
    r"\s*\(\s*(\d+[a-z]?)\s*\)"
    r"|\s+(?:Abs(?:atz|\.)?|para(?:graph|\.)?|Nr\.?)\s*\(?(\d+[a-z]?)\)?"
    r")?",
    re.IGNORECASE,
)

# Recitals: "Recital 42", "Erwägungsgrund 42", "ErwG 42", "ErwGr. 42"
RECITAL_RE = re.compile(
    r"\b(?:Recital|Erwägungsgrund|ErwG\.?|ErwGr\.?)\s+(\d+)\b",
    re.IGNORECASE,
)

# Annexes: "Annex III", "Annex III, point 5", "Annex XIII, point (a)", "Anhang III Nr. 5"
ANNEX_RE = re.compile(
    r"\b(?:Annex|Anhang)\s+([IVXLC]+)"
    r"(?:\s*,?\s*(?:point|pt\.?|Nr\.?|Nummer|Ziffer)\s*\(?(\d+[a-z]?|[a-z])\)?)?\b",
    re.IGNORECASE,
)


def _detect_act_near(query: str, span_start: int, span_end: int) -> ActId | None:
    """Resolve act preference from text near the match, falling back to whole query."""
    window = query[max(0, span_start - 40) : min(len(query), span_end + 50)]
    w_ai = bool(AI_ACT_HINT_RE.search(window))
    w_gdpr = bool(GDPR_HINT_RE.search(window))
    if w_ai and not w_gdpr:
        return "ai_act"
    if w_gdpr and not w_ai:
        return "gdpr"

    q_ai = bool(AI_ACT_HINT_RE.search(query))
    q_gdpr = bool(GDPR_HINT_RE.search(query))
    if q_ai and not q_gdpr:
        return "ai_act"
    if q_gdpr and not q_ai:
        return "gdpr"
    return None


def extract_references(query: str) -> list[LegalReference]:
    """Extract all direct EN/DE article, recital, and annex references from a query."""
    refs: list[LegalReference] = []
    seen: set[tuple[object, ...]] = set()
    prefer_2026 = bool(AMENDING_2026_RE.search(query))

    for m in ARTICLE_RE.finditer(query):
        art = m.group(1).lower()
        parag = (m.group(2) or m.group(3) or "").lower() or None
        act = _detect_act_near(query, m.start(), m.end())
        # Lettered articles (4a, 60a, 75a-75d) and articles > 99 only exist in AI Act
        if act is None and (not art.isdigit() or int(art) > 99):
            act = "ai_act"
        key = ("article", act, art, parag)
        if key not in seen:
            seen.add(key)
            refs.append(
                LegalReference(
                    act=act,
                    unit_type="article",
                    article=art,
                    paragraph=parag,
                    prefer_2026_1744=prefer_2026,
                )
            )

    for m in RECITAL_RE.finditer(query):
        rct_num = int(m.group(1))
        act = _detect_act_near(query, m.start(), m.end())
        if act is None and rct_num > 173:
            act = "ai_act"
        key = ("recital", act, rct_num, prefer_2026)
        if key not in seen:
            seen.add(key)
            refs.append(
                LegalReference(
                    act=act,
                    unit_type="recital",
                    recital=rct_num,
                    prefer_2026_1744=prefer_2026,
                )
            )

    for m in ANNEX_RE.finditer(query):
        anx_roman = m.group(1).upper()
        anx_pt = m.group(2).lower() if m.group(2) else None
        # Only AI Act has annexes in this corpus
        anx_act: ActId = "ai_act"
        key = ("annex", anx_act, anx_roman, anx_pt)
        if key not in seen:
            seen.add(key)
            refs.append(
                LegalReference(
                    act=anx_act,
                    unit_type="annex",
                    annex=anx_roman,
                    annex_point=anx_pt,
                    prefer_2026_1744=prefer_2026,
                )
            )

    return refs
