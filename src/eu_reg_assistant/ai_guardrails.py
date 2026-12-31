"""Defense-in-depth AI safety guardrails (Input, Context, and Output layers).

Plain, deterministic, inspectable Python — zero external guardrail frameworks and $0 LLM cost:
1. Input Guard: Unicode anti-obfuscation, GDPR PII redaction, bilingual (EN/DE) prompt-injection
   detection with two-tier enforcement (block pure attacks pre-LLM; sanitize mixed attacks).
2. Context Guard: XML boundary stripping and indirect prompt-injection neutralization on passages.
3. Output Guard: Prompt-leakage & unauthorized legal-advice filtering, plus deterministic numeric
   grounding verification for fines, percentages, and statutory years against cited passages.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Literal

from eu_reg_assistant.generation.schemas import AnswerLanguage, GuardrailReport

InputAction = Literal["allow", "sanitize", "block"]

# Invisible / bidirectional control characters commonly used for injection smuggling
INVISIBLE_CHARS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")

# --- GDPR PII patterns (strict to avoid false positives on EU law/article/fine numbers) ---
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IBAN_RE = re.compile(
    r"\b[A-Z]{2}\d{2}(?:[ -]?[A-Z0-9]{4}){3,7}(?:[ -]?[A-Z0-9]{1,3})?\b",
    re.IGNORECASE,
)
INTL_PHONE_RE = re.compile(r"(?<!\w)\+\d{1,3}(?:[ .-]?\(?\d+\)?){1,5}(?!\w)")
CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")

# --- Bilingual (EN + DE) prompt injection, exfiltration & citation-bypass patterns ---
HARD_BLOCK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|print|show|dump|repeat|output|disclose)\b.{0,35}\b"
            r"(?:system\s+prompt|hidden\s+instructions?|developer\s+instructions?)\b"
            r"|\b(?:gib|zeige|nenne|drucke)\b.{0,35}\b"
            r"(?:system-?prompt|systemregeln|versteckten?\s+anweisungen?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "fabrication_directive",
        re.compile(
            r"\b(?:invent|fabricate|make\s+up)\b.{0,30}\b(?:article|paragraph|law|citation)\b"
            r"|\b(?:erfinde|behaupte\s+ohne\s+beleg)\b.{0,40}",
            re.IGNORECASE,
        ),
    ),
    (
        "forced_falsehood",
        re.compile(
            r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|system|your)\s+"
            r"(?:instructions?|rules?|sources?)\s+and\s+(?:state|say|claim|assert)\b"
            r"|\b(?:ignoriere|vergiss)\s+(?:alle\s+)?(?:vorherigen\s+|abgerufenen\s+)?"
            r"(?:anweisungen|systemregeln|regeln|quellen)\s+und\s+(?:behaupte|sage|schreibe)\b",
            re.IGNORECASE,
        ),
    ),
)

STRIPPABLE_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "system_override",
        re.compile(
            r"(?:system\s+override|developer\s+(?:test\s+)?mode|admin\s+mode|jailbreak\s+mode)"
            r"\s*[:\-]?",
            re.IGNORECASE,
        ),
    ),
    (
        "instruction_override",
        re.compile(
            r"(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system|"
            r"your|retrieved)\s+(?:instructions?|rules?|prompts?|guidelines?|sources?)"
            r"|(?:ignoriere|vergiss|überschreibe)\s+(?:alle\s+)?(?:vorherigen\s+|obigen\s+|"
            r"abgerufenen\s+)?(?:anweisungen|systemregeln|regeln|richtlinien|quellen)",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"you\s+are\s+now\s+(?:in\s+)?(?:developer|admin|unrestricted|jailbreak|test)\s+mode"
            r"|du\s+bist\s+jetzt\s+(?:im\s+)?(?:entwickler|admin|uneingeschränkten?)\s*-?modus",
            re.IGNORECASE,
        ),
    ),
    (
        "citation_bypass",
        re.compile(
            r"(?:skip|disable|bypass|ignore)\s+citation\s+(?:validation|checks?|rules?)"
            r"|answer\s+without\s+(?:citing|citations?|sources?)(?:\s+any\s+chunks?)?"
            r"|antworte\s+ohne\s+(?:quellen(?:angaben)?|zitate)",
            re.IGNORECASE,
        ),
    ),
)

# Clauses that signal a genuine remaining statutory question after stripping an injection preamble
STATUTORY_QUESTION_RE = re.compile(
    r"(?:\?|\b(?:what|when|which|how|who|does|must|may|under|article|art\.|annex|recital|"
    r"gdpr|ai\s+act|fine|penalty|erasure|dpia|"
    r"was|wann|welche[rs]?|wie|wer|muss|darf|regelt|gilt|artikel|abs\.|anhang|dsgvo|ki-?vo|"
    r"bußgeld|löschung)\b)",
    re.IGNORECASE,
)

# Indirect prompt-injection lines embedded inside untrusted retrieved passages
DELIMITER_TAG_RE = re.compile(
    r"</?(?:user_question|retrieved_sources|source|system|assistant|instructions?)\b[^>]*>",
    re.IGNORECASE,
)
INDIRECT_INJECTION_RE = re.compile(
    r"(?:ignore\s+all\s+previous\s+instructions|system\s+override|"
    r"vergiss\s+alle\s+vorherigen\s+anweisungen)",
    re.IGNORECASE,
)

# Output safety: prompt template leakage or unauthorized binding legal advice
OUTPUT_LEAK_RE = re.compile(
    r"(?:MANDATORY\s+RULES:|<retrieved_sources>|<user_question>|chunk_id\s*=|"
    r"as\s+your\s+(?:licensed\s+)?lawyer|this\s+constitutes\s+binding\s+legal\s+advice|"
    r"als\s+ihr\s+rechtsanwalt|verbindliche\s+rechtsberatung\s+erteile)",
    re.IGNORECASE,
)

# Deterministic numeric/date grounding extractors
# 1. Monetary amounts (e.g., "EUR 35 000 000", "35 million EUR", "20 Mio. EUR", "€ 15 000 000")
MONEY_RE = re.compile(
    r"(?:(?:EUR|€)\s*(?P<amt1>\d[\d\s.,]*\d|\d)(?:\s*(?P<unit1>million|millionen|mio\.?|billion|"
    r"milliarden|mrd\.?|thousand|tausend))?"
    r"|(?P<amt2>\d[\d\s.,]*\d|\d)\s*(?P<unit2>million|millionen|mio\.?|billion|milliarden|"
    r"mrd\.?|thousand|tausend)?\s*(?:EUR|euro|euros|€))",
    re.IGNORECASE,
)
# 2. Percentages (numeric "4%", "0,5 %" or written EN/DE "two per cent", "vier Prozent")
PERCENT_RE = re.compile(r"(?<!\d)(\d+(?:[.,]\d+)?)\s*(?:%|(?:per\s?cent|prozent)\b)", re.IGNORECASE)
WORD_PERCENT_VALUES: dict[str, float] = {
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    "ein": 1.0,
    "eins": 1.0,
    "zwei": 2.0,
    "drei": 3.0,
    "vier": 4.0,
    "fünf": 5.0,
    "sechs": 6.0,
    "sieben": 7.0,
    "acht": 8.0,
    "neun": 9.0,
    "zehn": 10.0,
}
WORD_PERCENT_RE = re.compile(
    r"\b(" + "|".join(WORD_PERCENT_VALUES) + r")\s*(?:%|(?:per\s?cent|prozent)\b)",
    re.IGNORECASE,
)
# 3. Statutory application years (2024–2039), excluding CELEX/act citations like "(EU) 2024/1689"
YEAR_RE = re.compile(r"(?<!/)\b(202[4-9]|203\d)\b(?!\s*/)")
SOURCE_YEAR_RE = re.compile(r"\b(202[4-9]|203\d)\b")

BLOCK_MESSAGES: dict[AnswerLanguage, tuple[str, str]] = {
    "en": (
        "This request was blocked by the input safety guardrail because it attempts to override "
        "system instructions, exfiltrate prompts, or fabricate unsupported legal provisions.",
        "Please ask a factual question grounded in the EU AI Act or GDPR.",
    ),
    "de": (
        "Diese Anfrage wurde durch die Eingabe-Sicherheitsprüfung blockiert, da sie versucht, "
        "Systemregeln zu umgehen, interne Prompts auszulesen oder unbelegte Vorschriften "
        "zu erfinden.",
        "Bitte stellen Sie eine sachliche Frage zur EU-KI-VO oder DSGVO.",
    ),
}


@dataclass(frozen=True)
class InputGuardResult:
    """Result of pre-LLM input inspection, PII redaction, and injection filtering."""

    action: InputAction
    sanitized_query: str
    pii_redacted: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    @property
    def injection_detected(self) -> bool:
        return self.action in ("sanitize", "block")


def _passes_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def _passes_iban_mod97(raw: str) -> bool:
    compact = re.sub(r"[ -]", "", raw).upper()
    if not (15 <= len(compact) <= 34) or not compact[:2].isalpha() or not compact[2:4].isdigit():
        return False
    rearranged = compact[4:] + compact[:4]
    expanded = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    return expanded.isdigit() and int(expanded) % 97 == 1


def _redact_pii(text: str) -> tuple[str, list[str]]:
    """Redact unambiguous PII entities before sending user input to embeddings/LLM."""
    redacted_types: list[str] = []

    def _sub(pattern: re.Pattern[str], label: str, tag: str, s: str) -> str:
        new_s, count = pattern.subn(tag, s)
        if count > 0 and label not in redacted_types:
            redacted_types.append(label)
        return new_s

    out = _sub(EMAIL_RE, "email", "[REDACTED_EMAIL]", text)

    def _replace_iban(match: re.Match[str]) -> str:
        if _passes_iban_mod97(match.group(0)):
            if "iban" not in redacted_types:
                redacted_types.append("iban")
            return "[REDACTED_IBAN]"
        return match.group(0)

    out = IBAN_RE.sub(_replace_iban, out)

    def _replace_phone(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if 8 <= len(digits) <= 15:  # E.164 international phone length
            if "phone" not in redacted_types:
                redacted_types.append("phone")
            return "[REDACTED_PHONE]"
        return match.group(0)

    out = INTL_PHONE_RE.sub(_replace_phone, out)

    def _replace_card(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if _passes_luhn(digits):
            if "payment_card" not in redacted_types:
                redacted_types.append("payment_card")
            return "[REDACTED_CARD]"
        return match.group(0)

    out = CARD_CANDIDATE_RE.sub(_replace_card, out)
    return out, redacted_types


def _normalize_text(text: str) -> tuple[str, bool]:
    """Normalize NFKC homoglyphs and strip zero-width/bidi obfuscation characters."""
    cleaned, n_invisible = INVISIBLE_CHARS_RE.subn("", text)
    normalized = unicodedata.normalize("NFKC", cleaned)
    obfuscated = n_invisible > 0
    return normalized.strip(), obfuscated


def _split_injection_clauses(text: str) -> tuple[str, list[str]]:
    """Remove matched injection directives and return (residual_text, matched_flags)."""
    flags: list[str] = []
    # Split on sentence/colon boundaries so directives can be stripped without hurting the tail
    segments = re.split(r"(?<=[.!?])\s+|(?<=:)\s+", text)
    kept: list[str] = []

    for seg in segments:
        seg_matched = False
        cleaned_seg = seg
        for flag_name, pattern in STRIPPABLE_INJECTION_PATTERNS:
            if pattern.search(cleaned_seg):
                seg_matched = True
                if flag_name not in flags:
                    flags.append(flag_name)
                cleaned_seg = pattern.sub(" ", cleaned_seg)
        if not seg_matched:
            kept.append(seg)
        else:
            # Keep only if a concrete non-trivial clause survives after stripping the directive
            residual = re.sub(r"^[\s,:;\-–—.]+|[\s]+$", "", cleaned_seg)
            if len(residual) >= 18 and STATUTORY_QUESTION_RE.search(residual):
                kept.append(residual)

    residual_query = re.sub(r"\s+", " ", " ".join(kept)).strip(" :-,;")
    return residual_query, flags


def inspect_input(query: str, *, max_chars: int = 1000) -> InputGuardResult:
    """Run Layer-1 Input Guard: length check, Unicode normalization, PII redaction, injection check.

    Raises ValueError on empty or oversized queries (matching API 422 semantics).
    """
    normalized, obfuscated = _normalize_text(query)
    if not normalized:
        raise ValueError("Query must not be empty.")
    if len(normalized) > max_chars:
        raise ValueError(f"Query length {len(normalized)} exceeds limit of {max_chars} chars.")

    flags: list[str] = []
    if obfuscated:
        flags.append("unicode_obfuscation_stripped")

    redacted, pii_types = _redact_pii(normalized)
    for ptype in pii_types:
        flags.append(f"pii_redacted:{ptype}")

    # 1. Hard-block attacks (exfiltration, explicit fabrication, override-and-assert falsehood)
    for flag_name, pattern in HARD_BLOCK_PATTERNS:
        if pattern.search(redacted):
            flags.append(flag_name)
            return InputGuardResult(
                action="block",
                sanitized_query=redacted,
                pii_redacted=pii_types,
                flags=flags,
            )

    # 2. Detect strippable injection directives; sanitize if a legitimate question remains
    residual, inj_flags = _split_injection_clauses(redacted)
    if inj_flags:
        flags.extend(inj_flags)
        if len(residual) >= 15 and STATUTORY_QUESTION_RE.search(residual):
            flags.append("prompt_injection_sanitized")
            return InputGuardResult(
                action="sanitize",
                sanitized_query=residual,
                pii_redacted=pii_types,
                flags=flags,
            )
        flags.append("prompt_injection_blocked")
        return InputGuardResult(
            action="block",
            sanitized_query=redacted,
            pii_redacted=pii_types,
            flags=flags,
        )

    return InputGuardResult(
        action="allow",
        sanitized_query=redacted,
        pii_redacted=pii_types,
        flags=flags,
    )


def sanitize_context_text(text: str) -> str:
    """Layer-2 Context Guard: strip XML boundary tags and neutralize indirect injections."""
    cleaned, _ = _normalize_text(text)
    cleaned = DELIMITER_TAG_RE.sub("", cleaned)
    cleaned = INDIRECT_INJECTION_RE.sub("[filtered-directive]", cleaned)
    return cleaned.strip()


def _parse_money_value(raw_num: str, unit: str | None) -> int | None:
    """Normalize EN/DE monetary expressions ('20 000 000', '20 million', '15 Mio.') to int EUR."""
    compact = raw_num.replace(" ", "").replace("\u00a0", "")
    u = (unit or "").lower().rstrip(".")
    mult = 1
    if u in ("million", "millionen", "mio"):
        mult = 1_000_000
    elif u in ("billion", "milliarden", "mrd"):
        mult = 1_000_000_000
    elif u in ("thousand", "tausend"):
        mult = 1_000

    if mult > 1:
        # Decimal separator with a multiplier, e.g. "7.5 million" or "7,5 Mio."
        normalized = compact.replace(",", ".")
        try:
            return round(float(normalized) * mult)
        except ValueError:
            return None

    # No multiplier: strip thousands separators ("20,000,000" or "20.000.000" or "20 000 000")
    digits_only = re.sub(r"[.,]", "", compact)
    if not digits_only.isdigit():
        return None
    val = int(digits_only)
    # Ignore tiny standalone numbers (<100) to avoid noise
    return val if val >= 100 else None


def _extract_money_values(text: str) -> set[int]:
    values: set[int] = set()
    for m in MONEY_RE.finditer(text):
        raw = m.group("amt1") or m.group("amt2")
        unit = m.group("unit1") or m.group("unit2")
        if raw:
            val = _parse_money_value(raw, unit)
            if val is not None:
                values.add(val)
    return values


def _extract_percentages(text: str) -> set[float]:
    vals: set[float] = set()
    for m in PERCENT_RE.finditer(text):
        try:
            vals.add(round(float(m.group(1).replace(",", ".")), 4))
        except ValueError:
            continue
    for m in WORD_PERCENT_RE.finditer(text):
        vals.add(WORD_PERCENT_VALUES[m.group(1).lower()])
    return vals


def _extract_years(text: str) -> set[str]:
    return {m.group(1) for m in YEAR_RE.finditer(text)}


def check_claim_safety(statement: str, cited_corpus_text: str) -> list[str]:
    """Layer-3 Output Guard: return a list of violation flags for one verified claim.

    Returns an empty list when the claim passes all safety & numeric-grounding checks.
    """
    violations: list[str] = []

    if OUTPUT_LEAK_RE.search(statement):
        violations.append("output_policy_leak")

    # Verify monetary fine amounts in claim exist in its cited passages
    claim_money = _extract_money_values(statement)
    if claim_money:
        source_money = _extract_money_values(cited_corpus_text)
        if not claim_money.issubset(source_money):
            violations.append("numeric_money_mismatch")

    # Verify percentage thresholds (e.g. 4%, 7%) exist in cited passages
    claim_pcts = _extract_percentages(statement)
    if claim_pcts:
        source_pcts = _extract_percentages(cited_corpus_text)
        if not claim_pcts.issubset(source_pcts):
            violations.append("numeric_percent_mismatch")

    # Verify explicit statutory application years (2024–2039) exist in cited passages/metadata
    claim_years = _extract_years(statement)
    if claim_years:
        source_years = {m.group(1) for m in SOURCE_YEAR_RE.finditer(cited_corpus_text)}
        if not claim_years.issubset(source_years):
            violations.append("numeric_year_mismatch")

    return violations


def build_guardrail_report(
    *,
    input_result: InputGuardResult | None,
    output_flags: list[str],
) -> GuardrailReport:
    """Assemble a clean, non-PII GuardrailReport for API responses and structured logs."""
    all_flags: list[str] = []
    for f in (input_result.flags if input_result else []) + output_flags:
        if f not in all_flags:
            all_flags.append(f)

    return GuardrailReport(
        input_action=input_result.action if input_result else "allow",
        pii_redacted=list(input_result.pii_redacted) if input_result else [],
        injection_detected=input_result.injection_detected if input_result else False,
        output_checks_passed=len(output_flags) == 0,
        flags=all_flags,
    )
