"""Parse Cellar XHTML texts into legal-structure chunks and a fixed-size baseline."""

from __future__ import annotations

import copy
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from lxml import html
from lxml.html import HtmlElement

from eu_reg_assistant.ingest.cellar import (
    AI_ACT_AMENDING_CELEX,
    AI_ACT_CELEX,
    GDPR_CELEX,
    CorpusManifest,
    ManifestDocument,
)
from eu_reg_assistant.ingest.models import (
    ActId,
    ActLanguageReport,
    BaselineChunk,
    LangCode,
    LegalChunk,
    StructureReport,
)

# Direct paragraph numbers inside consolidated articles: EN "1.", "1a." and DE "(1)", "(1a)"
PARAG_RE = re.compile(r"^\(?(\d+[a-z]?)\)?\.?$")
# Editorial consolidation markers that should never leak into clean legal text
MODREF_MARKER_RE = re.compile(r"[▼▲►◄](?:M\d+|B|C\d+)?")
# Leading numeric / roman / letter list markers in annex or article points
POINT_LABEL_RE = re.compile(r"^\(?([0-9]+[a-z]?|[a-z]|[ivxlcdm]+)\)?\.?$", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")

# Threshold above which unnumbered articles with top-level grid-list items are split by point
LONG_UNNUMBERED_ARTICLE_CHARS = 2500

# Fixed-size baseline parameters (character-based, deterministic, tokenizer-free)
BASELINE_CHUNK_CHARS = 1200
BASELINE_OVERLAP_CHARS = 200

# Known sanity invariants for original acts
EXPECTED_GDPR_ARTICLE_COUNT = 99
EXPECTED_GDPR_RECITAL_COUNT = 173
EXPECTED_AI_ACT_ORIGINAL_RECITAL_COUNT = 180


def parse_xhtml_bytes(data: bytes) -> HtmlElement:
    """Parse UTF-8 XHTML bytes explicitly with UTF-8 encoding (avoiding Latin-1 fallback)."""
    return html.fromstring(data, parser=html.HTMLParser(encoding="utf-8"))


def _clean_text(raw: str) -> str:
    """Normalize non-breaking spaces and collapse excessive whitespace."""
    text = raw.replace("\xa0", " ").replace("\u2009", " ").replace("\u202f", " ")
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def _remove_preserving_tail(node: HtmlElement) -> None:
    """Remove an inline HTML element while keeping its tail text and word spacing intact."""
    parent = node.getparent()
    if parent is None:
        return
    inner = "".join(node.itertext())
    sep = " " if (inner and (inner[0].isspace() or inner[-1].isspace())) else ""
    tail = sep + (node.tail or "")
    prev = node.getprevious()
    if prev is not None:
        prev.tail = (prev.tail or "") + tail
    else:
        parent.text = (parent.text or "") + tail
    parent.remove(node)


def _strip_modrefs_and_footnotes(el: HtmlElement) -> tuple[HtmlElement, bool]:
    """Deep-copy el with consolidation markers stripped; report if 2026/1744 touched it."""
    cloned = copy.deepcopy(el)
    touched_by_2026 = False

    def check_2026(node: HtmlElement) -> None:
        nonlocal touched_by_2026
        for link in [node, *node.xpath(".//a[@href or @title]")]:
            href = link.get("href", "")
            title = link.get("title", "")
            if AI_ACT_AMENDING_CELEX in href or AI_ACT_AMENDING_CELEX in title:
                touched_by_2026 = True

    # 1. Block-level editorial markers (<p class="modref">, <p class="arrow">)
    for mod in cloned.xpath(".//*[contains(@class,'modref') or contains(@class,'arrow')]"):
        check_2026(mod)
        _remove_preserving_tail(mod)

    # 2. Inline corrigendum/amendment markers: <a ...>►C1</a>, <span>►M1</span>, <span> ◄ </span>
    for inline_el in cloned.xpath(".//a | .//span"):
        txt = _clean_text("".join(inline_el.itertext()))
        if txt and MODREF_MARKER_RE.fullmatch(txt):
            check_2026(inline_el)
            _remove_preserving_tail(inline_el)

    # 3. Inline footnote superscripts inside original OJ recitals/text marked as note tags
    for note_link in cloned.xpath(".//a[span[contains(@class,'oj-note-tag')]]"):
        _remove_preserving_tail(note_link)

    return cloned, touched_by_2026


def _extract_clean_element_text(el: HtmlElement) -> str:
    """Extract readable text from an XHTML element, preserving list item separation."""
    parts: list[str] = []

    def walk(node: HtmlElement) -> None:
        tag = node.tag
        cls = node.get("class", "")
        if "grid-list" in cls and "grid-container" in cls:
            col1 = node.xpath("./div[contains(@class,'grid-list-column-1')]")
            col2 = node.xpath("./div[contains(@class,'grid-list-column-2')]")
            if col1 and col2:
                label = _clean_text("".join(col1[0].itertext()))
                body = _extract_clean_element_text(col2[0])
                if label or body:
                    parts.append(f"{label} {body}".strip())
                return
        if tag in ("p", "div", "tr", "li"):
            if len(node) == 0:
                txt = _clean_text("".join(node.itertext()))
                if txt:
                    parts.append(txt)
            else:
                if node.text and node.text.strip():
                    parts.append(_clean_text(node.text))
                for child in node:
                    if isinstance(child.tag, str):
                        walk(child)
                    if child.tail and child.tail.strip():
                        parts.append(_clean_text(child.tail))
        else:
            txt = _clean_text("".join(node.itertext()))
            if txt:
                parts.append(txt)

    walk(el)
    joined = " ".join(p for p in parts if p)
    return _clean_text(joined)


def _act_short_name(act: ActId, lang: LangCode) -> str:
    if act == "ai_act":
        return "AI Act" if lang == "en" else "KI-VO"
    return "GDPR" if lang == "en" else "DSGVO"


def _is_inside_2026_insertion(el: HtmlElement) -> bool:
    """Return True if the nearest preceding sibling modref opens a 32026R1744 block (▼M1)."""
    prev = el.getprevious()
    while prev is not None:
        cls = prev.get("class", "")
        if "modref" in cls:
            links = prev.xpath(".//a[@href or @title]")
            return any(
                AI_ACT_AMENDING_CELEX in (a.get("href", "") + a.get("title", "")) for a in links
            )
        prev = prev.getprevious()
    return False


def _ancestor_chapter_section(article_el: HtmlElement) -> tuple[str | None, str | None]:
    """Extract enclosing chapter and section headings from ancestor div[id^='cpt_'] nodes."""
    chapter: str | None = None
    section: str | None = None
    for anc in article_el.iterancestors("div"):
        anc_id = anc.get("id", "")
        if not anc_id.startswith("cpt_"):
            continue
        t1 = _clean_text(" ".join(anc.xpath("./p[contains(@class,'title-division-1')]//text()")))
        t2 = _clean_text(" ".join(anc.xpath("./p[contains(@class,'title-division-2')]//text()")))
        heading = f"{t1} — {t2}" if t1 and t2 else (t1 or t2 or None)
        if ".sct_" in anc_id:
            section = heading
        else:
            chapter = heading
    return chapter, section


def _derive_expected_articles(doc: HtmlElement) -> list[str]:
    """Derive expected article numbers in document order from top-level art_* subdivisions."""
    articles: list[str] = []
    for art_el in doc.xpath("//div[@class='eli-subdivision' and starts-with(@id,'art_')]"):
        art_id = art_el.get("id", "")
        if "." in art_id:
            continue
        articles.append(art_id.removeprefix("art_"))
    return articles


def _derive_expected_annexes(doc: HtmlElement) -> list[str]:
    """Derive expected annex identifiers (Roman numerals) in document order."""
    annexes: list[str] = []
    for anx_el in doc.xpath("//div[starts-with(@id,'anx_')]"):
        anx_id = anx_el.get("id", "")
        if "." in anx_id:
            continue
        annexes.append(anx_id.removeprefix("anx_"))
    return annexes


def parse_consolidated_articles(
    doc: HtmlElement,
    manifest_doc: ManifestDocument,
) -> list[LegalChunk]:
    """Parse all articles and paragraphs from a consolidated Cellar XHTML document."""
    chunks: list[LegalChunk] = []
    act = manifest_doc.act
    lang = manifest_doc.language
    act_name = _act_short_name(act, lang)

    for art_el in doc.xpath("//div[@class='eli-subdivision' and starts-with(@id,'art_')]"):
        art_id = art_el.get("id", "")
        if "." in art_id:
            continue
        art_num = art_id.removeprefix("art_")
        chapter, section = _ancestor_chapter_section(art_el)

        # Check both internal modrefs and any enclosing preceding-sibling ▼M1 insertion marker
        clean_art, inner_amended = _strip_modrefs_and_footnotes(art_el)
        art_amended = inner_amended or _is_inside_2026_insertion(art_el)

        title_nodes = clean_art.xpath("./div[@class='eli-title']//p")
        article_title = (
            _clean_text(" ".join("".join(n.itertext()) for n in title_nodes))
            if title_nodes
            else None
        )
        eurlex_url = f"{manifest_doc.eurlex_url}#{art_id}"

        # Identify direct numbered paragraphs (<div class="norm"><span class="no-parag">N.</span>)
        direct_parags: list[tuple[str, HtmlElement]] = []
        for child in clean_art.xpath("./div[@class='norm']"):
            no_parag_nodes = child.xpath("./span[@class='no-parag']")
            if not no_parag_nodes:
                continue
            raw_num = _clean_text("".join(no_parag_nodes[0].itertext()))
            m = PARAG_RE.match(raw_num)
            if m:
                direct_parags.append((m.group(1), child))

        if direct_parags:
            # Check for any lead-in text before the first numbered paragraph (rare)
            seen_parags: set[str] = set()
            for parag_num, parag_el in direct_parags:
                # Re-check amendment flag specifically on the original paragraph node
                raw_text = _extract_clean_element_text(parag_el)
                # Skip purely deleted placeholders like "_____"
                if not raw_text or re.fullmatch(r"[—_\-\s.]+", raw_text):
                    continue
                # Ensure unique provision ID if any malformed duplicate ever occurs
                p_key = parag_num
                suffix = 2
                while p_key in seen_parags:
                    p_key = f"{parag_num}_{suffix}"
                    suffix += 1
                seen_parags.add(p_key)

                prov_id = f"{act}:art_{art_num}:{p_key}"
                citation = (
                    f"Art. {art_num}({p_key}) {act_name}"
                    if lang == "en"
                    else f"Art. {art_num} Abs. {p_key} {act_name}"
                )
                chunks.append(
                    LegalChunk(
                        chunk_id=f"{lang}:{prov_id}",
                        provision_id=prov_id,
                        act=act,
                        unit_type="paragraph",
                        language=lang,
                        celex=manifest_doc.celex,
                        source_act=manifest_doc.celex,
                        version_date=manifest_doc.version_date,
                        chapter=chapter,
                        section=section,
                        article=art_num,
                        article_title=article_title,
                        paragraph=p_key,
                        amended_by_2026_1744=art_amended,
                        eurlex_url=eurlex_url,
                        citation_label=citation,
                        text=raw_text,
                    )
                )
            continue

        # No direct numbered paragraphs: inspect body without the article heading/title
        body_children = [
            ch
            for ch in clean_art
            if isinstance(ch.tag, str)
            and ch.get("class", "") not in ("title-article-norm", "eli-title")
        ]
        full_body_text = _clean_text(
            " ".join(_extract_clean_element_text(ch) for ch in body_children)
        )
        top_grid_lists = [
            ch
            for ch in body_children
            if ch.tag == "div"
            and "grid-container" in ch.get("class", "")
            and "grid-list" in ch.get("class", "")
        ]

        # Split long unnumbered list articles (e.g., AI Act Art. 3 Definitions, GDPR Art. 4)
        if len(full_body_text) > LONG_UNNUMBERED_ARTICLE_CHARS and len(top_grid_lists) >= 3:
            lead_in_parts: list[str] = []
            for ch in body_children:
                if ch in top_grid_lists:
                    break
                t = _extract_clean_element_text(ch)
                if t:
                    lead_in_parts.append(t)
            lead_in = _clean_text(" ".join(lead_in_parts))

            seen_pts: set[str] = set()
            for idx, item in enumerate(top_grid_lists, start=1):
                col1 = item.xpath("./div[contains(@class,'grid-list-column-1')]")
                raw_label = _clean_text("".join(col1[0].itertext())) if col1 else str(idx)
                m = POINT_LABEL_RE.match(raw_label)
                pt_key = m.group(1) if m else str(idx)
                base_key = pt_key
                dup = 2
                while pt_key in seen_pts:
                    pt_key = f"{base_key}_{dup}"
                    dup += 1
                seen_pts.add(pt_key)

                item_text = _extract_clean_element_text(item)
                if not item_text or re.fullmatch(r"[—_\-\s.]+", item_text):
                    continue
                combined = f"{lead_in} {item_text}".strip() if lead_in else item_text
                prov_id = f"{act}:art_{art_num}:{pt_key}"
                citation = (
                    f"Art. {art_num}({pt_key}) {act_name}"
                    if lang == "en"
                    else f"Art. {art_num} Nr. {pt_key} {act_name}"
                )
                chunks.append(
                    LegalChunk(
                        chunk_id=f"{lang}:{prov_id}",
                        provision_id=prov_id,
                        act=act,
                        unit_type="paragraph",
                        language=lang,
                        celex=manifest_doc.celex,
                        source_act=manifest_doc.celex,
                        version_date=manifest_doc.version_date,
                        chapter=chapter,
                        section=section,
                        article=art_num,
                        article_title=article_title,
                        paragraph=pt_key,
                        amended_by_2026_1744=art_amended,
                        eurlex_url=eurlex_url,
                        citation_label=citation,
                        text=combined,
                    )
                )
            continue

        # Compact single-block article: keep intact as one article chunk
        if not full_body_text:
            continue
        prov_id = f"{act}:art_{art_num}"
        citation = f"Art. {art_num} {act_name}"
        chunks.append(
            LegalChunk(
                chunk_id=f"{lang}:{prov_id}",
                provision_id=prov_id,
                act=act,
                unit_type="article",
                language=lang,
                celex=manifest_doc.celex,
                source_act=manifest_doc.celex,
                version_date=manifest_doc.version_date,
                chapter=chapter,
                section=section,
                article=art_num,
                article_title=article_title,
                paragraph=None,
                amended_by_2026_1744=art_amended,
                eurlex_url=eurlex_url,
                citation_label=citation,
                text=full_body_text,
            )
        )

    return chunks


def parse_consolidated_annexes(
    doc: HtmlElement,
    manifest_doc: ManifestDocument,
) -> list[LegalChunk]:
    """Parse consolidated annexes into annex-section/point chunks with deterministic EN/DE IDs."""
    chunks: list[LegalChunk] = []
    act = manifest_doc.act
    lang = manifest_doc.language
    act_name = _act_short_name(act, lang)

    for anx_el in doc.xpath("//div[starts-with(@id,'anx_')]"):
        anx_id = anx_el.get("id", "")
        if "." in anx_id:
            continue
        anx_roman = anx_id.removeprefix("anx_")
        clean_anx, inner_anx_amended = _strip_modrefs_and_footnotes(anx_el)
        anx_amended = inner_anx_amended or _is_inside_2026_insertion(anx_el)
        eurlex_url = f"{manifest_doc.eurlex_url}#{anx_id}"

        # Annex title: collect title-annex-1 / title-annex-2 (skip bare ANNEX/ANHANG heading)
        title_parts: list[str] = []
        body_nodes: list[HtmlElement] = []
        for ch in clean_anx:
            if not isinstance(ch.tag, str):
                continue
            cls = ch.get("class", "")
            if ch.tag == "hr":
                continue
            if "title-annex-" in cls:
                t = _clean_text("".join(ch.itertext()))
                if t and not re.fullmatch(r"(?:ANNEX|ANHANG)\s+[IVXLC]+", t, re.IGNORECASE):
                    title_parts.append(t)
                continue
            txt = _clean_text("".join(ch.itertext()))
            if not txt:
                continue
            body_nodes.append(ch)

        annex_title = " — ".join(title_parts) if title_parts else None

        # Group body nodes into logical sections / points
        current_section: str | None = None
        section_idx = 0
        # Collect (section_idx, section_title, point_key, text)
        units: list[tuple[int, str | None, str | None, str]] = []
        pending_prose: list[str] = []

        def flush_prose(
            sec_i: int,
            sec_name: str | None,
            buf: list[str] = pending_prose,
            out: list[tuple[int, str | None, str | None, str]] = units,
        ) -> None:
            if buf:
                merged = _clean_text(" ".join(buf))
                buf.clear()
                if merged and not re.fullmatch(r"[—_\-\s.]+", merged):
                    out.append((sec_i, sec_name, None, merged))

        for node in body_nodes:
            cls = node.get("class", "")
            if "title-gr-seq-level-1" in cls:
                flush_prose(section_idx, current_section)
                heading = _clean_text("".join(node.itertext()))
                # Consecutive level-1 titles (e.g. Annex XI "Section 1" + subtitle) merge cleanly
                if (
                    current_section is not None
                    and not units
                    and section_idx > 0
                    and re.fullmatch(r"(?:Section|Abschnitt)\s+[A-Z0-9]+", current_section, re.I)
                ):
                    current_section = f"{current_section} — {heading}"
                else:
                    section_idx += 1
                    current_section = heading
                continue

            if "title-gr-seq-level-2" in cls:
                flush_prose(section_idx, current_section)
                sub = _clean_text("".join(node.itertext()))
                pending_prose.append(sub)
                continue

            is_grid_list = node.tag == "div" and "grid-list" in cls
            is_numbered_div = (
                node.tag == "div"
                and not is_grid_list
                and bool(
                    re.match(
                        r"^\s*\d+[a-z]?\.\s+",
                        _clean_text("".join(node.itertext())),
                    )
                )
            )

            if is_grid_list:
                col1 = node.xpath("./div[contains(@class,'grid-list-column-1')]")
                raw_label = _clean_text("".join(col1[0].itertext())) if col1 else ""
                m = POINT_LABEL_RE.match(raw_label)
                if m:
                    # Flush any lead-in prose only if it wasn't just a short intro line;
                    # better: attach short intro to first item or emit as section intro.
                    flush_prose(section_idx, current_section)
                    pt_text = _extract_clean_element_text(node)
                    if pt_text and not re.fullmatch(r"[—_\-\s.]+", pt_text):
                        units.append((section_idx, current_section, m.group(1), pt_text))
                else:
                    # Dash bullets (e.g. Annex II criminal offences): keep grouped together
                    pt_text = _extract_clean_element_text(node)
                    if pt_text:
                        pending_prose.append(pt_text)
                continue

            if is_numbered_div:
                flush_prose(section_idx, current_section)
                pt_text = _extract_clean_element_text(node)
                m = re.match(r"^(\d+[a-z]?)\.\s+", pt_text)
                pt_key = m.group(1) if m else None
                if pt_text and not re.fullmatch(r"[—_\-\s.]+", pt_text):
                    units.append((section_idx, current_section, pt_key, pt_text))
                continue

            # Regular paragraph / table inside annex
            txt = _extract_clean_element_text(node)
            if txt and not re.fullmatch(r"[—_\-\s.]+", txt):
                pending_prose.append(txt)

        flush_prose(section_idx, current_section)

        # Fallback: if an annex yielded no sub-units, emit whole annex text
        if not units:
            whole = _extract_clean_element_text(clean_anx)
            if whole:
                units.append((0, None, None, whole))

        seen_ids: set[str] = set()
        prose_counter = 0
        for sec_i, sec_name, pt_key, text in units:
            if pt_key is not None:
                suffix = f"s{sec_i}_p{pt_key}" if sec_i > 0 else f"p{pt_key}"
                point_label = pt_key
            else:
                prose_counter += 1
                suffix = f"s{sec_i}_t{prose_counter}" if sec_i > 0 else f"t{prose_counter}"
                point_label = None

            prov_id = f"{act}:anx_{anx_roman}:{suffix}"
            dup = 2
            while prov_id in seen_ids:
                prov_id = f"{act}:anx_{anx_roman}:{suffix}_{dup}"
                dup += 1
            seen_ids.add(prov_id)

            anx_word = "Annex" if lang == "en" else "Anhang"
            if point_label:
                pt_word = "point" if lang == "en" else "Nr."
                citation = f"{anx_word} {anx_roman}, {pt_word} {point_label} {act_name}"
            elif sec_name:
                citation = f"{anx_word} {anx_roman} ({sec_name[:40]}) {act_name}"
            else:
                citation = f"{anx_word} {anx_roman} {act_name}"

            chunks.append(
                LegalChunk(
                    chunk_id=f"{lang}:{prov_id}",
                    provision_id=prov_id,
                    act=act,
                    unit_type="annex",
                    language=lang,
                    celex=manifest_doc.celex,
                    source_act=manifest_doc.celex,
                    version_date=manifest_doc.version_date,
                    annex=anx_roman,
                    annex_title=annex_title,
                    annex_section=sec_name,
                    annex_point=point_label,
                    amended_by_2026_1744=anx_amended,
                    eurlex_url=eurlex_url,
                    citation_label=citation,
                    text=text,
                )
            )

    return chunks


def parse_recitals(
    doc: HtmlElement,
    manifest_doc: ManifestDocument,
) -> list[LegalChunk]:
    """Parse recitals (id='rct_N') from an original or amending EU regulation XHTML."""
    chunks: list[LegalChunk] = []
    act = manifest_doc.act
    lang = manifest_doc.language
    act_name = _act_short_name(act, lang)
    is_amending = manifest_doc.role == "amending_recitals"

    for rct_el in doc.xpath("//div[@class='eli-subdivision' and starts-with(@id,'rct_')]"):
        rct_id = rct_el.get("id", "")
        num_str = rct_id.removeprefix("rct_")
        if not num_str.isdigit():
            continue
        rct_num = int(num_str)

        clean_rct, _ = _strip_modrefs_and_footnotes(rct_el)
        tds = clean_rct.xpath(".//tr/td")
        if len(tds) >= 2:
            text = _extract_clean_element_text(tds[1])
        else:
            text = _extract_clean_element_text(clean_rct)
        if not text:
            continue

        prov_id = f"{act}:rct_{manifest_doc.celex}:{rct_num}"
        eurlex_url = f"{manifest_doc.eurlex_url}#{rct_id}"

        if lang == "en":
            source_tag = (
                "Reg. (EU) 2026/1744 (AI Act amendment)"
                if is_amending
                else f"{act_name} ({manifest_doc.celex})"
            )
            citation = f"Recital {rct_num}, {source_tag}"
        else:
            source_tag = (
                "VO (EU) 2026/1744 (KI-VO-Änderung)"
                if is_amending
                else f"{act_name} ({manifest_doc.celex})"
            )
            citation = f"Erwägungsgrund {rct_num}, {source_tag}"

        chunks.append(
            LegalChunk(
                chunk_id=f"{lang}:{prov_id}",
                provision_id=prov_id,
                act=act,
                unit_type="recital",
                language=lang,
                celex=manifest_doc.celex,
                source_act=manifest_doc.celex,
                version_date=manifest_doc.version_date,
                recital=rct_num,
                amended_by_2026_1744=is_amending,
                eurlex_url=eurlex_url,
                citation_label=citation,
                text=text,
            )
        )

    return chunks


def build_fixed_baseline_chunks(
    structural_chunks: list[LegalChunk],
    *,
    act: ActId,
    lang: LangCode,
    celex: str,
    version_date: str,
    eurlex_url: str,
    chunk_chars: int = BASELINE_CHUNK_CHARS,
    overlap_chars: int = BASELINE_OVERLAP_CHARS,
) -> list[BaselineChunk]:
    """Build fixed-size overlapping chunks from ordered legal text, tracking spanned provisions."""
    act_chunks = [c for c in structural_chunks if c.act == act and c.language == lang]
    if not act_chunks:
        return []

    # Concatenate texts with span tracking so every fixed window maps back to gold provision IDs
    spans: list[tuple[int, int, str]] = []
    parts: list[str] = []
    cursor = 0
    for ch in act_chunks:
        segment = f"[{ch.citation_label}] {ch.text}"
        start = cursor
        end = start + len(segment)
        spans.append((start, end, ch.provision_id))
        parts.append(segment)
        cursor = end + 2  # "\n\n" separator

    full_text = "\n\n".join(parts)
    total_len = len(full_text)
    baseline: list[BaselineChunk] = []

    pos = 0
    idx = 0
    while pos < total_len:
        raw_end = min(pos + chunk_chars, total_len)
        end = raw_end
        if end < total_len:
            # Prefer breaking on whitespace within the last 150 chars so words are not split
            space_pos = full_text.rfind(" ", pos + chunk_chars // 2, raw_end)
            if space_pos > pos:
                end = space_pos

        window_text = full_text[pos:end].strip()
        covered = [prov_id for s_start, s_end, prov_id in spans if s_end > pos and s_start < end]
        # Preserve order while deduplicating
        covered_unique = list(dict.fromkeys(covered))

        if window_text:
            baseline.append(
                BaselineChunk(
                    chunk_id=f"fixed:{lang}:{act}:{idx:04d}",
                    act=act,
                    language=lang,
                    celex=celex,
                    version_date=version_date,
                    chunk_index=idx,
                    char_start=pos,
                    char_end=end,
                    covered_provision_ids=covered_unique,
                    eurlex_url=eurlex_url,
                    text=window_text,
                )
            )
            idx += 1

        if end >= total_len:
            break
        next_pos = max(pos + 1, end - overlap_chars)
        # Snap overlap start forward to next whitespace if mid-word
        if next_pos < total_len and not full_text[next_pos - 1].isspace():
            ws = full_text.find(" ", next_pos, end)
            if ws != -1:
                next_pos = ws + 1
        pos = next_pos

    return baseline


def verify_completeness(
    *,
    structural_chunks: list[LegalChunk],
    baseline_chunks: list[BaselineChunk],
    expected_by_act_lang: dict[tuple[ActId, LangCode], tuple[list[str], list[str]]],
) -> StructureReport:
    """Verify structural completeness, text cleanliness, and EN/DE parity across the corpus."""
    errors: list[str] = []
    act_reports: dict[str, ActLanguageReport] = {}

    for act in ("ai_act", "gdpr"):
        act_typed: Literal["ai_act", "gdpr"] = act
        for lang in ("en", "de"):
            lang_typed: Literal["en", "de"] = lang
            subset = [
                c for c in structural_chunks if c.act == act_typed and c.language == lang_typed
            ]
            base_subset = [
                b for b in baseline_chunks if b.act == act_typed and b.language == lang_typed
            ]
            exp_arts, exp_anxs = expected_by_act_lang[(act_typed, lang_typed)]

            parsed_arts = list(dict.fromkeys(c.article for c in subset if c.article is not None))
            parsed_anxs = list(dict.fromkeys(c.annex for c in subset if c.annex is not None))
            missing_arts = [a for a in exp_arts if a not in set(parsed_arts)]
            missing_anxs = [a for a in exp_anxs if a not in set(parsed_anxs)]

            recitals_by_source: dict[str, int] = {}
            for c in subset:
                if c.unit_type == "recital":
                    recitals_by_source[c.source_act] = recitals_by_source.get(c.source_act, 0) + 1

            empty_chunks = sum(1 for c in subset if not c.text.strip())
            modref_leaks = sum(1 for c in subset if MODREF_MARKER_RE.search(c.text))

            if missing_arts:
                errors.append(f"{act}_{lang}: missing articles {missing_arts}")
            if missing_anxs:
                errors.append(f"{act}_{lang}: missing annexes {missing_anxs}")
            if empty_chunks:
                errors.append(f"{act}_{lang}: {empty_chunks} chunks have empty text")
            if modref_leaks:
                errors.append(f"{act}_{lang}: {modref_leaks} chunks leaked consolidation markers")

            if act_typed == "gdpr":
                if len(parsed_arts) != EXPECTED_GDPR_ARTICLE_COUNT:
                    errors.append(
                        f"gdpr_{lang}: expected {EXPECTED_GDPR_ARTICLE_COUNT} articles, "
                        f"got {len(parsed_arts)}"
                    )
                if recitals_by_source.get(GDPR_CELEX, 0) != EXPECTED_GDPR_RECITAL_COUNT:
                    errors.append(
                        f"gdpr_{lang}: expected {EXPECTED_GDPR_RECITAL_COUNT} recitals, "
                        f"got {recitals_by_source.get(GDPR_CELEX, 0)}"
                    )
            else:
                if len(parsed_arts) < 113:
                    errors.append(f"ai_act_{lang}: expected >=113 articles, got {len(parsed_arts)}")
                if (
                    recitals_by_source.get(AI_ACT_CELEX, 0)
                    != EXPECTED_AI_ACT_ORIGINAL_RECITAL_COUNT
                ):
                    errors.append(
                        f"ai_act_{lang}: expected {EXPECTED_AI_ACT_ORIGINAL_RECITAL_COUNT} "
                        f"original recitals, got {recitals_by_source.get(AI_ACT_CELEX, 0)}"
                    )
                if recitals_by_source.get(AI_ACT_AMENDING_CELEX, 0) <= 0:
                    errors.append(
                        f"ai_act_{lang}: missing amending recitals from {AI_ACT_AMENDING_CELEX}"
                    )
                if len(parsed_anxs) < 13:
                    errors.append(f"ai_act_{lang}: expected >=13 annexes, got {len(parsed_anxs)}")

            act_reports[f"{act}_{lang}"] = ActLanguageReport(
                act=act_typed,
                language=lang_typed,
                expected_articles=exp_arts,
                parsed_articles=parsed_arts,
                missing_articles=missing_arts,
                expected_annexes=exp_anxs,
                parsed_annexes=parsed_anxs,
                missing_annexes=missing_anxs,
                recitals_by_source=recitals_by_source,
                total_structural_chunks=len(subset),
                total_baseline_chunks=len(base_subset),
                empty_text_chunks=empty_chunks,
                modref_leak_chunks=modref_leaks,
            )

        # EN/DE structural parity checks (articles, annexes, recitals, and exact provision IDs)
        en_rep = act_reports[f"{act}_en"]
        de_rep = act_reports[f"{act}_de"]
        if en_rep.parsed_articles != de_rep.parsed_articles:
            errors.append(f"{act}: EN/DE article list mismatch")
        if en_rep.parsed_annexes != de_rep.parsed_annexes:
            errors.append(f"{act}: EN/DE annex list mismatch")
        if en_rep.recitals_by_source != de_rep.recitals_by_source:
            errors.append(
                f"{act}: EN/DE recital counts mismatch "
                f"({en_rep.recitals_by_source} vs {de_rep.recitals_by_source})"
            )
        en_provs = {
            c.provision_id for c in structural_chunks if c.act == act and c.language == "en"
        }
        de_provs = {
            c.provision_id for c in structural_chunks if c.act == act and c.language == "de"
        }
        if en_provs != de_provs:
            errors.append(
                f"{act}: EN/DE provision_id parity mismatch "
                f"(only_en={len(en_provs - de_provs)}, only_de={len(de_provs - en_provs)})"
            )

    # Unique chunk_id check
    chunk_ids = [c.chunk_id for c in structural_chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        errors.append("Duplicate chunk_id detected in structural chunks")

    return StructureReport(
        generated_at=datetime.now(UTC).isoformat(),
        passed=len(errors) == 0,
        errors=errors,
        acts=act_reports,
    )


def run_parse_pipeline(repo_root: Path) -> StructureReport:
    """Parse all downloaded documents from data/manifest.json and write processed JSONL + report."""
    manifest_path = repo_root / "data" / "manifest.json"
    manifest = CorpusManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    structural_chunks: list[LegalChunk] = []
    expected_by_act_lang: dict[tuple[ActId, LangCode], tuple[list[str], list[str]]] = {}
    consolidated_meta: dict[tuple[ActId, LangCode], ManifestDocument] = {}

    for mdoc in manifest.documents:
        xhtml_path = repo_root / mdoc.local_path
        doc = parse_xhtml_bytes(xhtml_path.read_bytes())

        if mdoc.role == "consolidated_body":
            consolidated_meta[(mdoc.act, mdoc.language)] = mdoc
            expected_by_act_lang[(mdoc.act, mdoc.language)] = (
                _derive_expected_articles(doc),
                _derive_expected_annexes(doc),
            )
            structural_chunks.extend(parse_consolidated_articles(doc, mdoc))
            structural_chunks.extend(parse_consolidated_annexes(doc, mdoc))
        else:
            structural_chunks.extend(parse_recitals(doc, mdoc))

    baseline_chunks: list[BaselineChunk] = []
    for (act, lang), mdoc in consolidated_meta.items():
        baseline_chunks.extend(
            build_fixed_baseline_chunks(
                structural_chunks,
                act=act,
                lang=lang,
                celex=mdoc.celex,
                version_date=mdoc.version_date,
                eurlex_url=mdoc.eurlex_url,
            )
        )

    report = verify_completeness(
        structural_chunks=structural_chunks,
        baseline_chunks=baseline_chunks,
        expected_by_act_lang=expected_by_act_lang,
    )

    out_dir = repo_root / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "chunks_structural.jsonl").open("w", encoding="utf-8") as f:
        for ch in structural_chunks:
            f.write(ch.model_dump_json() + "\n")

    with (out_dir / "chunks_fixed_baseline.jsonl").open("w", encoding="utf-8") as f:
        for bch in baseline_chunks:
            f.write(bch.model_dump_json() + "\n")

    (out_dir / "structure_report.json").write_text(
        json.dumps(report.model_dump(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    """CLI entry point to parse the downloaded corpus and verify structural completeness."""
    report = run_parse_pipeline(Path.cwd())
    print(f"Completeness check passed: {report.passed}")
    for key, rep in report.acts.items():
        print(
            f"  {key}: articles={len(rep.parsed_articles)}/{len(rep.expected_articles)}, "
            f"annexes={len(rep.parsed_annexes)}/{len(rep.expected_annexes)}, "
            f"recitals={rep.recitals_by_source}, "
            f"structural_chunks={rep.total_structural_chunks}, "
            f"baseline_chunks={rep.total_baseline_chunks}"
        )
    if not report.passed:
        for err in report.errors:
            print(f"  ERROR: {err}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
