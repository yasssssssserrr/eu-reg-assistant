"""Phase 1 tests for Cellar manifest, XHTML legal-structure parser, and completeness report."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from eu_reg_assistant.ingest.cellar import (
    AI_ACT_AMENDING_CELEX,
    AI_ACT_CELEX,
    GDPR_CELEX,
    CorpusManifest,
    ManifestDocument,
)
from eu_reg_assistant.ingest.models import LegalChunk, StructureReport
from eu_reg_assistant.ingest.parser import (
    MODREF_MARKER_RE,
    build_fixed_baseline_chunks,
    parse_consolidated_annexes,
    parse_consolidated_articles,
    parse_recitals,
    parse_xhtml_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_manifest_doc(
    *,
    act: str = "ai_act",
    role: str = "consolidated_body",
    celex: str = "02024R1689-20260727",
    lang: str = "en",
) -> ManifestDocument:
    return ManifestDocument(
        doc_id=f"{act}_{role}_{lang}",
        act=act,  # type: ignore[arg-type]
        role=role,  # type: ignore[arg-type]
        celex=celex,
        language=lang,  # type: ignore[arg-type]
        version_date="2026-07-27",
        request_url=f"https://publications.europa.eu/resource/celex/{celex}",
        resolved_cellar_url=f"http://publications.europa.eu/resource/cellar/mock/{lang}",
        eurlex_url=f"https://eur-lex.europa.eu/legal-content/{lang.upper()}/TXT/HTML/?uri=CELEX:{celex}",
        local_path=f"data/raw/mock_{lang}.xhtml",
        sha256="0" * 64,
        size_bytes=123,
        downloaded_at="2026-12-24T00:00:00+00:00",
    )


def test_parse_en_and_de_paragraphs_and_2026_insertion() -> None:
    """EN '1.' and DE '(1)' produce identical provision_ids, strip markers, and flag 2026/1744."""
    en_xhtml = """
    <html><body>
      <div id="cpt_I">
        <p class="title-division-1">CHAPTER I</p>
        <p class="title-division-2">GENERAL PROVISIONS</p>
        <p class="modref">
          <a href="http://publications.europa.eu/resource/celex/32026R1744"
             title="32026R1744: INSERTED">▼M1</a>
        </p>
        <div class="eli-subdivision" id="art_4a">
          <p class="title-article-norm">Article 4a</p>
          <div class="eli-title"><p class="stitle-article-norm">Bias detection</p></div>
          <div class="norm"><span class="no-parag">1. </span>
            <p class="norm">Providers may
              <a title="32016R0679R(02)"><span class="boldface">►C1</span></a>process
              special data<span class="boldface"> ◄ </span>safely.</p>
          </div>
          <div class="norm"><span class="no-parag">1a. </span>
            <p class="norm">Additional safeguard applies.</p>
          </div>
        </div>
      </div>
    </body></html>
    """
    de_xhtml = """
    <html><body>
      <div id="cpt_I">
        <p class="title-division-1">KAPITEL I</p>
        <p class="title-division-2">ALLGEMEINE BESTIMMUNGEN</p>
        <p class="modref">
          <a href="http://publications.europa.eu/resource/celex/32026R1744"
             title="32026R1744: INSERTED">▼M1</a>
        </p>
        <div class="eli-subdivision" id="art_4a">
          <p class="title-article-norm">Artikel 4a</p>
          <div class="eli-title"><p class="stitle-article-norm">Erkennung von Verzerrungen</p></div>
          <div class="norm"><span class="no-parag">(1) </span>
            <p class="norm">Anbieter dürfen besondere Daten sicher verarbeiten.</p>
          </div>
          <div class="norm"><span class="no-parag">(1a) </span>
            <p class="norm">Zusätzliche Schutzmaßnahme gilt.</p>
          </div>
        </div>
      </div>
    </body></html>
    """
    en_chunks = parse_consolidated_articles(
        parse_xhtml_bytes(en_xhtml.encode()), _make_manifest_doc(lang="en")
    )
    de_chunks = parse_consolidated_articles(
        parse_xhtml_bytes(de_xhtml.encode()), _make_manifest_doc(lang="de")
    )

    assert [c.provision_id for c in en_chunks] == ["ai_act:art_4a:1", "ai_act:art_4a:1a"]
    assert [c.provision_id for c in de_chunks] == ["ai_act:art_4a:1", "ai_act:art_4a:1a"]
    assert all(c.amended_by_2026_1744 for c in en_chunks + de_chunks)
    assert all(not MODREF_MARKER_RE.search(c.text) for c in en_chunks + de_chunks)
    assert "process special data safely." in en_chunks[0].text
    assert en_chunks[0].chapter == "CHAPTER I — GENERAL PROVISIONS"
    assert de_chunks[0].chapter == "KAPITEL I — ALLGEMEINE BESTIMMUNGEN"


def test_parse_consolidated_annexes_sections_and_lettered_points() -> None:
    """Annex parser extracts numbered points, lettered points, sections, and 2026 markers."""
    xhtml = """
    <html><body>
      <p class="modref">
        <a href="http://publications.europa.eu/resource/celex/32026R1744"
           title="32026R1744: INSERTED">▼M1</a>
      </p>
      <div id="anx_XIII">
        <p class="title-annex-1">ANNEX XIII</p>
        <p class="title-annex-2">Systemic risk criteria</p>
        <p class="title-gr-seq-level-1">Section 1</p>
        <div class="grid-container grid-list">
          <div class="grid-list-column-1"><span>(a)</span></div>
          <div class="grid-list-column-2"><p class="norm">Number of parameters.</p></div>
        </div>
        <div class="grid-container grid-list">
          <div class="grid-list-column-1"><span>1.</span></div>
          <div class="grid-list-column-2"><p class="norm">Compute threshold.</p></div>
        </div>
      </div>
    </body></html>
    """
    chunks = parse_consolidated_annexes(parse_xhtml_bytes(xhtml.encode()), _make_manifest_doc())
    assert [c.provision_id for c in chunks] == ["ai_act:anx_XIII:s1_pa", "ai_act:anx_XIII:s1_p1"]
    assert [c.annex_point for c in chunks] == ["a", "1"]
    assert all(c.annex_title == "Systemic risk criteria" for c in chunks)
    assert all(c.amended_by_2026_1744 for c in chunks)


def test_parse_recitals_strips_footnotes_preserves_tail() -> None:
    """Recital parser strips superscript footnote links without dropping trailing text."""
    xhtml = """
    <html><body>
      <div class="eli-subdivision" id="rct_1">
        <table><tbody><tr>
          <td><p class="oj-normal">(1)</p></td>
          <td><p class="oj-normal">Regulation (EU) 2024/1689
            <a href="#n1">(<span class="oj-super oj-note-tag">5</span>)</a>
            lays down harmonised rules.</p></td>
        </tr></tbody></table>
      </div>
    </body></html>
    """
    mdoc = _make_manifest_doc(role="amending_recitals", celex=AI_ACT_AMENDING_CELEX, lang="en")
    chunks = parse_recitals(parse_xhtml_bytes(xhtml.encode()), mdoc)
    assert len(chunks) == 1
    assert chunks[0].provision_id == f"ai_act:rct_{AI_ACT_AMENDING_CELEX}:1"
    assert chunks[0].amended_by_2026_1744 is True
    assert chunks[0].text == "Regulation (EU) 2024/1689 lays down harmonised rules."


def test_fixed_baseline_tracks_covered_provisions() -> None:
    """Fixed-size baseline chunks overlap cleanly and cover every input provision_id."""
    sample_chunks = [
        LegalChunk(
            chunk_id=f"en:gdpr:art_{i}",
            provision_id=f"gdpr:art_{i}",
            act="gdpr",
            unit_type="article",
            language="en",
            celex="02016R0679-20160504",
            source_act="02016R0679-20160504",
            version_date="2016-05-04",
            article=str(i),
            eurlex_url="https://eur-lex.europa.eu/mock",
            citation_label=f"Art. {i} GDPR",
            text=("word " * 80).strip(),
        )
        for i in range(1, 6)
    ]
    baseline = build_fixed_baseline_chunks(
        sample_chunks,
        act="gdpr",
        lang="en",
        celex="02016R0679-20160504",
        version_date="2016-05-04",
        eurlex_url="https://eur-lex.europa.eu/mock",
        chunk_chars=600,
        overlap_chars=100,
    )
    assert len(baseline) >= 3
    covered_all = {p for b in baseline for p in b.covered_provision_ids}
    assert covered_all == {f"gdpr:art_{i}" for i in range(1, 6)}


def test_manifest_and_structure_report_committed() -> None:
    """Committed manifest.json and structure_report.json verify full EN/DE corpus integrity."""
    manifest_path = REPO_ROOT / "data" / "manifest.json"
    report_path = REPO_ROOT / "data" / "processed" / "structure_report.json"

    manifest = CorpusManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest.documents) == 10
    assert "Commission Decision 2011/833/EU" in manifest.reuse_notice
    assert AI_ACT_AMENDING_CELEX in manifest.discoveries["ai_act"].consolidates_celexes
    assert all(len(d.sha256) == 64 for d in manifest.documents)

    report = StructureReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    assert report.passed is True
    assert report.errors == []

    for lang in ("en", "de"):
        ai = report.acts[f"ai_act_{lang}"]
        gdpr = report.acts[f"gdpr_{lang}"]
        assert len(ai.parsed_articles) == len(ai.expected_articles) == 119
        assert ai.missing_articles == []
        assert len(ai.parsed_annexes) == len(ai.expected_annexes) == 14
        assert ai.recitals_by_source[AI_ACT_CELEX] == 180
        assert ai.recitals_by_source[AI_ACT_AMENDING_CELEX] == 47
        assert ai.modref_leak_chunks == 0

        assert len(gdpr.parsed_articles) == len(gdpr.expected_articles) == 99
        assert gdpr.missing_articles == []
        assert gdpr.recitals_by_source[GDPR_CELEX] == 173
        assert gdpr.modref_leak_chunks == 0


def test_local_raw_checksums_and_amended_provisions_when_present() -> None:
    """When raw XHTML and parsed JSONL exist locally, verify SHA-256 and 2026/1744 provisions."""
    jsonl_path = REPO_ROOT / "data" / "processed" / "chunks_structural.jsonl"
    raw_dir = REPO_ROOT / "data" / "raw"
    if not jsonl_path.exists() or not raw_dir.exists():
        pytest.skip("Local raw/processed JSONL not present (run ingest.cellar and ingest.parser)")

    manifest = CorpusManifest.model_validate_json(
        (REPO_ROOT / "data" / "manifest.json").read_text(encoding="utf-8")
    )
    for doc in manifest.documents:
        actual = hashlib.sha256((REPO_ROOT / doc.local_path).read_bytes()).hexdigest()
        assert actual == doc.sha256, f"Checksum mismatch for {doc.doc_id}"

    rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {r["chunk_id"]: r for r in rows}

    # Verify inserted lettered articles and Annex XIV from Regulation (EU) 2026/1744
    for cid in (
        "en:ai_act:art_4a:1",
        "de:ai_act:art_4a:1",
        "en:ai_act:art_75a:1",
        "de:ai_act:art_75a:1",
        "en:ai_act:art_113",
        "de:ai_act:art_113",
    ):
        assert cid in by_id, f"Missing expected chunk {cid}"
        assert by_id[cid]["amended_by_2026_1744"] is True

    # Verify EN/DE 1-to-1 provision_id parity across entire parsed corpus
    en_provs = {r["provision_id"] for r in rows if r["language"] == "en"}
    de_provs = {r["provision_id"] for r in rows if r["language"] == "de"}
    assert en_provs == de_provs


def test_cellar_discover_act_enforces_required_2026_amendment() -> None:
    """discover_act returns discovery when 32026R1744 is present and raises when missing."""
    import httpx

    from eu_reg_assistant.ingest.cellar import CorpusDiscoveryError, discover_act

    def _make_transport(consolidated_celexes: list[str]) -> httpx.MockTransport:
        call_n = {"i": 0}

        def _handler(_: httpx.Request) -> httpx.Response:
            call_n["i"] += 1
            if call_n["i"] == 1:
                bindings = [
                    {
                        "work": {"value": "http://publications.europa.eu/resource/cellar/mock"},
                        "celex": {"value": "02024R1689-20260727"},
                        "date": {"value": "2026-07-27"},
                    }
                ]
            elif call_n["i"] == 2:
                bindings = [{"inc_celex": {"value": c}} for c in consolidated_celexes]
            else:
                bindings = []
            return httpx.Response(200, json={"results": {"bindings": bindings}})

        return httpx.MockTransport(_handler)

    with httpx.Client(transport=_make_transport(["32024R1689", "32026R1744"])) as ok_client:
        disc = discover_act(ok_client, "32024R1689", required_amending_celex="32026R1744")
        assert disc.latest_consolidated_celex == "02024R1689-20260727"

    with (
        httpx.Client(transport=_make_transport(["32024R1689"])) as stale_client,
        pytest.raises(CorpusDiscoveryError, match="32026R1744"),
    ):
        discover_act(stale_client, "32024R1689", required_amending_celex="32026R1744")
