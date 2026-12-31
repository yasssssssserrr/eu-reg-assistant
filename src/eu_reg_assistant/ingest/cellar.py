"""Download EU AI Act and GDPR texts via the official Publications Office Cellar API."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

SPARQL_ENDPOINT = "https://publications.europa.eu/webapi/rdf/sparql"
CELLAR_CELEX_BASE = "https://publications.europa.eu/resource/celex"
USER_AGENT = "eu-reg-assistant/0.1 (https://github.com/local/eu-reg-assistant)"

AI_ACT_CELEX = "32024R1689"
AI_ACT_AMENDING_CELEX = "32026R1744"
GDPR_CELEX = "32016R0679"

LANGUAGES: tuple[tuple[Literal["en", "de"], str], ...] = (
    ("en", "eng"),
    ("de", "deu"),
)

EUR_LEX_REUSE_NOTICE = (
    "© European Union, https://eur-lex.europa.eu/, 1998-2026. "
    "Reused under Commission Decision 2011/833/EU on the reuse of Commission documents. "
    "Only European Union legislation published in the paper/electronic Official Journal "
    "of the European Union is deemed authentic."
)


class CorpusDiscoveryError(RuntimeError):
    """Raised when required consolidated or amending acts are missing in Cellar."""


class ActDiscovery(BaseModel):
    """Cellar SPARQL discovery summary for a base EU regulation."""

    base_celex: str
    latest_consolidated_celex: str
    consolidated_date: str
    consolidated_work_uri: str
    consolidates_celexes: list[str]
    amendments: list[dict[str, str]]
    corrigenda: list[dict[str, str]]


class ManifestDocument(BaseModel):
    """Metadata and checksum for a single downloaded Cellar XHTML document."""

    doc_id: str
    act: Literal["ai_act", "gdpr"]
    role: Literal["consolidated_body", "original_recitals", "amending_recitals"]
    celex: str
    language: Literal["en", "de"]
    version_date: str
    request_url: str
    resolved_cellar_url: str
    eurlex_url: str
    local_path: str
    sha256: str
    size_bytes: int
    downloaded_at: str


class CorpusManifest(BaseModel):
    """Complete manifest for the ingested legal corpus."""

    generated_at: str
    sparql_endpoint: str = SPARQL_ENDPOINT
    reuse_notice: str = EUR_LEX_REUSE_NOTICE
    discoveries: dict[str, ActDiscovery] = Field(default_factory=dict)
    documents: list[ManifestDocument] = Field(default_factory=list)


def _run_sparql(client: httpx.Client, query: str) -> list[dict[str, dict[str, str]]]:
    resp = client.post(
        SPARQL_ENDPOINT,
        data={"query": query},
        headers={
            "Accept": "application/sparql-results+json",
            "User-Agent": USER_AGENT,
        },
        timeout=45.0,
    )
    resp.raise_for_status()
    payload: dict[str, Any] = resp.json()
    bindings: list[dict[str, dict[str, str]]] = payload["results"]["bindings"]
    return bindings


def discover_act(
    client: httpx.Client,
    base_celex: str,
    required_amending_celex: str | None = None,
) -> ActDiscovery:
    """Query Cellar SPARQL for the latest consolidated version, amendments, and corrigenda."""
    expected_cons_prefix = "0" + base_celex[1:]

    # 1. Consolidated versions for this base act (Sector 0 CELEX matching base act)
    cons_query = f"""
    PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
    PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
    SELECT DISTINCT ?work ?celex ?date WHERE {{
      ?orig cdm:resource_legal_id_celex "{base_celex}"^^xsd:string .
      ?work cdm:act_consolidated_consolidates_resource_legal ?orig ;
            cdm:resource_legal_id_celex ?celex ;
            cdm:act_consolidated_date ?date .
      FILTER(STRSTARTS(STR(?celex), "{expected_cons_prefix}-"))
    }} ORDER BY DESC(?date)
    """
    cons_rows = _run_sparql(client, cons_query)
    if not cons_rows:
        raise CorpusDiscoveryError(
            f"No consolidated version found in Cellar for base CELEX {base_celex}"
        )

    latest = cons_rows[0]
    cons_celex = latest["celex"]["value"]
    cons_date = latest["date"]["value"]
    cons_work_uri = latest["work"]["value"]

    # 2. Which legal resources are consolidated into that latest consolidated work?
    included_query = f"""
    PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
    SELECT DISTINCT ?inc_celex WHERE {{
      <{cons_work_uri}> cdm:act_consolidated_consolidates_resource_legal ?inc .
      ?inc cdm:resource_legal_id_celex ?inc_celex .
    }} ORDER BY ?inc_celex
    """
    consolidates_celexes = [
        row["inc_celex"]["value"] for row in _run_sparql(client, included_query)
    ]

    if required_amending_celex and required_amending_celex not in consolidates_celexes:
        raise CorpusDiscoveryError(
            f"Latest consolidated version {cons_celex} ({cons_date}) does NOT include "
            f"required amending act {required_amending_celex}. "
            f"Found consolidated acts: {consolidates_celexes}"
        )

    # 3. Amendments & corrigenda targeting the base act (and required amending act if any)
    target_values = f'"{base_celex}"^^xsd:string'
    if required_amending_celex:
        target_values += f' "{required_amending_celex}"^^xsd:string'

    rel_query = f"""
    PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
    PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
    SELECT DISTINCT ?rel ?target_celex ?celex ?date WHERE {{
      VALUES ?target_celex {{ {target_values} }}
      ?orig cdm:resource_legal_id_celex ?target_celex .
      {{
        ?w cdm:resource_legal_amends_resource_legal ?orig .
        BIND("amends" AS ?rel)
      }} UNION {{
        ?w cdm:resource_legal_corrects_resource_legal ?orig .
        BIND("corrects" AS ?rel)
      }}
      OPTIONAL {{ ?w cdm:resource_legal_id_celex ?celex . }}
      OPTIONAL {{ ?w cdm:work_date_document ?date . }}
    }} ORDER BY ?rel ?date ?celex
    """
    amendments: list[dict[str, str]] = []
    corrigenda: list[dict[str, str]] = []
    for row in _run_sparql(client, rel_query):
        entry = {
            "celex": row.get("celex", {}).get("value", ""),
            "date": row.get("date", {}).get("value", ""),
            "target": row["target_celex"]["value"],
        }
        if row["rel"]["value"] == "amends":
            amendments.append(entry)
        else:
            corrigenda.append(entry)

    return ActDiscovery(
        base_celex=base_celex,
        latest_consolidated_celex=cons_celex,
        consolidated_date=cons_date,
        consolidated_work_uri=cons_work_uri,
        consolidates_celexes=consolidates_celexes,
        amendments=amendments,
        corrigenda=corrigenda,
    )


def get_document_date(client: httpx.Client, celex: str) -> str:
    """Look up cdm:work_date_document for a CELEX act."""
    query = f"""
    PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
    PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
    SELECT DISTINCT ?date WHERE {{
      ?w cdm:resource_legal_id_celex "{celex}"^^xsd:string ;
         cdm:work_date_document ?date .
    }} LIMIT 1
    """
    rows = _run_sparql(client, query)
    return rows[0]["date"]["value"] if rows else ""


def download_xhtml(
    client: httpx.Client,
    *,
    doc_id: str,
    act: Literal["ai_act", "gdpr"],
    role: Literal["consolidated_body", "original_recitals", "amending_recitals"],
    celex: str,
    lang_code: Literal["en", "de"],
    cellar_lang: str,
    version_date: str,
    out_dir: Path,
) -> ManifestDocument:
    """Download one XHTML manifestation via Cellar REST content negotiation."""
    request_url = f"{CELLAR_CELEX_BASE}/{celex}"
    resp = client.get(
        request_url,
        headers={
            "Accept": "application/xhtml+xml",
            "Accept-Language": cellar_lang,
            "User-Agent": USER_AGENT,
        },
        follow_redirects=True,
        timeout=60.0,
    )
    resp.raise_for_status()
    content = resp.content
    sha256 = hashlib.sha256(content).hexdigest()

    out_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{doc_id}.xhtml"
    file_path = out_dir / filename
    file_path.write_bytes(content)

    eurlex_lang = lang_code.upper()
    eurlex_url = (
        f"https://eur-lex.europa.eu/legal-content/{eurlex_lang}/TXT/HTML/?uri=CELEX:{celex}"
    )

    return ManifestDocument(
        doc_id=doc_id,
        act=act,
        role=role,
        celex=celex,
        language=lang_code,
        version_date=version_date,
        request_url=request_url,
        resolved_cellar_url=str(resp.url),
        eurlex_url=eurlex_url,
        local_path=f"data/raw/{filename}",
        sha256=sha256,
        size_bytes=len(content),
        downloaded_at=datetime.now(UTC).isoformat(),
    )


def fetch_corpus(repo_root: Path) -> CorpusManifest:
    """Discover latest consolidated versions, download all EN/DE XHTML files, and write manifest."""
    raw_dir = repo_root / "data" / "raw"
    manifest_path = repo_root / "data" / "manifest.json"

    with httpx.Client() as client:
        ai_act_disc = discover_act(
            client,
            AI_ACT_CELEX,
            required_amending_celex=AI_ACT_AMENDING_CELEX,
        )
        gdpr_disc = discover_act(client, GDPR_CELEX)

        ai_act_orig_date = get_document_date(client, AI_ACT_CELEX)
        ai_act_amend_date = get_document_date(client, AI_ACT_AMENDING_CELEX)
        gdpr_orig_date = get_document_date(client, GDPR_CELEX)

        specs: list[
            tuple[
                str,
                Literal["ai_act", "gdpr"],
                Literal["consolidated_body", "original_recitals", "amending_recitals"],
                str,
                str,
            ]
        ] = [
            (
                "ai_act_consolidated",
                "ai_act",
                "consolidated_body",
                ai_act_disc.latest_consolidated_celex,
                ai_act_disc.consolidated_date,
            ),
            (
                "ai_act_original",
                "ai_act",
                "original_recitals",
                AI_ACT_CELEX,
                ai_act_orig_date,
            ),
            (
                "ai_act_2026_1744",
                "ai_act",
                "amending_recitals",
                AI_ACT_AMENDING_CELEX,
                ai_act_amend_date,
            ),
            (
                "gdpr_consolidated",
                "gdpr",
                "consolidated_body",
                gdpr_disc.latest_consolidated_celex,
                gdpr_disc.consolidated_date,
            ),
            (
                "gdpr_original",
                "gdpr",
                "original_recitals",
                GDPR_CELEX,
                gdpr_orig_date,
            ),
        ]

        docs: list[ManifestDocument] = []
        for stem, act, role, celex, ver_date in specs:
            for lang_code, cellar_lang in LANGUAGES:
                doc = download_xhtml(
                    client,
                    doc_id=f"{stem}_{lang_code}",
                    act=act,
                    role=role,
                    celex=celex,
                    lang_code=lang_code,
                    cellar_lang=cellar_lang,
                    version_date=ver_date,
                    out_dir=raw_dir,
                )
                docs.append(doc)

    manifest = CorpusManifest(
        generated_at=datetime.now(UTC).isoformat(),
        discoveries={"ai_act": ai_act_disc, "gdpr": gdpr_disc},
        documents=docs,
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest.model_dump(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    """CLI entry point to download the corpus and generate data/manifest.json."""
    repo_root = Path.cwd()
    manifest = fetch_corpus(repo_root)
    print(f"Wrote data/manifest.json with {len(manifest.documents)} documents:")
    for doc in manifest.documents:
        print(
            f"  - {doc.doc_id}: {doc.celex} ({doc.version_date}, {doc.language}) "
            f"{doc.size_bytes:,} bytes sha256={doc.sha256[:12]}..."
        )


if __name__ == "__main__":
    main()
