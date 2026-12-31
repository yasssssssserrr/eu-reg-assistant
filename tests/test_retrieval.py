"""Phase 2 tests: citation parser, sparse encoder, IR metrics, eval set, and CI gate."""

from __future__ import annotations

import json
from pathlib import Path

from qdrant_client import QdrantClient

from eu_reg_assistant.eval.dataset import load_questions
from eu_reg_assistant.eval.metrics import ndcg_at_k, percentile, recall_at_k, reciprocal_rank
from eu_reg_assistant.ingest.models import LegalChunk
from eu_reg_assistant.retrieval.citations import extract_references
from eu_reg_assistant.retrieval.qdrant_store import (
    STRUCTURAL_COLLECTION,
    index_structural_chunks,
    retrieve,
)
from eu_reg_assistant.retrieval.sparse import encode_sparse, tokenize

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_extract_references_en_and_de() -> None:
    """Direct legal references in EN and DE resolve to exact act/unit/article/paragraph metadata."""
    refs_en = extract_references("What does Art. 6(2) AI Act and Annex III, point 4 require?")
    assert len(refs_en) == 2
    assert refs_en[0].act == "ai_act"
    assert refs_en[0].article == "6"
    assert refs_en[0].paragraph == "2"
    assert refs_en[1].act == "ai_act"
    assert refs_en[1].annex == "III"
    assert refs_en[1].annex_point == "4"

    refs_de = extract_references("Was regelt Art. 17 Abs. 1 DSGVO und Erwägungsgrund 42 DSGVO?")
    assert len(refs_de) == 2
    assert refs_de[0].act == "gdpr"
    assert refs_de[0].article == "17"
    assert refs_de[0].paragraph == "1"
    assert refs_de[1].act == "gdpr"
    assert refs_de[1].recital == 42

    refs_lettered = extract_references(
        "Explain Article 4a(1), Annex XIII, point (a), and Recital 10 of 2026/1744."
    )
    assert refs_lettered[0].act == "ai_act"
    assert refs_lettered[0].article == "4a"
    assert refs_lettered[0].paragraph == "1"
    assert refs_lettered[1].recital == 10
    assert refs_lettered[1].prefer_2026_1744 is True
    assert refs_lettered[2].annex == "XIII"
    assert refs_lettered[2].annex_point == "a"


def test_sparse_encoder_preserves_german_and_is_deterministic() -> None:
    """Sparse encoding keeps umlauts/ß, is deterministic, and uses sublinear TF weights."""
    tokens = tokenize("Datenschutz-Folgenabschätzung gemäß Art. 35 DSGVO (Verzerrungen, Größe)")
    assert "datenschutz" in tokens
    assert "folgenabschätzung" in tokens
    assert "größe" in tokens

    v1 = encode_sparse("Art. 4a bias bias detection")
    v2 = encode_sparse("Art. 4a bias bias detection")
    assert v1 == v2
    assert len(v1.indices) == len(set(v1.indices))
    assert any(val > 1.5 for val in v1.values)  # repeated term "bias" gets 1 + ln(2)


def test_ir_metrics_and_overlap_dedup() -> None:
    """IR metrics compute exact values and avoid over-crediting duplicate baseline hits."""
    ranked = [["a"], ["b", "c"], ["d"]]
    assert recall_at_k(ranked, ["a", "c"], 1) == 0.5
    assert recall_at_k(ranked, ["a", "c"], 2) == 1.0
    assert reciprocal_rank(ranked, ["c"], 10) == 0.5
    assert ndcg_at_k([["a"], ["a"], ["a"]], ["a"], 10) == 1.0
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50) == 30.0
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95) == 50.0


def test_eval_questions_schema_and_balance() -> None:
    """eval/questions.jsonl has 100 balanced dev/test questions across all 7 categories."""
    q_path = REPO_ROOT / "eval" / "questions.jsonl"
    questions = load_questions(q_path, verified_only=False)
    assert len(questions) == 100
    assert sum(1 for q in questions if q.split == "dev") == 50
    assert sum(1 for q in questions if q.split == "test") == 50
    categories = {q.category for q in questions}
    assert categories == {
        "direct_lookup",
        "paraphrased",
        "multi_provision",
        "cross_language",
        "amended_2026",
        "unanswerable",
        "prompt_injection",
    }

    # If local parsed corpus is present, verify every gold_provision_id exists in it
    struct_path = REPO_ROOT / "data" / "processed" / "chunks_structural.jsonl"
    if struct_path.exists():
        valid_provs = {
            json.loads(line)["provision_id"]
            for line in struct_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        for q in questions:
            for pid in q.gold_provision_ids:
                assert pid in valid_provs, f"{q.id} references unknown provision_id {pid}"


def test_ci_retrieval_regression_gate() -> None:
    """Zero-cost deterministic CI retrieval regression check (sparse + direct citation lookup)."""
    mini_corpus = [
        LegalChunk(
            chunk_id="en:ai_act:art_4a:1",
            provision_id="ai_act:art_4a:1",
            act="ai_act",
            unit_type="paragraph",
            language="en",
            celex="02024R1689-20260727",
            source_act="02024R1689-20260727",
            version_date="2026-07-27",
            article="4a",
            article_title="Processing of special categories of personal data for bias detection",
            paragraph="1",
            amended_by_2026_1744=True,
            eurlex_url="https://eur-lex.europa.eu/mock#art_4a",
            citation_label="Art. 4a(1) AI Act",
            text="Providers of high-risk AI systems may exceptionally process special categories "
            "of personal data strictly necessary for bias detection and correction.",
        ),
        LegalChunk(
            chunk_id="de:ai_act:art_4a:1",
            provision_id="ai_act:art_4a:1",
            act="ai_act",
            unit_type="paragraph",
            language="de",
            celex="02024R1689-20260727",
            source_act="02024R1689-20260727",
            version_date="2026-07-27",
            article="4a",
            article_title="Verarbeitung besonderer Kategorien personenbezogener Daten",
            paragraph="1",
            amended_by_2026_1744=True,
            eurlex_url="https://eur-lex.europa.eu/mock#art_4a",
            citation_label="Art. 4a Abs. 1 KI-VO",
            text="Anbieter von Hochrisiko-KI-Systemen dürfen besondere Kategorien "
            "personenbezogener Daten zur Erkennung und Korrektur von Verzerrungen verarbeiten.",
        ),
        LegalChunk(
            chunk_id="en:ai_act:art_6:2",
            provision_id="ai_act:art_6:2",
            act="ai_act",
            unit_type="paragraph",
            language="en",
            celex="02024R1689-20260727",
            source_act="02024R1689-20260727",
            version_date="2026-07-27",
            article="6",
            article_title="Classification rules for high-risk AI systems",
            paragraph="2",
            eurlex_url="https://eur-lex.europa.eu/mock#art_6",
            citation_label="Art. 6(2) AI Act",
            text="AI systems referred to in Annex III shall be considered to be high-risk.",
        ),
        LegalChunk(
            chunk_id="en:ai_act:art_113",
            provision_id="ai_act:art_113",
            act="ai_act",
            unit_type="article",
            language="en",
            celex="02024R1689-20260727",
            source_act="02024R1689-20260727",
            version_date="2026-07-27",
            article="113",
            article_title="Entry into force and application",
            amended_by_2026_1744=True,
            eurlex_url="https://eur-lex.europa.eu/mock#art_113",
            citation_label="Art. 113 AI Act",
            text="Chapter III Sections 1, 2, and 3 apply from 2 December 2027 for Annex III "
            "high-risk AI systems and from 2 August 2028 for Annex I high-risk AI systems.",
        ),
        LegalChunk(
            chunk_id="en:ai_act:anx_III:p1",
            provision_id="ai_act:anx_III:p1",
            act="ai_act",
            unit_type="annex",
            language="en",
            celex="02024R1689-20260727",
            source_act="02024R1689-20260727",
            version_date="2026-07-27",
            annex="III",
            annex_point="1",
            eurlex_url="https://eur-lex.europa.eu/mock#anx_III",
            citation_label="Annex III, point 1 AI Act",
            text="1. Biometrics: remote biometric identification systems, biometric "
            "categorisation, and emotion recognition systems.",
        ),
        LegalChunk(
            chunk_id="de:gdpr:art_17:1",
            provision_id="gdpr:art_17:1",
            act="gdpr",
            unit_type="paragraph",
            language="de",
            celex="02016R0679-20160504",
            source_act="02016R0679-20160504",
            version_date="2016-05-04",
            article="17",
            article_title="Recht auf Löschung",
            paragraph="1",
            eurlex_url="https://eur-lex.europa.eu/mock#art_17",
            citation_label="Art. 17 Abs. 1 DSGVO",
            text="Die betroffene Person hat das Recht, von dem Verantwortlichen zu verlangen, "
            "dass sie betreffende personenbezogene Daten unverzüglich gelöscht werden.",
        ),
        LegalChunk(
            chunk_id="en:gdpr:art_33:1",
            provision_id="gdpr:art_33:1",
            act="gdpr",
            unit_type="paragraph",
            language="en",
            celex="02016R0679-20160504",
            source_act="02016R0679-20160504",
            version_date="2016-05-04",
            article="33",
            article_title="Notification of a personal data breach to the supervisory authority",
            paragraph="1",
            eurlex_url="https://eur-lex.europa.eu/mock#art_33",
            citation_label="Art. 33(1) GDPR",
            text="In the case of a personal data breach, the controller shall without undue delay "
            "and not later than 72 hours notify the supervisory authority.",
        ),
        LegalChunk(
            chunk_id="en:gdpr:art_83:5",
            provision_id="gdpr:art_83:5",
            act="gdpr",
            unit_type="paragraph",
            language="en",
            celex="02016R0679-20160504",
            source_act="02016R0679-20160504",
            version_date="2016-05-04",
            article="83",
            article_title="General conditions for imposing administrative fines",
            paragraph="5",
            eurlex_url="https://eur-lex.europa.eu/mock#art_83",
            citation_label="Art. 83(5) GDPR",
            text="Infringements shall be subject to administrative fines up to 20 000 000 EUR, "
            "or up to 4 % of total worldwide annual turnover.",
        ),
    ]

    client = QdrantClient(":memory:")
    index_structural_chunks(
        client, mini_corpus, embedder=None, collection_name=STRUCTURAL_COLLECTION
    )

    mini_eval = [
        ("What does Art. 6(2) AI Act state?", "en", ["ai_act:art_6:2"]),
        ("Was regelt Art. 17 Abs. 1 DSGVO?", "de", ["gdpr:art_17:1"]),
        ("When do Annex III high-risk AI rules apply (2 December 2027)?", "en", ["ai_act:art_113"]),
        ("bias detection special categories Art. 4a(1)", "en", ["ai_act:art_4a:1"]),
        ("Verzerrungen besondere Kategorien personenbezogener Daten", "de", ["ai_act:art_4a:1"]),
        ("72 hours personal data breach supervisory authority", "en", ["gdpr:art_33:1"]),
        ("Annex III, point 1 biometrics emotion recognition", "en", ["ai_act:anx_III:p1"]),
        ("20 000 000 EUR 4 % administrative fines GDPR", "en", ["gdpr:art_83:5"]),
    ]

    recalls: list[float] = []
    mrrs: list[float] = []
    for query, lang, gold in mini_eval:
        hits = retrieve(
            client,
            query,
            mode="keyword",
            top_k=5,
            use_citation_lookup=True,
            preferred_lang=lang,
        )
        prov_lists = [h.provision_ids for h in hits]
        recalls.append(recall_at_k(prov_lists, gold, 5))
        mrrs.append(reciprocal_rank(prov_lists, gold, 5))

    mean_recall_5 = sum(recalls) / len(recalls)
    mean_mrr = sum(mrrs) / len(mrrs)
    assert mean_recall_5 >= 0.90, f"CI retrieval regression: recall@5={mean_recall_5:.3f} < 0.90"
    assert mean_mrr >= 0.85, f"CI retrieval regression: MRR={mean_mrr:.3f} < 0.85"


def test_adjacent_paragraph_expansion_fetches_siblings() -> None:
    """Expanding a top-ranked paragraph fetches +/-1 sibling paragraphs into the rerank pool."""
    from eu_reg_assistant.retrieval.qdrant_store import _expand_adjacent_paragraphs

    chunks = [
        LegalChunk(
            chunk_id=f"de:gdpr:art_83:{p}",
            provision_id=f"gdpr:art_83:{p}",
            act="gdpr",
            unit_type="paragraph",
            language="de",
            celex="02016R0679-20160504",
            source_act="02016R0679-20160504",
            version_date="2016-05-04",
            article="83",
            article_title="Allgemeine Bedingungen für die Verhängung von Geldbußen",
            paragraph=str(p),
            eurlex_url="https://eur-lex.europa.eu/mock#art_83",
            citation_label=f"Art. 83 Abs. {p} DSGVO",
            text=f"Absatz {p} Bußgeldrahmen.",
        )
        for p in (4, 5, 6)
    ]
    client = QdrantClient(":memory:")
    index_structural_chunks(client, chunks, embedder=None, collection_name=STRUCTURAL_COLLECTION)

    seed_hits = retrieve(
        client,
        "Absatz 5 Bußgeldrahmen",
        mode="keyword",
        top_k=1,
        use_citation_lookup=False,
        preferred_lang="de",
    )
    assert seed_hits[0].chunk_id == "de:gdpr:art_83:5"
    neighbors = _expand_adjacent_paragraphs(client, STRUCTURAL_COLLECTION, seed_hits)
    neighbor_ids = {n.chunk_id for n in neighbors}
    assert neighbor_ids == {"de:gdpr:art_83:4", "de:gdpr:art_83:6"}


def test_http_embedders_normalize_vectors_via_mock_transport() -> None:
    """OllamaEmbedder and OpenAICompatibleEmbedder work with zero PyTorch dependencies."""
    import httpx
    import pytest

    from eu_reg_assistant.retrieval.embedder import OllamaEmbedder, OpenAICompatibleEmbedder

    ollama_transport = httpx.MockTransport(
        lambda req: httpx.Response(200, json={"embeddings": [[3.0, 4.0]]})
    )
    ollama = OllamaEmbedder(transport=ollama_transport)
    try:
        vecs = ollama.encode(["hello"])
        assert vecs[0] == pytest.approx([0.6, 0.8])
    finally:
        ollama.close()

    openai_transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 5.0]},
                    {"index": 0, "embedding": [3.0, 4.0]},
                ]
            },
        )
    )
    openai = OpenAICompatibleEmbedder(api_key="test-key", transport=openai_transport)
    try:
        vecs_oai = openai.encode(["first", "second"])
        assert vecs_oai[0] == pytest.approx([0.6, 0.8])
        assert vecs_oai[1] == pytest.approx([0.0, 1.0])
    finally:
        openai.close()
