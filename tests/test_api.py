"""Phase 5 API tests: /ask, /provision, input length limit, rate limit, and spend cap."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from eu_reg_assistant.api import create_app
from eu_reg_assistant.config import Settings
from eu_reg_assistant.generation.providers import LLMResponse
from eu_reg_assistant.generation.schemas import RawClaim, RawGeneratedAnswer
from eu_reg_assistant.guardrails import DailySpendTracker, SlidingWindowRateLimiter
from eu_reg_assistant.ingest.models import LegalChunk
from eu_reg_assistant.pipeline import RAGPipeline
from eu_reg_assistant.retrieval.qdrant_store import STRUCTURAL_COLLECTION, index_structural_chunks


class _FakeProvider:
    def __init__(
        self,
        raw: RawGeneratedAnswer,
        *,
        provider_name: str = "ollama",
        cost_usd: float = 0.0,
    ) -> None:
        self._raw = raw
        self.provider_name = provider_name
        self.model_name = "fake-model"
        self._cost = cost_usd

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        temperature: float = 0.0,
    ) -> LLMResponse:
        return LLMResponse(
            content=self._raw.model_dump_json(),
            provider=self.provider_name,
            model=self.model_name,
            prompt_tokens=150,
            completion_tokens=40,
            estimated_cost_usd=self._cost,
            latency_ms=15.0,
        )

    def close(self) -> None:
        return None


def _build_test_pipeline(
    raw: RawGeneratedAnswer,
    *,
    provider_name: str = "ollama",
    cost_usd: float = 0.0,
) -> RAGPipeline:
    qdrant = QdrantClient(":memory:")
    chunks = [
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
            eurlex_url="https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:02024R1689-20260727#art_6",
            citation_label="Art. 6(2) AI Act",
            text="AI systems referred to in Annex III shall be considered to be high-risk.",
        ),
        LegalChunk(
            chunk_id="de:ai_act:art_6:2",
            provision_id="ai_act:art_6:2",
            act="ai_act",
            unit_type="paragraph",
            language="de",
            celex="02024R1689-20260727",
            source_act="02024R1689-20260727",
            version_date="2026-07-27",
            article="6",
            article_title="Einstufungsregeln für Hochrisiko-KI-Systeme",
            paragraph="2",
            eurlex_url="https://eur-lex.europa.eu/legal-content/DE/TXT/HTML/?uri=CELEX:02024R1689-20260727#art_6",
            citation_label="Art. 6 Abs. 2 KI-VO",
            text=(
                "Zusätzlich zu Absatz 1 gelten die in Anhang III genannten KI-Systeme "
                "als hochriskant."
            ),
        ),
    ]
    index_structural_chunks(qdrant, chunks, embedder=None, collection_name=STRUCTURAL_COLLECTION)
    return RAGPipeline(
        qdrant_client=qdrant,
        provider=_FakeProvider(raw, provider_name=provider_name, cost_usd=cost_usd),
        retrieval_mode="keyword",
        top_k=5,
    )


def test_ask_returns_verified_claims_sources_and_disclaimer() -> None:
    """POST /ask returns grounded claims, visible excerpts, EUR-Lex link, and disclaimer."""
    raw = RawGeneratedAnswer(
        answer_language="en",
        refused=False,
        claims=[
            RawClaim(
                statement="AI systems listed in Annex III are classified as high-risk.",
                chunk_ids=["en:ai_act:art_6:2"],
            )
        ],
    )
    pipeline = _build_test_pipeline(raw)
    client = TestClient(create_app(pipeline=pipeline))
    resp = client.post("/ask", json={"question": "What does Art. 6(2) AI Act say?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is False
    assert body["claims"][0]["chunk_ids"] == ["en:ai_act:art_6:2"]
    assert body["sources"][0]["eurlex_url"].endswith("#art_6")
    assert "Not legal advice" in body["disclaimer"]


def test_ask_enforces_input_length_and_empty_limits() -> None:
    """POST /ask rejects blank and overly long queries with HTTP 422."""
    raw = RawGeneratedAnswer(answer_language="en", refused=True, claims=[])
    cfg = Settings(_env_file=None, max_query_chars=25)  # type: ignore[call-arg]
    client = TestClient(create_app(pipeline=_build_test_pipeline(raw), settings_override=cfg))

    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={"question": "a" * 26}).status_code == 422


def test_ask_enforces_rate_limit_and_hard_spend_cap() -> None:
    """POST /ask returns 429 on rate limit breach and 503 when paid spend cap is reached."""
    raw = RawGeneratedAnswer(answer_language="en", refused=True, claims=[])
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)
    client = TestClient(create_app(pipeline=_build_test_pipeline(raw), rate_limiter=limiter))
    assert client.post("/ask", json={"question": "Art. 6(2) AI Act?"}).status_code == 200
    assert client.post("/ask", json={"question": "Art. 6(2) AI Act?"}).status_code == 200
    assert client.post("/ask", json={"question": "Art. 6(2) AI Act?"}).status_code == 429

    # Paid provider with $0.00 daily cap is blocked immediately with 503
    paid_pipeline = _build_test_pipeline(raw, provider_name="openai", cost_usd=0.01)
    zero_cap = DailySpendTracker(max_daily_usd=0.0)
    paid_client = TestClient(create_app(pipeline=paid_pipeline, spend_tracker=zero_cap))
    resp = paid_client.post("/ask", json={"question": "Art. 6(2) AI Act?"})
    assert resp.status_code == 503


def test_provision_lookup_endpoint() -> None:
    """GET /provision/{id} returns EN/DE provisions directly from Qdrant and 404 when missing."""
    raw = RawGeneratedAnswer(answer_language="en", refused=True, claims=[])
    client = TestClient(create_app(pipeline=_build_test_pipeline(raw)))

    r_all = client.get("/provision/ai_act:art_6:2")
    assert r_all.status_code == 200
    assert len(r_all.json()["sources"]) == 2

    r_de = client.get("/provision/ai_act:art_6:2", params={"language": "de"})
    assert r_de.status_code == 200
    assert [s["language"] for s in r_de.json()["sources"]] == ["de"]

    assert client.get("/provision/ai_act:art_999").status_code == 404


def test_guardrails_sqlite_wal_persists_across_restarts(tmp_path: Any) -> None:
    """SQLite WAL rate limiter and daily spend cap survive process restarts."""
    db_file = tmp_path / "guardrails.sqlite3"

    limiter_a = SlidingWindowRateLimiter(max_requests=2, window_seconds=60, db_path=db_file)
    assert limiter_a.allow("10.0.0.1", now=1000.0) is True
    assert limiter_a.allow("10.0.0.1", now=1010.0) is True

    # Simulate a second worker / restarted process sharing the same SQLite WAL database
    limiter_b = SlidingWindowRateLimiter(max_requests=2, window_seconds=60, db_path=db_file)
    assert limiter_b.allow("10.0.0.1", now=1020.0) is False
    # After the 60s window slides past 1000.0, a new request is allowed again
    assert limiter_b.allow("10.0.0.1", now=1065.0) is True

    tracker_a = DailySpendTracker(max_daily_usd=0.05, db_path=db_file)
    res_a = tracker_a.reserve(provider_name="openai", max_cost_usd=0.03)
    assert res_a is not None
    day_a, amt_a = res_a
    assert amt_a == 0.03

    tracker_b = DailySpendTracker(max_daily_usd=0.05, db_path=db_file)
    assert tracker_b.spent_today_usd == 0.03
    assert tracker_b.reserve(provider_name="openai", max_cost_usd=0.03) is None
    assert tracker_b.reconcile(day=day_a, reserved_usd=amt_a, actual_usd=0.05) == 0.05
    assert tracker_b.reserve(provider_name="openai", max_cost_usd=0.01) is None
    assert tracker_b.reserve(provider_name="ollama", max_cost_usd=0.01) == (day_a, 0.0)

    limiter_a.close()
    limiter_b.close()
    tracker_a.close()
    tracker_b.close()


def test_spend_tracker_atomic_reserve_and_reconcile() -> None:
    """Atomic reserve prevents burst overspend and reconciles on the exact reserved UTC day."""
    tracker = DailySpendTracker(max_daily_usd=0.05)
    try:
        res1 = tracker.reserve(provider_name="openai", max_cost_usd=0.03)
        assert res1 is not None
        day1, amt1 = res1
        assert amt1 == 0.03
        # Second concurrent 0.03 reservation would exceed 0.05 cap -> rejected
        assert tracker.reserve(provider_name="openai", max_cost_usd=0.03) is None
        # Reconciling releases unused budget on the exact reserved day
        assert tracker.reconcile(day=day1, reserved_usd=amt1, actual_usd=0.01) == 0.01
        res2 = tracker.reserve(provider_name="openai", max_cost_usd=0.03)
        assert res2 == (day1, 0.03)
        # Reconciling a prior UTC day leaves today's spend untouched
        assert tracker.reconcile(day="2020-01-01", reserved_usd=0.02, actual_usd=0.005) == 0.0
        assert tracker.spent_today_usd == 0.04
    finally:
        tracker.close()


def test_rate_limit_proxy_session_isolation_and_local_qdrant_health(tmp_path: Any) -> None:
    """Trusted proxy uses rightmost XFF/session; untrusted peers cannot spoof; /provision capped."""
    from eu_reg_assistant.api import _is_trusted_proxy, check_qdrant_ready

    raw = RawGeneratedAnswer(answer_language="en", refused=True, claims=[])

    # 1. Trusted proxy: rightmost X-Forwarded-For IP wins (spoofed leftmost IP ignored)
    limiter = SlidingWindowRateLimiter(max_requests=1, window_seconds=60)
    cfg = Settings(_env_file=None, trusted_proxy_ips="testclient")  # type: ignore[call-arg]
    client = TestClient(
        create_app(
            pipeline=_build_test_pipeline(raw),
            rate_limiter=limiter,
            settings_override=cfg,
        )
    )
    assert (
        client.post(
            "/ask",
            json={"question": "Art. 6(2) AI Act?"},
            headers={"X-Forwarded-For": "spoof-1, 203.0.113.9"},
        ).status_code
        == 200
    )
    # Rotating the leftmost spoofed IP still hits 429 because rightmost proxy IP is identical
    assert (
        client.post(
            "/ask",
            json={"question": "Art. 6(2) AI Act?"},
            headers={"X-Forwarded-For": "spoof-2, 203.0.113.9"},
        ).status_code
        == 429
    )
    # GET /provision is also rate-limited for the same IP
    assert (
        client.get(
            "/provision/ai_act:art_6:2",
            headers={"X-Forwarded-For": "spoof-3, 203.0.113.9"},
        ).status_code
        == 429
    )
    # Separate browser session via X-Client-Session gets its own bucket
    assert (
        client.post(
            "/ask", json={"question": "Art. 6(2) AI Act?"}, headers={"X-Client-Session": "s2"}
        ).status_code
        == 200
    )
    limiter.close()

    # 2. Untrusted peer cannot bypass rate limit by rotating X-Forwarded-For or X-Client-Session
    untrusted_limiter = SlidingWindowRateLimiter(max_requests=1, window_seconds=60)
    untrusted_cfg = Settings(_env_file=None, trusted_proxy_ips="127.0.0.1,::1")  # type: ignore[call-arg]
    untrusted_client = TestClient(
        create_app(
            pipeline=_build_test_pipeline(raw),
            rate_limiter=untrusted_limiter,
            settings_override=untrusted_cfg,
        )
    )
    assert (
        untrusted_client.post(
            "/ask",
            json={"question": "Art. 6(2) AI Act?"},
            headers={"X-Forwarded-For": "198.51.100.1", "X-Client-Session": "a"},
        ).status_code
        == 200
    )
    assert (
        untrusted_client.post(
            "/ask",
            json={"question": "Art. 6(2) AI Act?"},
            headers={"X-Forwarded-For": "198.51.100.2", "X-Client-Session": "b"},
        ).status_code
        == 429
    )
    untrusted_limiter.close()

    # 3. CIDR proxy trust helper matches Docker bridge subnets
    import ipaddress

    nets = (ipaddress.ip_network("172.16.0.0/12"),)
    assert _is_trusted_proxy("172.18.0.3", frozenset(), nets) is True
    assert _is_trusted_proxy("203.0.113.9", frozenset(), nets) is False

    # 4. Empty local Qdrant folder is NOT ready until the structural collection file exists
    empty_dir = tmp_path / "qdrant_empty"
    empty_dir.mkdir()
    q_cfg = Settings(_env_file=None, qdrant_path=str(empty_dir))  # type: ignore[call-arg]
    assert check_qdrant_ready(q_cfg) is False
    col_file = empty_dir / "collection" / STRUCTURAL_COLLECTION / "storage.sqlite"
    col_file.parent.mkdir(parents=True)
    col_file.write_bytes(b"")
    assert check_qdrant_ready(q_cfg) is True
