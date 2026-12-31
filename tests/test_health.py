"""Phase 0 tests for configuration, /health endpoint, and live Qdrant connectivity."""

import pytest
from fastapi.testclient import TestClient

from eu_reg_assistant import __version__
from eu_reg_assistant.api import check_qdrant_ready, create_app
from eu_reg_assistant.config import Settings


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings load safe local defaults without requiring a .env file."""
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("APP_ENV", raising=False)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.app_env == "development"
    assert settings.qdrant_url == "http://localhost:6333"


def test_health_ok_when_qdrant_ready() -> None:
    """GET /health returns 200 when Qdrant readiness probe succeeds."""
    client = TestClient(create_app(qdrant_probe=lambda _: True))
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "version": __version__,
        "qdrant": "ok",
    }


def test_health_degraded_when_qdrant_unreachable() -> None:
    """GET /health returns 503 when Qdrant is unreachable."""
    client = TestClient(create_app(qdrant_probe=lambda _: False))
    resp = client.get("/health")
    assert resp.status_code == 503
    assert resp.json() == {
        "status": "degraded",
        "version": __version__,
        "qdrant": "unreachable",
    }


@pytest.mark.integration
def test_qdrant_live_ready() -> None:
    """Live Qdrant service responds healthy to both direct probe and /health."""
    settings = Settings()
    assert check_qdrant_ready(settings) is True
    client = TestClient(create_app())
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["qdrant"] == "ok"
