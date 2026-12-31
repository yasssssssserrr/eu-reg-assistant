"""FastAPI application serving /health, /ask, and /provision/{provision_id}."""

import contextlib
import ipaddress
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import httpx
from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, Field
from qdrant_client.models import Condition, FieldCondition, Filter, MatchValue

from eu_reg_assistant import __version__
from eu_reg_assistant.config import Settings, get_settings
from eu_reg_assistant.generation.schemas import AnswerLanguage, CitationSource, VerifiedAnswer
from eu_reg_assistant.guardrails import DailySpendTracker, SlidingWindowRateLimiter
from eu_reg_assistant.pipeline import RAGPipeline, build_default_pipeline
from eu_reg_assistant.retrieval.qdrant_store import STRUCTURAL_COLLECTION


class HealthResponse(BaseModel):
    """Health check payload."""

    status: Literal["ok", "degraded"]
    version: str
    qdrant: Literal["ok", "unreachable"]


class AskRequest(BaseModel):
    """Input payload for POST /ask."""

    question: str = Field(min_length=1, description="User question in English or German.")
    language: AnswerLanguage | None = Field(
        default=None,
        description="Optional forced answer language ('en' or 'de'); auto-detected when omitted.",
    )


class ProvisionResponse(BaseModel):
    """Direct lookup response for GET /provision/{provision_id}."""

    provision_id: str
    sources: list[CitationSource]


def check_qdrant_ready(settings: Settings) -> bool:
    """Return True when Qdrant (indexed local collection or HTTP /readyz) is ready."""
    if settings.qdrant_path:
        return (
            Path(settings.qdrant_path) / "collection" / STRUCTURAL_COLLECTION / "storage.sqlite"
        ).exists()
    headers: dict[str, str] = {}
    if settings.qdrant_api_key:
        headers["api-key"] = settings.qdrant_api_key
    try:
        resp = httpx.get(
            f"{settings.qdrant_url.rstrip('/')}/readyz",
            headers=headers,
            timeout=settings.qdrant_timeout_seconds,
        )
        return resp.status_code == status.HTTP_200_OK
    except httpx.HTTPError:
        return False


def _is_trusted_proxy(
    peer: str,
    literals: frozenset[str],
    networks: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...],
) -> bool:
    if peer in literals:
        return True
    if not networks:
        return False
    try:
        addr = ipaddress.ip_address(peer)
    except ValueError:
        return False
    return any(addr in net for net in networks)


def _client_key(
    request: Request,
    trusted_literals: frozenset[str],
    trusted_networks: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...],
) -> str:
    """Resolve rate-limit key; trust rightmost proxy IP or session header only from trusted hops."""
    peer = request.client.host if request.client else "unknown"
    if _is_trusted_proxy(peer, trusted_literals, trusted_networks):
        forwarded_parts = [
            p.strip() for p in request.headers.get("x-forwarded-for", "").split(",") if p.strip()
        ]
        if forwarded_parts:
            return forwarded_parts[-1]
        session_id = request.headers.get("x-client-session", "").strip()
        if session_id:
            return f"session:{session_id[:64]}"
    return peer


def create_app(
    *,
    qdrant_probe: Callable[[Settings], bool] = check_qdrant_ready,
    pipeline: RAGPipeline | None = None,
    settings_override: Settings | None = None,
    rate_limiter: SlidingWindowRateLimiter | None = None,
    spend_tracker: DailySpendTracker | None = None,
) -> FastAPI:
    """Create the FastAPI application with injectable pipeline and guardrails."""
    cfg = settings_override or get_settings()
    literal_list: list[str] = []
    network_list: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for entry in (ip.strip() for ip in cfg.trusted_proxy_ips.split(",") if ip.strip()):
        if "/" in entry:
            network_list.append(ipaddress.ip_network(entry, strict=False))
        else:
            literal_list.append(entry)
    trusted_literals = frozenset(literal_list)
    trusted_networks = tuple(network_list)
    owns_limiter = rate_limiter is None
    owns_tracker = spend_tracker is None
    limiter = rate_limiter or SlidingWindowRateLimiter(
        max_requests=cfg.rate_limit_requests,
        window_seconds=cfg.rate_limit_window_seconds,
        db_path=cfg.guardrails_db_path,
    )
    tracker = spend_tracker or DailySpendTracker(
        max_daily_usd=cfg.max_daily_usd_spend,
        db_path=cfg.guardrails_db_path,
    )

    state: dict[str, RAGPipeline | None] = {"pipeline": pipeline}
    owns_pipeline = pipeline is None
    pipeline_lock = threading.Lock()

    def _get_pipeline() -> RAGPipeline:
        current = state["pipeline"]
        if current is None:
            with pipeline_lock:
                current = state["pipeline"]
                if current is None:
                    current = build_default_pipeline(cfg)
                    state["pipeline"] = current
        return current

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        if owns_pipeline and state["pipeline"] is not None:
            state["pipeline"].close()
            state["pipeline"] = None
        if owns_limiter:
            limiter.close()
        if owns_tracker:
            tracker.close()

    app = FastAPI(
        title="EU Regulation Assistant",
        version=__version__,
        description=(
            "Grounded bilingual (EN/DE) Q&A for the EU AI Act "
            "(Reg. (EU) 2024/1689 as amended by Reg. (EU) 2026/1744) and GDPR."
        ),
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health(response: Response) -> HealthResponse:
        if qdrant_probe(cfg):
            return HealthResponse(status="ok", version=__version__, qdrant="ok")
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(status="degraded", version=__version__, qdrant="unreachable")

    @app.post("/ask", response_model=VerifiedAnswer)
    def ask(body: AskRequest, request: Request) -> VerifiedAnswer:
        cleaned = body.question.strip()
        if not cleaned:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Question must not be empty.",
            )
        if len(cleaned) > cfg.max_query_chars:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Question exceeds limit of {cfg.max_query_chars} characters.",
            )

        if not limiter.allow(_client_key(request, trusted_literals, trusted_networks)):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please retry later.",
            )

        rag = _get_pipeline()
        reservation = tracker.reserve(
            provider_name=rag.provider.provider_name,
            max_cost_usd=cfg.spend_reserve_usd,
        )
        if reservation is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Daily spending cap reached for paid LLM provider.",
            )

        reserved_day, reserved_usd = reservation
        actual_cost = 0.0
        try:
            verified, _ = rag.answer(cleaned, language=body.language)
            actual_cost = verified.estimated_cost_usd
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Upstream LLM backend is unavailable.",
            ) from exc
        finally:
            if reserved_usd > 0.0 or actual_cost > 0.0:
                tracker.reconcile(
                    day=reserved_day,
                    reserved_usd=reserved_usd,
                    actual_usd=actual_cost,
                )

        return verified

    @app.get("/provision/{provision_id}", response_model=ProvisionResponse)
    def get_provision(
        provision_id: str,
        request: Request,
        language: Annotated[AnswerLanguage | None, Query()] = None,
    ) -> ProvisionResponse:
        if not limiter.allow(_client_key(request, trusted_literals, trusted_networks)):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please retry later.",
            )
        rag = _get_pipeline()
        conditions: list[Condition] = [
            FieldCondition(key="provision_id", match=MatchValue(value=provision_id))
        ]
        if language is not None:
            conditions.append(FieldCondition(key="language", match=MatchValue(value=language)))

        with getattr(rag, "_qdrant_lock", None) or contextlib.nullcontext():
            records, _ = rag.qdrant_client.scroll(
                collection_name=STRUCTURAL_COLLECTION,
                scroll_filter=Filter(must=conditions),
                limit=4,
                with_payload=True,
                with_vectors=False,
            )
        sources: list[CitationSource] = []
        for rec in records:
            if not rec.payload:
                continue
            p = dict(rec.payload)
            sources.append(
                CitationSource(
                    chunk_id=str(p["chunk_id"]),
                    provision_id=str(p.get("provision_id", provision_id)),
                    citation_label=str(p.get("citation_label", "")),
                    eurlex_url=str(p.get("eurlex_url", "")),
                    source_act=str(p.get("source_act", "")),
                    version_date=str(p.get("version_date", "")),
                    language=str(p.get("language", "")),
                    excerpt=str(p.get("text", "")),
                )
            )
        if not sources:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Provision '{provision_id}' not found.",
            )
        return ProvisionResponse(provision_id=provision_id, sources=sources)

    return app


app = create_app()
