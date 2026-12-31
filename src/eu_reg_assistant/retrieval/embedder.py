"""Multilingual dense embedder (BAAI/bge-m3) and cross-encoder reranker."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Protocol

import httpx

if TYPE_CHECKING:
    from eu_reg_assistant.config import Settings

DEFAULT_EMBED_MODEL = "BAAI/bge-m3"
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
BGE_M3_DIM = 1024


class EmbedderProtocol(Protocol):
    """Minimal dense-embedding interface shared by local PyTorch and HTTP backends."""

    def encode(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Encode input texts into L2-normalized dense float vectors."""
        ...


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 0.0:
        return vec
    return [x / norm for x in vec]


def _resolve_device(requested: str | None = None) -> str:
    if requested:
        return requested
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class DenseEmbedder:
    """Lazy wrapper around SentenceTransformer for multilingual dense embeddings."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBED_MODEL,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = _resolve_device(device)
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            model_kwargs: dict[str, Any] = {}
            if self.device == "cuda":
                model_kwargs["torch_dtype"] = torch.float16
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
                model_kwargs=model_kwargs,
            )
        return self._model

    def encode(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Encode texts into L2-normalized float vectors."""
        if not texts:
            return []
        model = self._load()
        vecs = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        result: list[list[float]] = vecs.tolist()
        return result


class OllamaEmbedder:
    """Zero-PyTorch dense embedder backed by Ollama's `/api/embed` endpoint (e.g., `bge-m3`)."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "bge-m3",
        timeout_seconds: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._client = httpx.Client(timeout=timeout_seconds, transport=transport)

    def close(self) -> None:
        self._client.close()

    def encode(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self._client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": batch},
            )
            resp.raise_for_status()
            data = resp.json()
            for raw_vec in data["embeddings"]:
                vectors.append(_l2_normalize([float(v) for v in raw_vec]))
        return vectors


class OpenAICompatibleEmbedder:
    """Zero-PyTorch dense embedder for OpenAI-compatible `/embeddings` endpoints."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = DEFAULT_EMBED_MODEL,
        timeout_seconds: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAICompatibleEmbedder.")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._client = httpx.Client(
            timeout=timeout_seconds,
            headers={"Authorization": f"Bearer {api_key}"},
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def encode(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self._client.post(
                f"{self.base_url}/embeddings",
                json={"model": self.model, "input": batch},
            )
            resp.raise_for_status()
            rows = sorted(resp.json()["data"], key=lambda r: int(r["index"]))
            for row in rows:
                vectors.append(_l2_normalize([float(v) for v in row["embedding"]]))
        return vectors


def build_embedder(settings: Settings) -> EmbedderProtocol:
    """Construct the configured dense embedder (local PyTorch, Ollama HTTP, or OpenAI HTTP)."""
    if settings.embedding_provider == "local":
        return DenseEmbedder(model_name=settings.embedding_model)
    if settings.embedding_provider == "ollama":
        return OllamaEmbedder(
            base_url=settings.ollama_base_url,
            model=settings.ollama_embed_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if settings.embedding_provider == "openai":
        return OpenAICompatibleEmbedder(
            api_key=settings.openai_api_key or "",
            base_url=settings.openai_base_url,
            model=settings.embedding_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider}")


class CrossEncoderReranker:
    """Lazy wrapper around SentenceTransformers CrossEncoder for multilingual reranking."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANK_MODEL,
        device: str | None = None,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.device = _resolve_device(device)
        self.max_length = max_length
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder

            model_kwargs: dict[str, Any] = {}
            if self.device == "cuda":
                model_kwargs["torch_dtype"] = torch.float16
            self._model = CrossEncoder(
                self.model_name,
                device=self.device,
                max_length=self.max_length,
                model_kwargs=model_kwargs,
            )
        return self._model

    def score(self, query: str, passages: list[str], batch_size: int = 16) -> list[float]:
        """Score (query, passage) pairs; higher is more relevant."""
        if not passages:
            return []
        model = self._load()
        pairs = [(query, p) for p in passages]
        scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        return [float(s) for s in scores]
