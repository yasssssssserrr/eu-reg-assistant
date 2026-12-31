"""Qdrant indexing and hybrid retrieval with direct citation metadata lookup."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Condition,
    Distance,
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchAny,
    MatchValue,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    Prefetch,
    SparseVectorParams,
    VectorParams,
)

from eu_reg_assistant.ingest.cellar import AI_ACT_AMENDING_CELEX
from eu_reg_assistant.ingest.models import BaselineChunk, LegalChunk
from eu_reg_assistant.retrieval.citations import LegalReference, extract_references
from eu_reg_assistant.retrieval.embedder import (
    BGE_M3_DIM,
    CrossEncoderReranker,
    DenseEmbedder,
    EmbedderProtocol,
)
from eu_reg_assistant.retrieval.sparse import encode_sparse

STRUCTURAL_COLLECTION = "eu_reg_structural"
BASELINE_COLLECTION = "eu_reg_fixed_baseline"
POINT_ID_NAMESPACE = uuid.UUID("7f3b98e1-52df-47e4-989a-2c5d3a7f9042")

RetrievalMode = Literal["keyword", "dense", "hybrid", "hybrid_rerank"]


class RetrievedChunk(BaseModel):
    """Unified retrieval result returned across structural and baseline collections."""

    chunk_id: str
    provision_ids: list[str]
    score: float
    source: Literal["metadata_lookup", "search", "rerank"]
    act: str
    language: str
    citation_label: str
    eurlex_url: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


def _chunk_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(POINT_ID_NAMESPACE, chunk_id))


def _structural_search_text(chunk: LegalChunk) -> str:
    """Compose rich text for embedding/sparse indexing including title and hierarchy."""
    header_parts = [chunk.citation_label]
    if chunk.article_title:
        header_parts.append(chunk.article_title)
    if chunk.annex_title:
        header_parts.append(chunk.annex_title)
    if chunk.annex_section:
        header_parts.append(chunk.annex_section)
    header = " | ".join(header_parts)
    return f"{header}\n{chunk.text}"


def create_hybrid_collection(
    client: QdrantClient,
    collection_name: str,
    *,
    dense_dim: int = BGE_M3_DIM,
    include_dense: bool = True,
    structural_indexes: bool = True,
    recreate: bool = True,
) -> None:
    """Create a Qdrant collection configured for dense + IDF-weighted sparse search."""
    if recreate and client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    vectors_config: dict[str, VectorParams] = (
        {"dense": VectorParams(size=dense_dim, distance=Distance.COSINE)} if include_dense else {}
    )
    client.create_collection(
        collection_name=collection_name,
        vectors_config=vectors_config,
        sparse_vectors_config={"sparse": SparseVectorParams(modifier=Modifier.IDF)},
    )

    if not structural_indexes:
        return

    for field_name in (
        "provision_id",
        "act",
        "language",
        "unit_type",
        "article",
        "paragraph",
        "annex",
        "annex_point",
        "source_act",
    ):
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=PayloadSchemaType.KEYWORD,
        )
    client.create_payload_index(
        collection_name=collection_name,
        field_name="recital",
        field_schema=PayloadSchemaType.INTEGER,
    )


def _upsert_batches(
    client: QdrantClient,
    collection_name: str,
    items: list[tuple[str, str, dict[str, Any]]],
    *,
    embedder: DenseEmbedder | None,
    batch_size: int,
) -> int:
    """Encode dense + sparse vectors in batches and upsert (chunk_id, text, payload) tuples."""
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        texts = [text for _, text, _ in batch]
        dense_vecs = embedder.encode(texts, batch_size=32) if embedder is not None else None

        points: list[PointStruct] = []
        for idx, (chunk_id, text, payload) in enumerate(batch):
            vec: dict[str, Any] = {"sparse": encode_sparse(text)}
            if dense_vecs is not None:
                vec["dense"] = dense_vecs[idx]
            points.append(PointStruct(id=_chunk_uuid(chunk_id), vector=vec, payload=payload))
        client.upsert(collection_name=collection_name, points=points, wait=True)
    return len(items)


def index_structural_chunks(
    client: QdrantClient,
    chunks: list[LegalChunk],
    *,
    embedder: DenseEmbedder | None = None,
    collection_name: str = STRUCTURAL_COLLECTION,
    batch_size: int = 64,
    recreate: bool = True,
) -> int:
    """Index structural legal chunks into Qdrant (sparse always, dense when embedder provided)."""
    create_hybrid_collection(
        client,
        collection_name,
        include_dense=embedder is not None,
        structural_indexes=True,
        recreate=recreate,
    )
    items = [
        (
            c.chunk_id,
            _structural_search_text(c),
            {**c.model_dump(), "provision_ids": [c.provision_id]},
        )
        for c in chunks
    ]
    return _upsert_batches(client, collection_name, items, embedder=embedder, batch_size=batch_size)


def index_baseline_chunks(
    client: QdrantClient,
    chunks: list[BaselineChunk],
    *,
    embedder: DenseEmbedder | None = None,
    collection_name: str = BASELINE_COLLECTION,
    batch_size: int = 64,
    recreate: bool = True,
) -> int:
    """Index fixed-size baseline chunks into Qdrant for chunking ablation."""
    create_hybrid_collection(
        client,
        collection_name,
        include_dense=embedder is not None,
        structural_indexes=False,
        recreate=recreate,
    )
    items = [
        (
            c.chunk_id,
            c.text,
            {
                **c.model_dump(),
                "provision_ids": list(c.covered_provision_ids),
                "citation_label": f"{c.act.upper()} ({c.language}) fixed#{c.chunk_index}",
            },
        )
        for c in chunks
    ]
    return _upsert_batches(client, collection_name, items, embedder=embedder, batch_size=batch_size)


def _payload_to_retrieved(
    payload: dict[str, Any],
    *,
    score: float,
    source: Literal["metadata_lookup", "search", "rerank"],
) -> RetrievedChunk:
    provs = payload.get("provision_ids") or (
        [payload["provision_id"]] if "provision_id" in payload else []
    )
    return RetrievedChunk(
        chunk_id=str(payload["chunk_id"]),
        provision_ids=[str(p) for p in provs],
        score=score,
        source=source,
        act=str(payload.get("act", "")),
        language=str(payload.get("language", "")),
        citation_label=str(payload.get("citation_label", "")),
        eurlex_url=str(payload.get("eurlex_url", "")),
        text=str(payload.get("text", "")),
        metadata={
            k: v
            for k, v in payload.items()
            if k not in ("text", "provision_ids", "chunk_id", "citation_label", "eurlex_url")
        },
    )


def _rerank_passage(chunk: RetrievedChunk) -> str:
    """Include article/annex titles with chunk text so the cross-encoder sees full context."""
    parts = [chunk.citation_label]
    for key in ("article_title", "annex_title", "annex_section"):
        val = chunk.metadata.get(key)
        if isinstance(val, str) and val:
            parts.append(val)
    return f"{' | '.join(parts)}\n{chunk.text}"


def _is_exact_reference(ref: LegalReference) -> bool:
    """True when reference pinpoints a specific paragraph, recital, or annex point."""
    if ref.unit_type == "recital" and ref.recital is not None:
        return True
    if ref.unit_type == "article" and ref.paragraph is not None:
        return True
    return ref.unit_type == "annex" and ref.annex_point is not None


def _lookup_reference(
    client: QdrantClient,
    collection_name: str,
    ref: LegalReference,
    preferred_lang: str | None = None,
    limit: int = 3,
) -> list[RetrievedChunk]:
    """Fetch exact legal provisions from Qdrant by structured metadata filters."""
    conditions: list[Condition] = []
    if ref.act is not None:
        conditions.append(FieldCondition(key="act", match=MatchValue(value=ref.act)))

    if ref.unit_type == "article" and ref.article is not None:
        conditions.append(FieldCondition(key="article", match=MatchValue(value=ref.article)))
        if ref.paragraph is not None:
            conditions.append(
                FieldCondition(key="paragraph", match=MatchValue(value=ref.paragraph))
            )
    elif ref.unit_type == "recital" and ref.recital is not None:
        conditions.append(FieldCondition(key="recital", match=MatchValue(value=ref.recital)))
        if ref.prefer_2026_1744:
            conditions.append(
                FieldCondition(key="source_act", match=MatchValue(value=AI_ACT_AMENDING_CELEX))
            )
    elif ref.unit_type == "annex" and ref.annex is not None:
        conditions.append(FieldCondition(key="annex", match=MatchValue(value=ref.annex)))
        if ref.annex_point is not None:
            conditions.append(
                FieldCondition(key="annex_point", match=MatchValue(value=ref.annex_point))
            )

    if preferred_lang in ("en", "de"):
        conditions.append(FieldCondition(key="language", match=MatchValue(value=preferred_lang)))

    records, _ = client.scroll(
        collection_name=collection_name,
        scroll_filter=Filter(must=conditions),
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )

    results: list[RetrievedChunk] = []
    for rec in records:
        if rec.payload:
            results.append(
                _payload_to_retrieved(dict(rec.payload), score=100.0, source="metadata_lookup")
            )
    return results


def _cap_recitals(
    hits: list[RetrievedChunk],
    *,
    top_k: int,
    max_recitals: int = 2,
) -> list[RetrievedChunk]:
    """Prioritize binding provisions (articles/annexes) over non-binding recitals in top_k.

    Explicit recital queries (e.g. 'Recital 44') are still pinned at rank #1 via exact_hits
    after reranking, while up to `max_recitals` high-scoring recitals remain as trailing context.
    """
    binding = [h for h in hits if h.metadata.get("unit_type") != "recital"]
    recitals = [h for h in hits if h.metadata.get("unit_type") == "recital"]
    if not binding or not recitals:
        return hits

    kept_recitals = recitals[:max_recitals]
    binding_slots = max(1, top_k - len(kept_recitals))
    head = binding[:binding_slots] + kept_recitals
    tail = binding[binding_slots:] + recitals[max_recitals:]
    return (head + tail)[: max(top_k, len(hits))]


def _expand_adjacent_paragraphs(
    client: QdrantClient,
    collection_name: str,
    candidates: list[RetrievedChunk],
    *,
    max_seed_articles: int = 2,
) -> list[RetrievedChunk]:
    """Fetch +/-1 sibling paragraphs of top-ranked binding articles in one Qdrant scroll."""
    existing_ids = {c.chunk_id for c in candidates}
    target_chunk_ids: list[str] = []
    seen_articles: set[tuple[str, str, str]] = set()
    seed_score = 0.0

    for hit in candidates[:12]:
        if hit.metadata.get("unit_type") != "paragraph":
            continue
        article = str(hit.metadata.get("article") or "")
        para_raw = str(hit.metadata.get("paragraph") or "")
        if not article or not para_raw.isdigit():
            continue

        key = (hit.act, article, hit.language)
        if key in seen_articles:
            continue
        seen_articles.add(key)
        seed_score = max(seed_score, hit.score * 0.9)

        para_num = int(para_raw)
        for neighbor in (para_num - 1, para_num + 1):
            if neighbor < 1:
                continue
            neighbor_cid = f"{hit.language}:{hit.act}:art_{article}:{neighbor}"
            if neighbor_cid not in existing_ids and neighbor_cid not in target_chunk_ids:
                target_chunk_ids.append(neighbor_cid)

        if len(seen_articles) >= max_seed_articles:
            break

    if not target_chunk_ids:
        return []

    records, _ = client.scroll(
        collection_name=collection_name,
        scroll_filter=Filter(
            must=[FieldCondition(key="chunk_id", match=MatchAny(any=target_chunk_ids))]
        ),
        limit=len(target_chunk_ids),
        with_payload=True,
        with_vectors=False,
    )
    expanded: list[RetrievedChunk] = []
    for rec in records:
        if rec.payload:
            chunk = _payload_to_retrieved(dict(rec.payload), score=seed_score, source="search")
            if chunk.chunk_id not in existing_ids:
                existing_ids.add(chunk.chunk_id)
                expanded.append(chunk)
    return expanded


def retrieve(
    client: QdrantClient,
    query: str,
    *,
    mode: RetrievalMode = "hybrid_rerank",
    collection_name: str = STRUCTURAL_COLLECTION,
    top_k: int = 10,
    prefetch_k: int = 40,
    rerank_k: int = 20,
    embedder: EmbedderProtocol | None = None,
    reranker: CrossEncoderReranker | None = None,
    use_citation_lookup: bool = True,
    preferred_lang: str | None = None,
    deduplicate_provisions: bool = True,
) -> list[RetrievedChunk]:
    """Run retrieval in one of the supported modes with optional direct citation lookup."""
    exact_hits: list[RetrievedChunk] = []
    broad_hits: list[RetrievedChunk] = []
    if use_citation_lookup and collection_name == STRUCTURAL_COLLECTION:
        for ref in extract_references(query):
            is_exact = _is_exact_reference(ref)
            # Skip broad-reference DB scrolls in non-rerank modes where broad_hits are unused
            if not is_exact and mode != "hybrid_rerank" and ref.unit_type != "article":
                continue
            found = _lookup_reference(
                client,
                collection_name,
                ref,
                preferred_lang=preferred_lang,
                limit=2 if is_exact else 3,
            )
            # Hard-pin only exact leaf references (or single-chunk articles like Art. 113)
            if is_exact or len(found) == 1:
                exact_hits.extend(found)
            elif mode == "hybrid_rerank":
                broad_hits.extend(found)

    # Fetch extra candidates when deduplicating EN/DE duplicate provisions
    fetch_limit = max(top_k * 3, rerank_k * 2 if mode == "hybrid_rerank" else top_k * 2)

    if mode == "keyword":
        response = client.query_points(
            collection_name=collection_name,
            query=encode_sparse(query),
            using="sparse",
            limit=fetch_limit,
            with_payload=True,
        )
    elif mode == "dense":
        if embedder is None:
            raise ValueError("embedder is required for dense retrieval")
        q_vec = embedder.encode([query])[0]
        response = client.query_points(
            collection_name=collection_name,
            query=q_vec,
            using="dense",
            limit=fetch_limit,
            with_payload=True,
        )
    else:
        if embedder is None:
            raise ValueError("embedder is required for hybrid retrieval")
        q_vec = embedder.encode([query])[0]
        q_sparse = encode_sparse(query)
        response = client.query_points(
            collection_name=collection_name,
            prefetch=[
                Prefetch(query=q_vec, using="dense", limit=prefetch_k),
                Prefetch(query=q_sparse, using="sparse", limit=prefetch_k),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=fetch_limit,
            with_payload=True,
        )

    candidates: list[RetrievedChunk] = [
        _payload_to_retrieved(dict(pt.payload), score=float(pt.score), source="search")
        for pt in response.points
        if pt.payload is not None
    ]

    # Deduplicate EN/DE twin copies of the same structural provision before reranking so
    # both languages don't consume two slots for the same article/paragraph.
    if deduplicate_provisions and collection_name == STRUCTURAL_COLLECTION:
        candidates = _dedupe_by_provision(candidates, preferred_lang=preferred_lang)

    if mode == "hybrid_rerank":
        if reranker is None:
            raise ValueError("reranker is required for hybrid_rerank retrieval")
        # Include broad reference hits and +/-1 sibling paragraphs in the rerank pool
        # (never blindly pinned ahead of search — the cross-encoder scores every candidate).
        neighbor_hits = (
            _expand_adjacent_paragraphs(client, collection_name, candidates)
            if collection_name == STRUCTURAL_COLLECTION
            else []
        )
        pool = (
            _dedupe_by_provision(
                candidates[:rerank_k] + broad_hits + neighbor_hits,
                preferred_lang=preferred_lang,
            )
            if collection_name == STRUCTURAL_COLLECTION
            else candidates[:rerank_k]
        )
        passages = [_rerank_passage(c) for c in pool]
        scores = reranker.score(query, passages)
        reranked = [
            c.model_copy(update={"score": s, "source": "rerank"})
            for c, s in zip(pool, scores, strict=True)
        ]
        reranked.sort(key=lambda c: c.score, reverse=True)
        # Prevent narrative recitals from crowding out binding statutory articles/annexes
        if collection_name == STRUCTURAL_COLLECTION:
            reranked = _cap_recitals(reranked, top_k=top_k, max_recitals=2)
        candidates = reranked

    # Merge exact leaf metadata lookup hits ahead of search/reranked results without duplicates.
    # Cap hard-pinned exact hits to 3 so multi-citation queries don't evict contextual provisions.
    merged: list[RetrievedChunk] = []
    seen_chunks: set[str] = set()
    seen_provs: set[str] = set()

    for hit in exact_hits[:3] + candidates + exact_hits[3:]:
        if hit.chunk_id in seen_chunks:
            continue
        if (
            deduplicate_provisions
            and collection_name == STRUCTURAL_COLLECTION
            and hit.provision_ids
            and hit.provision_ids[0] in seen_provs
        ):
            continue
        seen_chunks.add(hit.chunk_id)
        if hit.provision_ids:
            seen_provs.add(hit.provision_ids[0])
        merged.append(hit)
        if len(merged) >= top_k:
            break

    return merged


def _dedupe_by_provision(
    hits: list[RetrievedChunk],
    *,
    preferred_lang: str | None = None,
) -> list[RetrievedChunk]:
    """Keep the highest-scoring chunk per provision_id, preferring query language on close ties."""
    best: dict[str, RetrievedChunk] = {}
    order: list[str] = []
    for hit in hits:
        if not hit.provision_ids:
            continue
        pid = hit.provision_ids[0]
        if pid not in best:
            best[pid] = hit
            order.append(pid)
        elif (
            preferred_lang
            and hit.language == preferred_lang
            and best[pid].language != preferred_lang
        ):
            # Swap in the preferred-language copy while keeping the higher relevance score
            best[pid] = hit.model_copy(update={"score": max(hit.score, best[pid].score)})
    return [best[pid] for pid in order]


def load_structural_chunks(path: Path) -> list[LegalChunk]:
    """Load structural LegalChunk records from JSONL."""
    return [
        LegalChunk.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_baseline_chunks(path: Path) -> list[BaselineChunk]:
    """Load BaselineChunk records from JSONL."""
    return [
        BaselineChunk.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def make_qdrant_client(
    qdrant_url: str | None = "http://localhost:6333",
    qdrant_path: Path | None = None,
    qdrant_api_key: str | None = None,
) -> QdrantClient:
    """Create a QdrantClient connected to Docker/remote URL or local embedded disk storage."""
    if qdrant_path is not None:
        qdrant_path.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(qdrant_path))
    return QdrantClient(
        url=qdrant_url or "http://localhost:6333",
        api_key=qdrant_api_key or None,
        timeout=60,
    )


def build_all_indexes(
    repo_root: Path,
    qdrant_url: str | None = "http://localhost:6333",
    *,
    qdrant_path: Path | None = None,
    qdrant_api_key: str | None = None,
    include_dense: bool = True,
) -> dict[str, int]:
    """Index both structural and fixed-size baseline collections into Qdrant."""
    client = make_qdrant_client(
        qdrant_url=qdrant_url,
        qdrant_path=qdrant_path,
        qdrant_api_key=qdrant_api_key,
    )
    try:
        embedder = DenseEmbedder() if include_dense else None

        structural = load_structural_chunks(
            repo_root / "data" / "processed" / "chunks_structural.jsonl"
        )
        baseline = load_baseline_chunks(
            repo_root / "data" / "processed" / "chunks_fixed_baseline.jsonl"
        )

        n_struct = index_structural_chunks(client, structural, embedder=embedder)
        n_base = index_baseline_chunks(client, baseline, embedder=embedder)
        return {
            STRUCTURAL_COLLECTION: n_struct,
            BASELINE_COLLECTION: n_base,
        }
    finally:
        client.close()


if __name__ == "__main__":
    import argparse
    import os

    ap = argparse.ArgumentParser(description="Index structural and baseline chunks into Qdrant.")
    ap.add_argument("--qdrant-url", default="http://localhost:6333")
    ap.add_argument("--qdrant-path", type=Path, default=None)
    ap.add_argument("--qdrant-api-key", default=None)
    ap.add_argument("--sparse-only", action="store_true")
    cli_args = ap.parse_args()
    counts = build_all_indexes(
        Path.cwd(),
        qdrant_url=cli_args.qdrant_url,
        qdrant_path=cli_args.qdrant_path,
        qdrant_api_key=cli_args.qdrant_api_key or os.getenv("QDRANT_API_KEY"),
        include_dense=not cli_args.sparse_only,
    )
    print(json.dumps(counts, indent=2))
