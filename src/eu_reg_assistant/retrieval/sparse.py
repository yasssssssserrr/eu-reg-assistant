"""Deterministic multilingual sparse vectorizer for Qdrant (Modifier.IDF) and offline BM25."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from qdrant_client.models import SparseVector

# Unicode word tokens preserving German umlauts/ß and alphanumeric provision tokens (e.g. 4a, 75d)
TOKEN_RE = re.compile(r"[0-9a-zA-ZäöüÄÖÜß]+")
HASH_BUCKETS = 2**31 - 1  # Fits unsigned 32-bit Qdrant sparse index


def tokenize(text: str) -> list[str]:
    """Lowercase Unicode word tokenization suitable for EN and DE legal text."""
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text)]


def _token_to_index(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") & HASH_BUCKETS


def encode_sparse(text: str) -> SparseVector:
    """Encode text into a Qdrant SparseVector with sublinear TF weights (for Modifier.IDF)."""
    tokens = tokenize(text)
    if not tokens:
        return SparseVector(indices=[], values=[])

    counts = Counter(tokens)
    by_idx: dict[int, float] = {}
    for tok, tf in counts.items():
        idx = _token_to_index(tok)
        weight = 1.0 + math.log(tf)
        by_idx[idx] = by_idx.get(idx, 0.0) + weight

    sorted_items = sorted(by_idx.items())
    return SparseVector(
        indices=[i for i, _ in sorted_items],
        values=[v for _, v in sorted_items],
    )
