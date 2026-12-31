"""Standard IR retrieval metrics (recall@k, MRR, nDCG@10) and latency percentiles."""

from __future__ import annotations

import math
from collections.abc import Sequence


def recall_at_k(
    retrieved_provision_lists: Sequence[Sequence[str]],
    gold_provisions: Sequence[str],
    k: int,
) -> float:
    """Fraction of gold provisions appearing anywhere in the top-k retrieved chunks."""
    gold = set(gold_provisions)
    if not gold:
        return 0.0
    found: set[str] = set()
    for provs in retrieved_provision_lists[:k]:
        found.update(provs)
    return len(gold & found) / len(gold)


def reciprocal_rank(
    retrieved_provision_lists: Sequence[Sequence[str]],
    gold_provisions: Sequence[str],
    k: int = 10,
) -> float:
    """Reciprocal rank (1/rank) of the first chunk containing any gold provision, up to k."""
    gold = set(gold_provisions)
    if not gold:
        return 0.0
    for rank, provs in enumerate(retrieved_provision_lists[:k], start=1):
        if gold.intersection(provs):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_provision_lists: Sequence[Sequence[str]],
    gold_provisions: Sequence[str],
    k: int = 10,
) -> float:
    """Binary nDCG@k crediting each gold provision at most once (fair for overlapping baselines)."""
    gold = set(gold_provisions)
    if not gold:
        return 0.0

    seen_gold: set[str] = set()
    dcg = 0.0
    for rank, provs in enumerate(retrieved_provision_lists[:k], start=1):
        new_hits = (set(provs) & gold) - seen_gold
        if new_hits:
            # Cap per-rank gain at 1.0 while marking newly covered gold items as seen
            dcg += 1.0 / math.log2(rank + 1)
            seen_gold.update(new_hits)

    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def percentile(values: Sequence[float], p: float) -> float:
    """Compute nearest-rank percentile p in [0, 100] from a non-empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((p / 100.0) * len(ordered)) - 1))
    return ordered[idx]
