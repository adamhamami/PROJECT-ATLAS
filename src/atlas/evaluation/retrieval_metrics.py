"""Deterministic retrieval metrics for frozen qrels and result rankings."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class QueryMetrics:
    query_id: str
    answerable: bool
    hit_at_k: float
    reciprocal_rank_at_k: float
    precision_at_k: float
    recall_at_k: float
    ndcg_at_k: float


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    k: int
    query_count: int
    answerable_count: int
    hit_at_k: float
    mrr_at_k: float
    precision_at_k: float
    recall_at_k: float
    ndcg_at_k: float
    per_query: tuple[QueryMetrics, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "k": self.k,
            "query_count": self.query_count,
            "answerable_count": self.answerable_count,
            "hit_at_k": self.hit_at_k,
            "mrr_at_k": self.mrr_at_k,
            "precision_at_k": self.precision_at_k,
            "recall_at_k": self.recall_at_k,
            "ndcg_at_k": self.ndcg_at_k,
            "per_query": [asdict(item) for item in self.per_query],
        }


def _query_metrics(query_id: str, relevant: set[str], retrieved: list[str], k: int) -> QueryMetrics:
    ranked = retrieved[:k]
    answerable = bool(relevant)
    relevant_ranks = [index for index, item in enumerate(ranked, 1) if item in relevant]
    hit = 1.0 if relevant_ranks else 0.0
    reciprocal_rank = 1.0 / relevant_ranks[0] if relevant_ranks else 0.0
    precision = len(set(ranked) & relevant) / k
    recall = len(set(ranked) & relevant) / len(relevant) if relevant else 0.0
    dcg = sum(1.0 / math.log2(rank + 1) for rank in relevant_ranks)
    ideal_count = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    ndcg = dcg / idcg if idcg else 0.0
    return QueryMetrics(query_id, answerable, hit, reciprocal_rank, precision, recall, ndcg)


def evaluate_retrieval(
    qrels: dict[str, Iterable[str]],
    rankings: dict[str, list[str]],
    k: int = 7,
) -> RetrievalMetrics:
    if k < 1:
        raise ValueError("k must be positive")
    if set(qrels) != set(rankings):
        missing_rankings = sorted(set(qrels) - set(rankings))
        extra_rankings = sorted(set(rankings) - set(qrels))
        raise ValueError(
            f"Query ID mismatch; missing rankings={missing_rankings}, "
            f"extra rankings={extra_rankings}"
        )
    rows = tuple(
        _query_metrics(
            query_id, set(map(str, qrels[query_id])), list(map(str, rankings[query_id])), k
        )
        for query_id in sorted(qrels)
    )
    answerable = [row for row in rows if row.answerable]
    denominator = len(answerable) or 1
    return RetrievalMetrics(
        k=k,
        query_count=len(rows),
        answerable_count=len(answerable),
        hit_at_k=sum(row.hit_at_k for row in answerable) / denominator,
        mrr_at_k=sum(row.reciprocal_rank_at_k for row in answerable) / denominator,
        precision_at_k=sum(row.precision_at_k for row in answerable) / denominator,
        recall_at_k=sum(row.recall_at_k for row in answerable) / denominator,
        ndcg_at_k=sum(row.ndcg_at_k for row in answerable) / denominator,
        per_query=rows,
    )
