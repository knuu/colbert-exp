"""Retrieval metric calculation."""

import math
from collections import defaultdict

from ruri_colbert.domain import MetricsReport, MetricValue, QRel, RetrievalHit


def compute_metrics(
    *,
    run_id: str,
    dataset_variant: str,
    split: str,
    model_name: str,
    qrels: list[QRel],
    hits: list[RetrievalHit],
) -> MetricsReport:
    """Compute standard retrieval metrics from typed qrels and hits."""

    relevant_by_query: dict[str, dict[str, float]] = defaultdict(dict)
    for qrel in qrels:
        if qrel.score > 0:
            relevant_by_query[qrel.query_id][qrel.document_id] = qrel.score

    hits_by_query: dict[str, list[RetrievalHit]] = defaultdict(list)
    for hit in hits:
        hits_by_query[hit.query_id].append(hit)

    query_ids = sorted(relevant_by_query)
    metrics = [
        MetricValue(
            name="ndcg@10",
            value=_mean_ndcg(query_ids, relevant_by_query, hits_by_query, 10),
        ),
        MetricValue(
            name="mrr@10",
            value=_mean_mrr(query_ids, relevant_by_query, hits_by_query, 10),
        ),
        MetricValue(
            name="recall@10",
            value=_mean_recall(query_ids, relevant_by_query, hits_by_query, 10),
        ),
        MetricValue(
            name="recall@100",
            value=_mean_recall(query_ids, relevant_by_query, hits_by_query, 100),
        ),
        MetricValue(
            name="map",
            value=_mean_average_precision(query_ids, relevant_by_query, hits_by_query),
        ),
        MetricValue(
            name="hits@1",
            value=_mean_hits(query_ids, relevant_by_query, hits_by_query, 1),
        ),
        MetricValue(
            name="hits@10",
            value=_mean_hits(query_ids, relevant_by_query, hits_by_query, 10),
        ),
    ]
    return MetricsReport(
        run_id=run_id,
        dataset_variant=dataset_variant,
        split=split,
        model_name=model_name,
        metrics=metrics,
    )


def _ordered_hits(
    hits_by_query: dict[str, list[RetrievalHit]],
    query_id: str,
    k: int | None = None,
) -> list[RetrievalHit]:
    ordered = sorted(hits_by_query.get(query_id, ()), key=lambda hit: hit.rank)
    if k is None:
        return ordered
    return ordered[:k]


def _mean_hits(
    query_ids: list[str],
    relevant_by_query: dict[str, dict[str, float]],
    hits_by_query: dict[str, list[RetrievalHit]],
    k: int,
) -> float:
    if not query_ids:
        return 0.0
    total = 0.0
    for query_id in query_ids:
        relevant_ids = set(relevant_by_query[query_id])
        retrieved_ids = {hit.document_id for hit in _ordered_hits(hits_by_query, query_id, k)}
        total += float(bool(relevant_ids & retrieved_ids))
    return total / len(query_ids)


def _mean_recall(
    query_ids: list[str],
    relevant_by_query: dict[str, dict[str, float]],
    hits_by_query: dict[str, list[RetrievalHit]],
    k: int,
) -> float:
    if not query_ids:
        return 0.0
    total = 0.0
    for query_id in query_ids:
        relevant_ids = set(relevant_by_query[query_id])
        retrieved_ids = {hit.document_id for hit in _ordered_hits(hits_by_query, query_id, k)}
        total += len(relevant_ids & retrieved_ids) / len(relevant_ids)
    return total / len(query_ids)


def _mean_mrr(
    query_ids: list[str],
    relevant_by_query: dict[str, dict[str, float]],
    hits_by_query: dict[str, list[RetrievalHit]],
    k: int,
) -> float:
    if not query_ids:
        return 0.0
    total = 0.0
    for query_id in query_ids:
        relevant_ids = set(relevant_by_query[query_id])
        reciprocal_rank = 0.0
        for rank, hit in enumerate(_ordered_hits(hits_by_query, query_id, k), start=1):
            if hit.document_id in relevant_ids:
                reciprocal_rank = 1.0 / rank
                break
        total += reciprocal_rank
    return total / len(query_ids)


def _mean_ndcg(
    query_ids: list[str],
    relevant_by_query: dict[str, dict[str, float]],
    hits_by_query: dict[str, list[RetrievalHit]],
    k: int,
) -> float:
    if not query_ids:
        return 0.0
    total = 0.0
    for query_id in query_ids:
        gains = relevant_by_query[query_id]
        dcg = 0.0
        for rank, hit in enumerate(_ordered_hits(hits_by_query, query_id, k), start=1):
            relevance = gains.get(hit.document_id, 0.0)
            dcg += relevance / math.log2(rank + 1)
        ideal_gains = sorted(gains.values(), reverse=True)[:k]
        idcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(ideal_gains, start=1))
        total += 0.0 if idcg == 0 else dcg / idcg
    return total / len(query_ids)


def _mean_average_precision(
    query_ids: list[str],
    relevant_by_query: dict[str, dict[str, float]],
    hits_by_query: dict[str, list[RetrievalHit]],
) -> float:
    if not query_ids:
        return 0.0
    total = 0.0
    for query_id in query_ids:
        relevant_ids = set(relevant_by_query[query_id])
        hits = _ordered_hits(hits_by_query, query_id)
        found = 0
        precision_sum = 0.0
        for rank, hit in enumerate(hits, start=1):
            if hit.document_id in relevant_ids:
                found += 1
                precision_sum += found / rank
        total += precision_sum / len(relevant_ids)
    return total / len(query_ids)
