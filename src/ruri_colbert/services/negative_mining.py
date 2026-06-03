"""Negative mining for contrastive ColBERT training."""

import hashlib
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence

from ruri_colbert.domain import DatasetBundle, RetrievalHit, TripletExample


def build_triplets(
    bundle: DatasetBundle,
    *,
    negatives_per_positive: int,
    seed: int,
    candidate_hits: Sequence[RetrievalHit] = (),
) -> list[TripletExample]:
    """Build deterministic positive/negative training triplets."""

    if negatives_per_positive <= 0:
        msg = "negatives_per_positive must be positive"
        raise ValueError(msg)

    documents_by_id = {document.id: document for document in bundle.documents}
    queries_by_id = {query.id: query for query in bundle.queries}
    positive_doc_ids_by_query: dict[str, set[str]] = defaultdict(set)
    for qrel in bundle.qrels:
        if qrel.score > 0:
            positive_doc_ids_by_query[qrel.query_id].add(qrel.document_id)

    candidates_by_query = _candidate_documents(candidate_hits)
    all_document_ids = sorted(documents_by_id)
    triplets: list[TripletExample] = []
    for qrel in sorted(bundle.qrels, key=lambda item: (item.query_id, item.document_id)):
        if qrel.score <= 0:
            continue
        query = queries_by_id.get(qrel.query_id)
        positive_document = documents_by_id.get(qrel.document_id)
        if query is None or positive_document is None:
            continue
        negatives = _select_negatives(
            query_id=qrel.query_id,
            positive_document_id=qrel.document_id,
            positive_doc_ids=positive_doc_ids_by_query[qrel.query_id],
            candidate_doc_ids=candidates_by_query.get(qrel.query_id, ()),
            all_document_ids=all_document_ids,
            documents_by_id=documents_by_id,
            count=negatives_per_positive,
            seed=seed,
        )
        for negative_id in negatives:
            negative_document = documents_by_id[negative_id]
            triplets.append(
                TripletExample(
                    query_id=query.id,
                    query=query.text,
                    positive_document_id=positive_document.id,
                    positive=positive_document.text,
                    negative_document_id=negative_document.id,
                    negative=negative_document.text,
                )
            )
    return triplets


def _candidate_documents(candidate_hits: Sequence[RetrievalHit]) -> dict[str, list[str]]:
    grouped: dict[str, list[RetrievalHit]] = defaultdict(list)
    for hit in candidate_hits:
        grouped[hit.query_id].append(hit)

    candidate_doc_ids: dict[str, list[str]] = {}
    for query_id, hits in grouped.items():
        ordered = sorted(hits, key=lambda hit: (hit.rank, -hit.score))
        seen: set[str] = set()
        candidate_doc_ids[query_id] = []
        for hit in ordered:
            if hit.document_id in seen:
                continue
            candidate_doc_ids[query_id].append(hit.document_id)
            seen.add(hit.document_id)
    return candidate_doc_ids


def _select_negatives(
    *,
    query_id: str,
    positive_document_id: str,
    positive_doc_ids: set[str],
    candidate_doc_ids: Sequence[str],
    all_document_ids: Sequence[str],
    documents_by_id: Mapping[str, object],
    count: int,
    seed: int,
) -> list[str]:
    selected: list[str] = []
    for candidate_id in candidate_doc_ids:
        if candidate_id in positive_doc_ids or candidate_id not in documents_by_id:
            continue
        selected.append(candidate_id)
        if len(selected) == count:
            return selected

    random_pool = list(all_document_ids)
    _seeded_random(query_id, positive_document_id, seed).shuffle(random_pool)
    for document_id in random_pool:
        if document_id in positive_doc_ids or document_id in selected:
            continue
        selected.append(document_id)
        if len(selected) == count:
            return selected
    return selected


def _seeded_random(query_id: str, document_id: str, seed: int) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{query_id}:{document_id}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], byteorder="big", signed=False))
