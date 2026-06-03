"""Teacher score generation service."""

from collections import defaultdict
from pathlib import Path

from ruri_colbert.adapters.jsonl import JsonlTeacherScoreRepository, JsonResultRepository
from ruri_colbert.domain import DatasetBundle, ExperimentConfig, KDExample, RetrievalHit


class TeacherScoringService:
    """Scores query-document candidates with a cross-encoder teacher."""

    def __init__(self, repository: JsonlTeacherScoreRepository) -> None:
        self._repository = repository

    def score_from_retrieval_run(
        self,
        *,
        config: ExperimentConfig,
        bundle: DatasetBundle,
        retrieval_run_path: Path,
        output_path: Path,
    ) -> list[KDExample]:
        from sentence_transformers import CrossEncoder

        result_repository = JsonResultRepository()
        hits = result_repository.read_retrieval_hits(retrieval_run_path)
        examples = _candidate_examples(bundle, hits, config.teacher.top_k)
        model = CrossEncoder(config.teacher.model_name)

        kd_examples: list[KDExample] = []
        documents_by_id = {document.id: document for document in bundle.documents}
        for query_id, document_ids in sorted(examples.items()):
            query = next(query for query in bundle.queries if query.id == query_id)
            pairs = [
                (query.text, documents_by_id[document_id].text) for document_id in document_ids
            ]
            raw_scores = model.predict(pairs, batch_size=config.teacher.batch_size)
            scores = [float(score) for score in raw_scores]
            kd_examples.append(
                KDExample(query_id=query_id, document_ids=document_ids, scores=scores)
            )

        self._repository.write(output_path, kd_examples)
        return kd_examples


def _candidate_examples(
    bundle: DatasetBundle,
    hits: list[RetrievalHit],
    top_k: int,
) -> dict[str, list[str]]:
    hits_by_query: dict[str, list[RetrievalHit]] = defaultdict(list)
    for hit in hits:
        hits_by_query[hit.query_id].append(hit)

    positives_by_query: dict[str, list[str]] = defaultdict(list)
    for qrel in bundle.qrels:
        if qrel.score > 0:
            positives_by_query[qrel.query_id].append(qrel.document_id)

    document_ids = {document.id for document in bundle.documents}
    candidates: dict[str, list[str]] = {}
    for query in bundle.queries:
        ordered_hits = sorted(hits_by_query.get(query.id, ()), key=lambda hit: hit.rank)
        selected: list[str] = []
        for document_id in positives_by_query.get(query.id, ()):
            if document_id in document_ids and document_id not in selected:
                selected.append(document_id)
        for hit in ordered_hits:
            if hit.document_id in document_ids and hit.document_id not in selected:
                selected.append(hit.document_id)
            if len(selected) >= top_k:
                break
        if selected:
            candidates[query.id] = selected[:top_k]
    return candidates
