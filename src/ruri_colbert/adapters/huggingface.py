"""Hugging Face dataset adapter for JMTEB JAQKET."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ruri_colbert.domain import (
    DatasetBundle,
    DatasetVariant,
    Document,
    ExperimentConfig,
    QRel,
    Query,
)


@dataclass(frozen=True)
class DatasetLoadPlan:
    """Concrete Hugging Face config/split names for a JAQKET variant."""

    corpus_config: str
    corpus_split: str
    queries_config: str
    queries_split: str
    qrels_config: str
    qrels_split: str


class HuggingFaceJaqketDatasetRepository:
    """Loads JAQKET variants from Hugging Face datasets."""

    def load(self, config: ExperimentConfig) -> DatasetBundle:
        from datasets import load_dataset

        dataset_name = config.dataset.hf_name
        plan = self.load_plan(config)
        corpus_rows = load_dataset(dataset_name, plan.corpus_config, split=plan.corpus_split)
        query_rows = load_dataset(dataset_name, plan.queries_config, split=plan.queries_split)
        qrel_rows = load_dataset(dataset_name, plan.qrels_config, split=plan.qrels_split)

        queries = self._load_queries(query_rows, config.dataset.max_queries)
        selected_query_ids = {query.id for query in queries}
        qrels = [
            qrel
            for qrel in (self.normalize_qrel(dict(row)) for row in qrel_rows)
            if qrel.query_id in selected_query_ids and qrel.score > 0
        ]
        required_doc_ids = {qrel.document_id for qrel in qrels}
        documents = self._load_documents(
            rows=corpus_rows,
            max_corpus_documents=config.dataset.max_corpus_documents,
            required_doc_ids=required_doc_ids,
        )
        document_ids = {document.id for document in documents}
        qrels = [qrel for qrel in qrels if qrel.document_id in document_ids]
        return DatasetBundle(documents=documents, queries=queries, qrels=qrels)

    @staticmethod
    def load_plan(config: ExperimentConfig) -> DatasetLoadPlan:
        if config.dataset.variant is DatasetVariant.FULL:
            return DatasetLoadPlan(
                corpus_config="corpus",
                corpus_split="train",
                queries_config="queries",
                queries_split="train",
                qrels_config="default",
                qrels_split=config.dataset.split,
            )
        return DatasetLoadPlan(
            corpus_config="corpus",
            corpus_split=config.dataset.split,
            queries_config="queries",
            queries_split=config.dataset.split,
            qrels_config="qrels",
            qrels_split=config.dataset.split,
        )

    def _load_queries(self, rows: Any, max_queries: int | None) -> list[Query]:
        queries: list[Query] = []
        for row in rows:
            queries.append(self.normalize_query(dict(row)))
            if max_queries is not None and len(queries) >= max_queries:
                break
        return queries

    def _load_documents(
        self,
        rows: Any,
        max_corpus_documents: int | None,
        required_doc_ids: set[str],
    ) -> list[Document]:
        documents: list[Document] = []
        seen_doc_ids: set[str] = set()
        for row in rows:
            document = self.normalize_document(dict(row))
            is_required = document.id in required_doc_ids
            under_limit = max_corpus_documents is None or len(documents) < max_corpus_documents
            if is_required or under_limit:
                documents.append(document)
                seen_doc_ids.add(document.id)
            has_enough_optional_docs = (
                max_corpus_documents is not None and len(documents) >= max_corpus_documents
            )
            if has_enough_optional_docs and required_doc_ids.issubset(seen_doc_ids):
                break
        return documents

    @staticmethod
    def normalize_document(row: Mapping[str, Any]) -> Document:
        document_id = _string_field(
            row,
            ("_id", "id", "doc_id", "document_id", "corpus_id", "corpus-id"),
        )
        text = _string_field(row, ("text", "document", "contents", "body"))
        title = _optional_string_field(row, ("title",))
        return Document(id=document_id, text=text, title=title)

    @staticmethod
    def normalize_query(row: Mapping[str, Any]) -> Query:
        query_id = _string_field(row, ("_id", "id", "query_id", "query-id"))
        text = _string_field(row, ("text", "query", "question"))
        return Query(id=query_id, text=text)

    @staticmethod
    def normalize_qrel(row: Mapping[str, Any]) -> QRel:
        query_id = _string_field(row, ("query-id", "query_id", "qid", "query"))
        document_id = _string_field(
            row,
            ("corpus-id", "corpus_id", "doc_id", "document_id", "pid"),
        )
        score = float(_first_present(row, ("score", "relevance", "label", "value")))
        return QRel(query_id=query_id, document_id=document_id, score=score)


def _first_present(row: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    msg = f"missing one of {tuple(keys)} in row with keys {tuple(row.keys())}"
    raise ValueError(msg)


def _string_field(row: Mapping[str, Any], keys: Sequence[str]) -> str:
    value = _first_present(row, keys)
    text = str(value)
    if not text:
        msg = f"empty value for one of {tuple(keys)}"
        raise ValueError(msg)
    return text


def _optional_string_field(row: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        if key in row and row[key] is not None:
            text = str(row[key])
            return text or None
    return None
