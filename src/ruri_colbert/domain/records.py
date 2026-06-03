"""Typed records exchanged between repositories and services."""

from pydantic import Field, PositiveInt, field_validator, model_validator

from ruri_colbert.domain.base import DomainModel


class Document(DomainModel):
    """A retrieval document."""

    id: str
    text: str
    title: str | None = None


class Query(DomainModel):
    """A retrieval query."""

    id: str
    text: str


class QRel(DomainModel):
    """A query-document relevance judgement."""

    query_id: str
    document_id: str
    score: float = 1.0


class TripletExample(DomainModel):
    """One contrastive training row."""

    query_id: str
    query: str
    positive_document_id: str
    positive: str
    negative_document_id: str
    negative: str

    @model_validator(mode="after")
    def documents_must_differ(self) -> "TripletExample":
        if self.positive_document_id == self.negative_document_id:
            msg = "positive_document_id and negative_document_id must differ"
            raise ValueError(msg)
        return self


class KDExample(DomainModel):
    """One distillation training row."""

    query_id: str
    document_ids: list[str] = Field(min_length=1)
    scores: list[float] = Field(min_length=1)

    @model_validator(mode="after")
    def aligned_lengths(self) -> "KDExample":
        if len(self.document_ids) != len(self.scores):
            msg = "document_ids and scores must have the same length"
            raise ValueError(msg)
        return self


class RetrievalHit(DomainModel):
    """One ranked retrieval result."""

    query_id: str
    document_id: str
    rank: PositiveInt
    score: float


class MetricValue(DomainModel):
    """A named metric value."""

    name: str
    value: float


class MetricsReport(DomainModel):
    """Evaluation metrics for a run."""

    run_id: str
    dataset_variant: str
    split: str
    model_name: str
    metrics: list[MetricValue]


class RunMetadata(DomainModel):
    """Minimal metadata persisted alongside run artifacts."""

    run_id: str
    stage: str
    device: str
    model_name: str
    dataset_variant: str
    split: str
    seed: int


class DatasetBundle(DomainModel):
    """Materialized dataset records."""

    documents: list[Document]
    queries: list[Query]
    qrels: list[QRel]

    @field_validator("documents")
    @classmethod
    def unique_documents(cls, documents: list[Document]) -> list[Document]:
        ids = [document.id for document in documents]
        if len(ids) != len(set(ids)):
            msg = "documents must have unique ids"
            raise ValueError(msg)
        return documents

    @field_validator("queries")
    @classmethod
    def unique_queries(cls, queries: list[Query]) -> list[Query]:
        ids = [query.id for query in queries]
        if len(ids) != len(set(ids)):
            msg = "queries must have unique ids"
            raise ValueError(msg)
        return queries
