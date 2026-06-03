"""JSON and JSONL repository adapters."""

import json
from pathlib import Path

from pydantic import BaseModel

from ruri_colbert.domain import (
    DatasetBundle,
    Document,
    ExperimentConfig,
    KDExample,
    MetricsReport,
    QRel,
    Query,
    RetrievalHit,
    RunMetadata,
    TripletExample,
)


class JsonlRepository[RecordT: BaseModel]:
    """Reads and writes one Pydantic record per JSON line."""

    def __init__(self, record_type: type[RecordT]) -> None:
        self._record_type = record_type

    def read(self, path: Path) -> list[RecordT]:
        records: list[RecordT] = []
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    raw = json.loads(stripped)
                except json.JSONDecodeError as error:
                    msg = f"invalid JSONL at {path}:{line_number}"
                    raise ValueError(msg) from error
                records.append(self._record_type.model_validate(raw))
        return records

    def write(self, path: Path, records: list[RecordT]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            for record in records:
                payload = record.model_dump(mode="json")
                file.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
                file.write("\n")


class JsonlDatasetRepository:
    """Loads a materialized dataset from JSONL files."""

    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir
        self._documents = JsonlRepository(Document)
        self._queries = JsonlRepository(Query)
        self._qrels = JsonlRepository(QRel)

    def load(self, config: ExperimentConfig) -> DatasetBundle:
        del config
        return DatasetBundle(
            documents=self._documents.read(self._data_dir / "documents.jsonl"),
            queries=self._queries.read(self._data_dir / "queries.jsonl"),
            qrels=self._qrels.read(self._data_dir / "qrels.jsonl"),
        )

    def write(self, bundle: DatasetBundle) -> None:
        self._documents.write(self._data_dir / "documents.jsonl", bundle.documents)
        self._queries.write(self._data_dir / "queries.jsonl", bundle.queries)
        self._qrels.write(self._data_dir / "qrels.jsonl", bundle.qrels)


class JsonlTripletRepository(JsonlRepository[TripletExample]):
    """JSONL repository for contrastive triplets."""

    def __init__(self) -> None:
        super().__init__(TripletExample)


class JsonlTeacherScoreRepository(JsonlRepository[KDExample]):
    """JSONL repository for KD examples."""

    def __init__(self) -> None:
        super().__init__(KDExample)


class JsonResultRepository:
    """Writes result artifacts."""

    def __init__(self) -> None:
        self._hits = JsonlRepository(RetrievalHit)

    def write_metrics(self, path: Path, report: MetricsReport) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = report.model_dump(mode="json")
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def write_retrieval_hits(self, path: Path, hits: list[RetrievalHit]) -> None:
        self._hits.write(path, hits)

    def read_retrieval_hits(self, path: Path) -> list[RetrievalHit]:
        return self._hits.read(path)

    def write_metadata(self, path: Path, metadata: RunMetadata) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = metadata.model_dump(mode="json")
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
