from pathlib import Path

from ruri_colbert.adapters.jsonl import JsonlRepository
from ruri_colbert.domain import Document


def test_jsonl_repository_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "documents.jsonl"
    repository = JsonlRepository(Document)
    records = [Document(id="1", title="title", text="text")]

    repository.write(path, records)

    assert repository.read(path) == records
