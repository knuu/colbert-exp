from pathlib import Path

from ruri_colbert.adapters.jsonl import JsonlDatasetRepository
from ruri_colbert.domain import DatasetBundle, Document, ExperimentConfig, QRel, Query, RetrievalHit
from ruri_colbert.services.evaluation import compute_metrics
from ruri_colbert.services.negative_mining import build_triplets


def test_tiny_materialize_triplets_and_metrics(tmp_path: Path) -> None:
    bundle = DatasetBundle(
        documents=[
            Document(id="d1", text="answer one"),
            Document(id="d2", text="answer two"),
        ],
        queries=[Query(id="q1", text="question one")],
        qrels=[QRel(query_id="q1", document_id="d1", score=1)],
    )
    repository = JsonlDatasetRepository(tmp_path)
    repository.write(bundle)

    loaded = repository.load(config=ExperimentConfig(run_id="tiny"))
    triplets = build_triplets(loaded, negatives_per_positive=1, seed=1)
    report = compute_metrics(
        run_id="tiny",
        dataset_variant="lite",
        split="test",
        model_name="model",
        qrels=loaded.qrels,
        hits=[
            RetrievalHit(query_id="q1", document_id="d1", rank=1, score=2.0),
            RetrievalHit(query_id="q1", document_id="d2", rank=2, score=1.0),
        ],
    )

    assert len(triplets) == 1
    assert triplets[0].negative_document_id == "d2"
    assert {metric.name: metric.value for metric in report.metrics}["hits@1"] == 1.0
