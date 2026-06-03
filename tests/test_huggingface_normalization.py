from ruri_colbert.adapters.huggingface import HuggingFaceJaqketDatasetRepository
from ruri_colbert.domain import DatasetConfig, DatasetVariant, ExperimentConfig


def test_load_plan_handles_full_and_lite_dataset_layouts() -> None:
    repository = HuggingFaceJaqketDatasetRepository()

    lite = repository.load_plan(
        ExperimentConfig(
            run_id="lite",
            dataset=DatasetConfig(variant=DatasetVariant.LITE, split="test"),
        )
    )
    full = repository.load_plan(
        ExperimentConfig(
            run_id="full",
            dataset=DatasetConfig(variant=DatasetVariant.FULL, split="test"),
        )
    )

    assert lite.qrels_config == "qrels"
    assert lite.qrels_split == "test"
    assert full.corpus_split == "train"
    assert full.queries_split == "train"
    assert full.qrels_config == "default"
    assert full.qrels_split == "test"


def test_normalization_stringifies_ids() -> None:
    repository = HuggingFaceJaqketDatasetRepository()

    document = repository.normalize_document({"_id": 123, "text": "document"})
    query = repository.normalize_query({"_id": 456, "text": "query"})
    qrel = repository.normalize_qrel({"query-id": 456, "corpus-id": 123, "score": 1})

    assert document.id == "123"
    assert query.id == "456"
    assert qrel.query_id == "456"
    assert qrel.document_id == "123"
    assert qrel.score == 1.0
