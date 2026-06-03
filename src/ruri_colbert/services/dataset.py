"""Dataset materialization service."""

from ruri_colbert.adapters.jsonl import JsonlDatasetRepository
from ruri_colbert.domain import DatasetBundle, ExperimentConfig
from ruri_colbert.ports import DatasetRepository


class DatasetMaterializer:
    """Copies an external dataset into typed JSONL artifacts."""

    def __init__(self, source: DatasetRepository, sink: JsonlDatasetRepository) -> None:
        self._source = source
        self._sink = sink

    def materialize(self, config: ExperimentConfig) -> DatasetBundle:
        bundle = self._source.load(config)
        self._sink.write(bundle)
        return bundle
