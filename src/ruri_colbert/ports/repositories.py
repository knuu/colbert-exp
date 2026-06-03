"""Protocol definitions for external I/O boundaries."""

from pathlib import Path
from typing import Protocol

from ruri_colbert.domain import (
    DatasetBundle,
    ExperimentConfig,
    KDExample,
    MetricsReport,
    RetrievalHit,
    RunMetadata,
    TripletExample,
)


class ConfigRepository(Protocol):
    """Loads and snapshots experiment configuration."""

    def load(self, path: Path) -> ExperimentConfig:
        """Load a configuration file."""

    def save_snapshot(self, config: ExperimentConfig, path: Path) -> None:
        """Persist the validated config as JSON."""


class DatasetRepository(Protocol):
    """Loads a typed dataset bundle."""

    def load(self, config: ExperimentConfig) -> DatasetBundle:
        """Load documents, queries, and qrels."""


class TripletRepository(Protocol):
    """Persists contrastive examples."""

    def read(self, path: Path) -> list[TripletExample]:
        """Read triplets."""

    def write(self, path: Path, records: list[TripletExample]) -> None:
        """Write triplets."""


class TeacherScoreRepository(Protocol):
    """Persists distillation examples."""

    def read(self, path: Path) -> list[KDExample]:
        """Read KD examples."""

    def write(self, path: Path, records: list[KDExample]) -> None:
        """Write KD examples."""


class ResultRepository(Protocol):
    """Persists evaluation and run outputs."""

    def write_metrics(self, path: Path, report: MetricsReport) -> None:
        """Write metrics as JSON."""

    def write_retrieval_hits(self, path: Path, hits: list[RetrievalHit]) -> None:
        """Write retrieval hits as JSONL."""

    def write_metadata(self, path: Path, metadata: RunMetadata) -> None:
        """Write run metadata as JSON."""
