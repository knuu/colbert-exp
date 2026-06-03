"""Experiment configuration models."""

from enum import StrEnum

from pydantic import Field, PositiveInt

from ruri_colbert.domain.base import DomainModel


class DatasetVariant(StrEnum):
    """Supported JMTEB JAQKET dataset variants."""

    LITE = "lite"
    FULL = "full"

    @property
    def hf_name(self) -> str:
        if self is DatasetVariant.LITE:
            return "mteb/JaqketRetrievalLite"
        return "mteb/jaqket"


class Objective(StrEnum):
    """Training objective."""

    CONTRASTIVE = "contrastive"
    KD = "kd"


class Device(StrEnum):
    """Runtime device preference."""

    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"


class ModelConfig(DomainModel):
    """PyLate ColBERT model configuration."""

    name: str = "cl-nagoya/ruri-v3-310m"
    query_prefix: str = "検索クエリ: "
    document_prefix: str = "検索文書: "
    query_length: PositiveInt = 64
    document_length: PositiveInt = 512
    embedding_size: PositiveInt = 128
    trust_remote_code: bool = False


class DatasetConfig(DomainModel):
    """Dataset selection and subsetting."""

    variant: DatasetVariant = DatasetVariant.FULL
    split: str = "test"
    max_queries: PositiveInt | None = None
    max_corpus_documents: PositiveInt | None = None

    @property
    def hf_name(self) -> str:
        return self.variant.hf_name


class TrainingConfig(DomainModel):
    """Training parameters shared by contrastive and KD training."""

    objective: Objective = Objective.CONTRASTIVE
    output_dir: str = "artifacts/model"
    num_train_epochs: float = Field(default=1.0, gt=0)
    per_device_train_batch_size: PositiveInt = 16
    gradient_accumulation_steps: PositiveInt = 1
    learning_rate: float = Field(default=2e-5, gt=0)
    warmup_ratio: float = Field(default=0.1, ge=0, le=1)
    max_steps: int | None = None
    logging_steps: PositiveInt = 10
    save_steps: PositiveInt = 500
    fp16: bool = False
    bf16: bool = False
    gather_across_devices: bool = True
    seed: int | None = None


class TeacherConfig(DomainModel):
    """Teacher score generation settings."""

    model_name: str = "cl-nagoya/ruri-v3-reranker-310m"
    batch_size: PositiveInt = 64
    top_k: PositiveInt = 100


class IndexConfig(DomainModel):
    """PyLate PLAID index settings."""

    index_dir: str = "artifacts/index"
    index_name: str = "jaqket"
    overwrite: bool = True
    nbits: PositiveInt = 2
    kmeans_niters: PositiveInt = 20
    n_samples_kmeans: PositiveInt = 100_000


class RetrievalConfig(DomainModel):
    """Retrieval settings."""

    top_k: PositiveInt = 100
    batch_size: PositiveInt = 32
    k_token: PositiveInt | None = None


class OutputConfig(DomainModel):
    """Output locations."""

    data_dir: str = "data/default"
    run_dir: str = "runs/default"
    artifacts_dir: str = "artifacts/default"


class ExperimentConfig(DomainModel):
    """Top-level experiment configuration."""

    run_id: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    seed: int = 42
    device: Device = Device.AUTO
    model: ModelConfig = Field(default_factory=ModelConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    teacher: TeacherConfig = Field(default_factory=TeacherConfig)
    index: IndexConfig = Field(default_factory=IndexConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
