"""Command line interface for ruri ColBERT experiments."""

from collections.abc import Iterable
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from ruri_colbert.adapters.config import YamlConfigRepository
from ruri_colbert.adapters.huggingface import HuggingFaceJaqketDatasetRepository
from ruri_colbert.adapters.jsonl import (
    JsonlDatasetRepository,
    JsonlTeacherScoreRepository,
    JsonlTripletRepository,
    JsonResultRepository,
)
from ruri_colbert.domain import ExperimentConfig, Objective
from ruri_colbert.services.dataset import DatasetMaterializer
from ruri_colbert.services.negative_mining import build_triplets
from ruri_colbert.services.pylate_runtime import PyLateRetrievalService, PyLateTrainingService
from ruri_colbert.services.teacher import TeacherScoringService

app = typer.Typer(no_args_is_help=True)
console = Console()

ConfigOption = Annotated[Path, typer.Option("--config", "-c", exists=True, dir_okay=False)]


@app.command()
def materialize(config: ConfigOption) -> None:
    """Materialize JAQKET into typed JSONL artifacts."""

    experiment = _load_config(config)
    _snapshot(experiment)
    materializer = DatasetMaterializer(
        source=HuggingFaceJaqketDatasetRepository(),
        sink=JsonlDatasetRepository(Path(experiment.output.data_dir)),
    )
    bundle = materializer.materialize(experiment)
    console.print(
        f"materialized {len(bundle.documents)} documents, "
        f"{len(bundle.queries)} queries, {len(bundle.qrels)} qrels"
    )


@app.command()
def mine_candidates(
    config: ConfigOption,
    negatives_per_positive: Annotated[int, typer.Option(min=1)] = 1,
    use_retrieval_run: Annotated[bool, typer.Option()] = True,
) -> None:
    """Create contrastive triplets from qrels and optional PLAID candidates."""

    experiment = _load_config(config)
    _snapshot(experiment)
    data_repository = JsonlDatasetRepository(Path(experiment.output.data_dir))
    result_repository = JsonResultRepository()
    bundle = data_repository.load(experiment)
    retrieval_path = Path(experiment.output.run_dir) / "retrieval_run.jsonl"
    candidate_hits = (
        result_repository.read_retrieval_hits(retrieval_path)
        if use_retrieval_run and retrieval_path.exists()
        else []
    )
    triplets = build_triplets(
        bundle,
        negatives_per_positive=negatives_per_positive,
        seed=experiment.seed,
        candidate_hits=candidate_hits,
    )
    output_path = Path(experiment.output.run_dir) / "triplets.jsonl"
    JsonlTripletRepository().write(output_path, triplets)
    console.print(f"wrote {len(triplets)} triplets to {output_path}")


@app.command()
def score_teacher(config: ConfigOption) -> None:
    """Score retrieval candidates for KD training."""

    experiment = _load_config(config)
    _snapshot(experiment)
    bundle = JsonlDatasetRepository(Path(experiment.output.data_dir)).load(experiment)
    retrieval_path = Path(experiment.output.run_dir) / "retrieval_run.jsonl"
    output_path = Path(experiment.output.run_dir) / "kd_scores.jsonl"
    scorer = TeacherScoringService(JsonlTeacherScoreRepository())
    examples = scorer.score_from_retrieval_run(
        config=experiment,
        bundle=bundle,
        retrieval_run_path=retrieval_path,
        output_path=output_path,
    )
    console.print(f"wrote {len(examples)} KD examples to {output_path}")


@app.command()
def train(
    config: ConfigOption,
    objective: Annotated[Objective | None, typer.Option()] = None,
) -> None:
    """Train with contrastive or KD objective."""

    experiment = _with_objective(_load_config(config), objective)
    _snapshot(experiment)
    trainer = PyLateTrainingService()
    run_dir = Path(experiment.output.run_dir)
    if experiment.training.objective is Objective.CONTRASTIVE:
        trainer.train_contrastive(config=experiment, triplet_path=run_dir / "triplets.jsonl")
    else:
        bundle = JsonlDatasetRepository(Path(experiment.output.data_dir)).load(experiment)
        trainer.train_kd(config=experiment, bundle=bundle, kd_path=run_dir / "kd_scores.jsonl")
    console.print(f"finished {experiment.training.objective.value} training")


@app.command()
def evaluate(config: ConfigOption) -> None:
    """Index, retrieve, and write evaluation artifacts."""

    experiment = _load_config(config)
    _snapshot(experiment)
    bundle = JsonlDatasetRepository(Path(experiment.output.data_dir)).load(experiment)
    report = PyLateRetrievalService().evaluate(
        config=experiment,
        bundle=bundle,
        result_repository=JsonResultRepository(),
    )
    rendered = ", ".join(f"{metric.name}={metric.value:.4f}" for metric in report.metrics)
    console.print(rendered)


@app.command()
def run(
    config: ConfigOption,
    stages: Annotated[str, typer.Option()] = "materialize,contrastive,evaluate,kd,evaluate",
) -> None:
    """Run a comma-separated experiment pipeline."""

    config_repository = YamlConfigRepository()
    experiment = config_repository.load(config)
    _snapshot(experiment)
    for stage in _parse_stages(stages):
        if stage == "materialize":
            DatasetMaterializer(
                source=HuggingFaceJaqketDatasetRepository(),
                sink=JsonlDatasetRepository(Path(experiment.output.data_dir)),
            ).materialize(experiment)
        elif stage == "contrastive":
            bundle = JsonlDatasetRepository(Path(experiment.output.data_dir)).load(experiment)
            triplets = build_triplets(bundle, negatives_per_positive=1, seed=experiment.seed)
            JsonlTripletRepository().write(
                Path(experiment.output.run_dir) / "triplets.jsonl",
                triplets,
            )
            PyLateTrainingService().train_contrastive(
                config=_with_objective(experiment, Objective.CONTRASTIVE),
                triplet_path=Path(experiment.output.run_dir) / "triplets.jsonl",
            )
        elif stage == "evaluate":
            bundle = JsonlDatasetRepository(Path(experiment.output.data_dir)).load(experiment)
            PyLateRetrievalService().evaluate(
                config=experiment,
                bundle=bundle,
                result_repository=JsonResultRepository(),
            )
        elif stage == "kd":
            bundle = JsonlDatasetRepository(Path(experiment.output.data_dir)).load(experiment)
            TeacherScoringService(JsonlTeacherScoreRepository()).score_from_retrieval_run(
                config=experiment,
                bundle=bundle,
                retrieval_run_path=Path(experiment.output.run_dir) / "retrieval_run.jsonl",
                output_path=Path(experiment.output.run_dir) / "kd_scores.jsonl",
            )
            PyLateTrainingService().train_kd(
                config=_with_objective(experiment, Objective.KD),
                bundle=bundle,
                kd_path=Path(experiment.output.run_dir) / "kd_scores.jsonl",
            )
        else:
            msg = f"unknown stage: {stage}"
            raise typer.BadParameter(msg)
        console.print(f"completed stage: {stage}")


def _load_config(path: Path) -> ExperimentConfig:
    return YamlConfigRepository().load(path)


def _snapshot(config: ExperimentConfig) -> None:
    YamlConfigRepository().save_snapshot(
        config,
        Path(config.output.run_dir) / "config.snapshot.json",
    )


def _with_objective(config: ExperimentConfig, objective: Objective | None) -> ExperimentConfig:
    if objective is None:
        return config
    return config.model_copy(
        update={"training": config.training.model_copy(update={"objective": objective})}
    )


def _parse_stages(stages: str) -> Iterable[str]:
    for stage in stages.split(","):
        normalized = stage.strip()
        if normalized:
            yield normalized


if __name__ == "__main__":
    app()
