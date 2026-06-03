"""PyLate-backed training and retrieval services."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ruri_colbert.adapters.jsonl import JsonResultRepository
from ruri_colbert.domain import (
    DatasetBundle,
    ExperimentConfig,
    MetricsReport,
    RetrievalHit,
    RunMetadata,
)
from ruri_colbert.services.evaluation import compute_metrics


class PyLateTrainingService:
    """Runs PyLate training from materialized JSONL artifacts."""

    def train_contrastive(
        self,
        *,
        config: ExperimentConfig,
        triplet_path: Path,
    ) -> None:
        from datasets import Dataset
        from pylate import losses, utils
        from sentence_transformers import SentenceTransformerTrainer

        model = _build_colbert_model(config)
        triplets = _read_jsonl_dicts(triplet_path)
        dataset = Dataset.from_list(
            [
                {"query": row["query"], "positive": row["positive"], "negative": row["negative"]}
                for row in triplets
            ]
        )
        training_args = _training_arguments(config)
        train_loss = losses.Contrastive(
            model=model,
            gather_across_devices=config.training.gather_across_devices,
        )
        data_collator = utils.ColBERTCollator(tokenize_fn=model.tokenize)
        trainer = SentenceTransformerTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            loss=train_loss,
            data_collator=data_collator,
        )
        trainer.train()
        model.save_pretrained(config.training.output_dir)

    def train_kd(
        self,
        *,
        config: ExperimentConfig,
        bundle: DatasetBundle,
        kd_path: Path,
    ) -> None:
        from datasets import Dataset
        from pylate import losses, utils
        from sentence_transformers import SentenceTransformerTrainer

        model = _build_colbert_model(config)
        kd_rows = _read_jsonl_dicts(kd_path)
        train_dataset = Dataset.from_list(kd_rows)
        queries = Dataset.from_list(
            [{"query_id": query.id, "text": query.text} for query in bundle.queries]
        )
        documents = Dataset.from_list(
            [{"document_id": document.id, "text": document.text} for document in bundle.documents]
        )
        kd_processing = utils.KDProcessing(
            queries=queries,
            documents=documents,
            n_ways=config.teacher.top_k,
        )
        train_dataset.set_transform(kd_processing.transform)
        training_args = _training_arguments(config)
        train_loss = losses.Distillation(model=model)
        data_collator = utils.ColBERTCollator(tokenize_fn=model.tokenize)
        trainer = SentenceTransformerTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            loss=train_loss,
            data_collator=data_collator,
        )
        trainer.train()
        model.save_pretrained(config.training.output_dir)


class PyLateRetrievalService:
    """Indexes and retrieves with PyLate PLAID."""

    def evaluate(
        self,
        *,
        config: ExperimentConfig,
        bundle: DatasetBundle,
        result_repository: JsonResultRepository,
    ) -> MetricsReport:
        from pylate import indexes, retrieve

        model = _build_colbert_model(config)
        index = indexes.PLAID(
            index_folder=config.index.index_dir,
            index_name=config.index.index_name,
            override=config.index.overwrite,
        )
        documents_embeddings = model.encode(
            [document.text for document in bundle.documents],
            batch_size=config.retrieval.batch_size,
            is_query=False,
            show_progress_bar=True,
        )
        index.add_documents(
            documents_ids=[document.id for document in bundle.documents],
            documents_embeddings=documents_embeddings,
            nbits=config.index.nbits,
            kmeans_niters=config.index.kmeans_niters,
            n_samples_kmeans=config.index.n_samples_kmeans,
        )
        retriever = retrieve.ColBERT(index=index)
        query_embeddings = model.encode(
            [query.text for query in bundle.queries],
            batch_size=config.retrieval.batch_size,
            is_query=True,
            show_progress_bar=True,
        )
        raw_results = retriever.retrieve(
            queries_embeddings=query_embeddings,
            k=config.retrieval.top_k,
            k_token=config.retrieval.k_token,
            device=_runtime_device(config),
            batch_size=config.retrieval.batch_size,
        )
        hits = _normalize_retrieval_results(
            query_ids=[query.id for query in bundle.queries],
            raw_results=raw_results,
        )
        report = compute_metrics(
            run_id=config.run_id,
            dataset_variant=config.dataset.variant.value,
            split=config.dataset.split,
            model_name=config.model.name,
            qrels=bundle.qrels,
            hits=hits,
        )
        run_dir = Path(config.output.run_dir)
        result_repository.write_retrieval_hits(run_dir / "retrieval_run.jsonl", hits)
        result_repository.write_metrics(run_dir / "metrics.json", report)
        result_repository.write_metadata(
            run_dir / "run_metadata.json",
            RunMetadata(
                run_id=config.run_id,
                stage="evaluate",
                device=config.device.value,
                model_name=config.model.name,
                dataset_variant=config.dataset.variant.value,
                split=config.dataset.split,
                seed=config.seed,
            ),
        )
        return report


def _build_colbert_model(config: ExperimentConfig) -> Any:
    from pylate import models

    return models.ColBERT(
        model_name_or_path=config.model.name,
        device=_runtime_device(config),
        query_prefix=config.model.query_prefix,
        document_prefix=config.model.document_prefix,
        query_length=config.model.query_length,
        document_length=config.model.document_length,
        embedding_size=config.model.embedding_size,
        trust_remote_code=config.model.trust_remote_code,
    )


def _training_arguments(config: ExperimentConfig) -> Any:
    from sentence_transformers import SentenceTransformerTrainingArguments

    return SentenceTransformerTrainingArguments(
        output_dir=config.training.output_dir,
        num_train_epochs=config.training.num_train_epochs,
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        warmup_ratio=config.training.warmup_ratio,
        max_steps=config.training.max_steps or -1,
        logging_steps=config.training.logging_steps,
        save_steps=config.training.save_steps,
        fp16=config.training.fp16,
        bf16=config.training.bf16,
        seed=config.training.seed or config.seed,
        remove_unused_columns=False,
    )


def _read_jsonl_dicts(path: Path) -> list[dict[str, Any]]:
    import json

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if stripped:
                raw = json.loads(stripped)
                if not isinstance(raw, dict):
                    msg = f"expected JSON object in {path}"
                    raise ValueError(msg)
                rows.append(raw)
    return rows


def _runtime_device(config: ExperimentConfig) -> str | None:
    if config.device.value == "auto":
        return None
    return config.device.value


def _normalize_retrieval_results(
    *,
    query_ids: list[str],
    raw_results: Any,
) -> list[RetrievalHit]:
    hits: list[RetrievalHit] = []
    for query_id, query_results in zip(query_ids, raw_results, strict=True):
        for rank, item in enumerate(query_results, start=1):
            if not isinstance(item, Mapping):
                msg = f"expected mapping retrieval item, got {type(item).__name__}"
                raise ValueError(msg)
            raw_document_id = item.get("id") or item.get("document_id") or item.get("corpus_id")
            if raw_document_id is None:
                msg = f"retrieval item has no document id: {item}"
                raise ValueError(msg)
            document_id = str(raw_document_id)
            score = float(item.get("score", item.get("similarity", 0.0)))
            hits.append(
                RetrievalHit(
                    query_id=query_id,
                    document_id=document_id,
                    rank=rank,
                    score=score,
                )
            )
    return hits
