# ruri-v3 ColBERT experiments

This repository trains and evaluates a PyLate ColBERT model initialized from
`cl-nagoya/ruri-v3` checkpoints on JMTEB JAQKET.

The code keeps external I/O behind repository adapters. YAML, JSON, JSONL, and
Hugging Face datasets are converted at the boundary into Pydantic domain models.

## Setup

```bash
uv sync --dev
```

The project targets Python `>=3.13,<3.14`. If Vertex AI CUDA dependencies are
not available for 3.13, downgrade `.python-version` and `requires-python` to a
3.12 series before locking dependencies.

## Local smoke run

```bash
uv run ruri-colbert materialize --config configs/local_smoke.yaml
uv run ruri-colbert mine-candidates --config configs/local_smoke.yaml
uv run ruri-colbert train --config configs/local_smoke.yaml --objective contrastive
uv run ruri-colbert evaluate --config configs/local_smoke.yaml
```

The local config uses `cl-nagoya/ruri-v3-30m`, `mteb/JaqketRetrievalLite`, MPS
device selection, and very small limits.

## Vertex AI Workbench

```bash
uv run accelerate launch -m ruri_colbert.cli train \
  --config configs/vertex_a100.yaml \
  --objective contrastive
```

For H100, use `configs/vertex_h100.yaml`.

## Quality gates

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest
```
