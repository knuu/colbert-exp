"""YAML configuration adapter."""

from collections.abc import Mapping
from pathlib import Path

import yaml

from ruri_colbert.domain import ExperimentConfig


class YamlConfigRepository:
    """Loads YAML and stores validated config snapshots."""

    def load(self, path: Path) -> ExperimentConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            msg = f"config root must be a mapping: {path}"
            raise ValueError(msg)
        return ExperimentConfig.model_validate(raw)

    def save_snapshot(self, config: ExperimentConfig, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(config.model_dump_json(indent=2), encoding="utf-8")
