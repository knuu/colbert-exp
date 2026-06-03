from pathlib import Path

import pytest
from pydantic import ValidationError

from ruri_colbert.adapters.config import YamlConfigRepository
from ruri_colbert.domain import DatasetVariant, Device


def test_yaml_config_loads_local_smoke() -> None:
    config = YamlConfigRepository().load(Path("configs/local_smoke.yaml"))

    assert config.run_id == "local_smoke"
    assert config.device is Device.MPS
    assert config.dataset.variant is DatasetVariant.LITE
    assert config.dataset.hf_name == "mteb/JaqketRetrievalLite"
    assert config.model.query_prefix == "検索クエリ: "


def test_yaml_config_rejects_unknown_fields(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        """
run_id: bad
unknown: value
""",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        YamlConfigRepository().load(path)
