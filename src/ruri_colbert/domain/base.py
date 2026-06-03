"""Shared Pydantic defaults."""

from pydantic import BaseModel, ConfigDict


class DomainModel(BaseModel):
    """Base class for strict domain objects."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)
