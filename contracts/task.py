"""Bidding-era task contracts.

The original V1.0 interface only described a single ``Task`` delivered through
``TASK_ASSIGN``.  The guide generator needs two separate steps: announcing
work for bidding and awarding a subtask to one winner.  The models in this
module are shared by the Coordinator and the B/C/D workers.
"""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class TaskType(StrEnum):
    """The three subtasks that make up one guide-generation run."""

    INSTALL_DEPENDENCIES = "INSTALL_DEPENDENCIES"
    MINIMAL_EXAMPLE = "MINIMAL_EXAMPLE"
    COMMON_ISSUES = "COMMON_ISSUES"


class Preference(StrEnum):
    COST_FIRST = "cost_first"
    CAPABILITY_FIRST = "capability_first"


class Subtask(BaseModel):
    """One unit of work announced to all workers for bidding."""

    subtask_id: str = Field(min_length=1)
    task_type: TaskType
    description: str = ""
    material_scope: list[str] = Field(default_factory=list)
    output_requirements: dict[str, Any] = Field(default_factory=dict)
    timeout_seconds: int = Field(default=120, gt=0)


class TaskAnnouncement(BaseModel):
    """Payload of ``TASK_ANNOUNCE`` (Coordinator -> every worker)."""

    task_id: str = Field(min_length=1)
    repository_url: str = Field(min_length=1)
    repository_ref: str | None = None
    preference: Preference | None = None
    weights: dict[str, float] | None = None
    bid_window_ms: int = Field(default=5000, ge=0)
    subtasks: list[Subtask] = Field(min_length=1)


class Bid(BaseModel):
    """Payload of ``BID``.  Scores and quotes use the same 0-100 scale."""

    subtask_id: str = Field(min_length=1)
    capability_score: float = Field(ge=0, le=100)
    quote: float = Field(ge=0, le=100)


class TaskAssignment(BaseModel):
    """Payload of ``ASSIGN`` (Coordinator -> winning worker)."""

    task_id: str = Field(min_length=1)
    subtask_id: str = Field(min_length=1)
    task_type: TaskType
    description: str = ""
    repository_url: str = Field(min_length=1)
    commit_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    material_scope: list[str] = Field(default_factory=list)
    output_requirements: dict[str, Any] = Field(default_factory=dict)
    timeout_seconds: int = Field(default=120, gt=0)
