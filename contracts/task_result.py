"""Structured result returned by the B/C/D workers through ``RESULT``."""

from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class ResultStatus(StrEnum):
    SUCCEEDED = "SUCCEEDED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"


class TaskError(BaseModel):
    code: str = Field(min_length=1)
    message: str = ""
    retryable: bool = False


class Finding(BaseModel):
    """One Chinese conclusion for the Coordinator to merge into the guide."""

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source_ids: list[str] = Field(default_factory=list)


class Evidence(BaseModel):
    """A source that supports a finding.

    ``source`` is a browser-openable URL.  For repository files it is pinned to
    the commit supplied in the assignment; for Issues it is the issue page.
    ``locator`` is a human-readable line range or section inside the source.
    """

    id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    locator: str | None = None
    claim: str = Field(min_length=1)


class TaskResult(BaseModel):
    task_id: str = Field(min_length=1)
    subtask_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    status: ResultStatus
    findings: list[Finding] = Field(default_factory=list)
    sources: list[Evidence] = Field(default_factory=list)
    fetch_ms: int = Field(default=0, ge=0)
    model_ms: int = Field(default=0, ge=0)
    error: TaskError | None = None

    @model_validator(mode="after")
    def validate_cross_references(self) -> "TaskResult":
        finding_ids = [finding.id for finding in self.findings]
        if len(finding_ids) != len(set(finding_ids)):
            raise ValueError("finding ids must be unique")

        source_ids = [source.id for source in self.sources]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("source ids must be unique")

        known_sources = set(source_ids)
        unknown = {
            source_id
            for finding in self.findings
            for source_id in finding.source_ids
            if source_id not in known_sources
        }
        if unknown:
            raise ValueError(f"findings reference unknown sources: {sorted(unknown)}")
        return self
