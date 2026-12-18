"""Typed configuration for one B/C/D worker process."""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from contracts.task import TaskType


class WorkerRole(StrEnum):
    """The three specialized workers from the project definition."""

    B = "B"
    C = "C"
    D = "D"


class BidPolicy(BaseModel):
    """Preconfigured capability score and service quote for one task type."""

    capability_score: float = Field(ge=0, le=100)
    quote: float = Field(ge=0, le=100)


class GitHubSettings(BaseModel):
    token_env: str = "GITHUB_TOKEN"
    api_base_url: str = "https://api.github.com"
    raw_base_url: str = "https://raw.githubusercontent.com"
    web_base_url: str = "https://github.com"
    timeout_seconds: float = Field(default=20.0, gt=0)
    max_file_bytes: int = Field(default=20_000, ge=512)
    max_files: int = Field(default=8, ge=1, le=50)
    max_issues: int = Field(default=5, ge=0, le=30)
    max_total_chars: int = Field(default=60_000, ge=1_000)


class LLMSettings(BaseModel):
    api_key_env: str = "DEEPSEEK_API_KEY"
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    timeout_seconds: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=1, ge=0, le=5)
    output_attempts: int = Field(default=2, ge=1, le=4)
    max_tokens: int = Field(default=2048, ge=128, le=16_384)
    temperature: float = Field(default=0.0, ge=0, le=2)


class WorkerConfig(BaseModel):
    node_id: str = Field(min_length=1)
    role: WorkerRole
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)

    coordinator_host: str = "127.0.0.1"
    coordinator_port: int = Field(default=9000, ge=1, le=65_535)
    coordinator_id: str = "coordinator"
    connect_timeout_seconds: float = Field(default=10.0, gt=0)
    registration_timeout_seconds: float = Field(default=10.0, gt=0)
    io_timeout_seconds: float = Field(default=10.0, gt=0)
    reconnect_delay_seconds: float = Field(default=2.0, ge=0)
    send_capability_report: bool = True

    bids: dict[TaskType, BidPolicy]
    github: GitHubSettings = Field(default_factory=GitHubSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    log_level: str = "INFO"

    @model_validator(mode="after")
    def require_at_least_one_bid(self) -> WorkerConfig:
        if not self.bids:
            raise ValueError("bids must contain at least one task type")
        return self

    @classmethod
    def from_file(cls, path: str | Path) -> WorkerConfig:
        config_path = Path(path)
        with config_path.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
        return cls.model_validate(data)
