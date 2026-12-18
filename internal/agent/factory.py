"""Compose the concrete B/C/D agents and their runtime from config."""

from __future__ import annotations

import os

from contracts.task import TaskType
from internal.repository import GitHubRepository, RepositoryReader

from .base import BaseWorkerAgent, RepositoryFactory
from .config import WorkerConfig, WorkerRole
from .dependency_agent import DependencyAgent
from .example_agent import MinimalExampleAgent
from .issues_agent import CommonIssuesAgent
from .runtime import AgentRuntime


def github_repository_factory(
    config: WorkerConfig, *, token: str | None = None
) -> RepositoryFactory:
    """Build a factory whose readers are pinned to each assignment's commit."""

    resolved_token = (
        token if token is not None else os.environ.get(config.github.token_env)
    )
    settings = config.github

    def factory(repository_url: str, commit_sha: str) -> RepositoryReader:
        return GitHubRepository(
            repository_url,
            commit_sha,
            token=resolved_token or None,
            api_base_url=settings.api_base_url,
            raw_base_url=settings.raw_base_url,
            web_base_url=settings.web_base_url,
            timeout_seconds=settings.timeout_seconds,
            max_file_bytes=settings.max_file_bytes,
        )

    return factory


def create_agents(
    config: WorkerConfig,
    llm: object,
    repository_factory: RepositoryFactory,
) -> dict[TaskType, BaseWorkerAgent]:
    """Create the handlers belonging to this node's role.

    B bids on both install/dependency extraction and (cheaply) on minimal
    example extraction.  C's minimal-example handler also reads examples/ and
    entry points.  D handles common issues.
    """

    if config.role == WorkerRole.B:
        mapping: dict[TaskType, BaseWorkerAgent] = {
            TaskType.INSTALL_DEPENDENCIES: DependencyAgent(
                config, repository_factory, llm
            ),
            TaskType.MINIMAL_EXAMPLE: MinimalExampleAgent(
                config, repository_factory, llm, deep=False
            ),
        }
    elif config.role == WorkerRole.C:
        mapping = {
            TaskType.MINIMAL_EXAMPLE: MinimalExampleAgent(
                config, repository_factory, llm, deep=True
            )
        }
    else:
        mapping = {
            TaskType.COMMON_ISSUES: CommonIssuesAgent(config, repository_factory, llm)
        }

    # A node only executes task types it is configured to bid on.
    return {
        task_type: agent
        for task_type, agent in mapping.items()
        if task_type in config.bids
    }


def build_runtime(
    config: WorkerConfig,
    llm: object,
    *,
    repository_factory: RepositoryFactory | None = None,
    github_token: str | None = None,
) -> AgentRuntime:
    factory = repository_factory or github_repository_factory(
        config, token=github_token
    )
    agents = create_agents(config, llm, factory)
    missing = set(config.bids) - set(agents)
    if missing:
        raise ValueError(
            f"Role {config.role.value} cannot bid on: "
            + ", ".join(sorted(task_type.value for task_type in missing))
        )
    return AgentRuntime(config, agents)
