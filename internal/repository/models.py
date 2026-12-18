"""Lightweight repository read models shared by GitHub and test doubles."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class RepositoryPath:
    path: str
    size: int | None = None


@dataclass(frozen=True, slots=True)
class RepositoryFile:
    path: str
    content: str
    url: str
    truncated: bool = False


@dataclass(frozen=True, slots=True)
class RepositoryIssue:
    number: int
    title: str
    body: str
    url: str
    state: str = "open"
    labels: tuple[str, ...] = ()


class RepositoryReader(Protocol):
    async def list_paths(self) -> tuple[RepositoryPath, ...]: ...

    async def read_file(self, path: str) -> RepositoryFile: ...

    async def list_issues(self, *, limit: int = 20) -> tuple[RepositoryIssue, ...]: ...

    async def aclose(self) -> None: ...
