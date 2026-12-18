"""Source models and deterministic, budgeted material selection."""

from __future__ import annotations

import fnmatch
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Literal

from internal.repository import RepositoryIssue, RepositoryPath

_TEXT_SUFFIXES = {
    ".md",
    ".markdown",
    ".rst",
    ".txt",
    ".py",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".cfg",
    ".ini",
    ".sh",
    ".bash",
}
_LOCK_NAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "uv.lock",
    "pipfile.lock",
    "cargo.lock",
}


@dataclass(frozen=True, slots=True)
class SourceDocument:
    """One file or Issue that the model is allowed to cite."""

    source_id: str
    title: str
    url: str
    default_locator: str
    content: str
    kind: Literal["file", "issue"] = "file"
    truncated: bool = False


@dataclass(slots=True)
class MaterialSet:
    documents: list[SourceDocument] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def normalize_path(path: str) -> str:
    normalized = path.strip().replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized.lstrip("/")


def in_scope(path: str, scope: Sequence[str]) -> bool:
    """Return whether ``path`` is allowed by the assignment's material scope.

    An empty scope means "use this agent's default selection".  Patterns use
    shell-style wildcards; a trailing slash selects a whole directory.
    """

    patterns = [normalize_path(pattern) for pattern in scope if pattern.strip()]
    if not patterns:
        return True
    normalized = normalize_path(path)
    for pattern in patterns:
        if pattern.endswith("/"):
            if normalized.startswith(pattern):
                return True
        elif fnmatch.fnmatchcase(normalized, pattern):
            return True
    return False


def _name(path: str) -> str:
    return PurePosixPath(path).name.lower()


def _is_root(path: str) -> bool:
    return "/" not in path


def _is_root_readme(path: str) -> bool:
    return _is_root(path) and _name(path).startswith("readme")


def is_text_candidate(path: str) -> bool:
    name = _name(path)
    if not name or name in _LOCK_NAMES or name.endswith(".lock"):
        return False
    if name.startswith("readme"):
        return True
    return PurePosixPath(name).suffix in _TEXT_SUFFIXES


def _rank_and_cut(
    scored: list[tuple[tuple[float, ...], str]], max_files: int
) -> list[str]:
    scored.sort(key=lambda item: item[0])
    seen: set[str] = set()
    result: list[str] = []
    for _, path in scored:
        if path not in seen:
            seen.add(path)
            result.append(path)
        if len(result) >= max_files:
            break
    return result


def select_dependency_paths(
    paths: Sequence[RepositoryPath], scope: Sequence[str], max_files: int
) -> list[str]:
    """README + dependency manifests + install-related documentation for B."""

    scored: list[tuple[tuple[float, ...], str]] = []
    for item in paths:
        path = item.path
        if not in_scope(path, scope) or not is_text_candidate(path):
            continue
        low = path.lower()
        name = _name(path)
        root = _is_root(path)
        size = float(item.size) if item.size is not None else float(10**9)
        score: int | None = None

        if root and name == "readme.md":
            score = 0
        elif _is_root_readme(path):
            score = 1
        elif root and name == "pyproject.toml":
            score = 2
        elif root and name in {"setup.py", "setup.cfg"}:
            score = 3
        elif (
            root and name.startswith("requirements") and name.endswith((".txt", ".in"))
        ):
            score = 4
        elif root and (
            name in {"pipfile", "environment.yml", "environment.yaml"}
            or name.startswith(("install", "requirements"))
        ):
            score = 5
        elif low.startswith("docs/") and any(
            keyword in low
            for keyword in (
                "install",
                "setup",
                "requirement",
                "dependenc",
                "getting-started",
                "getting_started",
                "quickstart",
            )
        ):
            score = 6

        if score is not None:
            scored.append(((score, size, path), path))
    return _rank_and_cut(scored, max_files)


def select_readme_example_paths(
    paths: Sequence[RepositoryPath], scope: Sequence[str], max_files: int
) -> list[str]:
    """Cheap B-side minimal-example material: root README only."""

    scored: list[tuple[tuple[float, ...], str]] = []
    for item in paths:
        path = item.path
        if not in_scope(path, scope) or not _is_root_readme(path):
            continue
        name = _name(path)
        size = float(item.size) if item.size is not None else float(10**9)
        priority = 0 if name == "readme.md" else 1
        scored.append(((priority, size, path), path))
    return _rank_and_cut(scored, min(max_files, 2))


def select_deep_example_paths(
    paths: Sequence[RepositoryPath], scope: Sequence[str], max_files: int
) -> list[str]:
    """README, examples, lightweight docs and entry points for C."""

    scored: list[tuple[tuple[float, ...], str]] = []
    for item in paths:
        path = item.path
        if not in_scope(path, scope) or not is_text_candidate(path):
            continue
        low = path.lower()
        name = _name(path)
        root = _is_root(path)
        depth = low.count("/")
        size = float(item.size) if item.size is not None else float(10**9)
        suffix = PurePosixPath(name).suffix
        score: int | None = None

        if root and name == "readme.md":
            score = 0
        elif _is_root_readme(path):
            score = 1
        elif root and name == "pyproject.toml":
            score = 2
        elif root and name in {"setup.py", "setup.cfg"}:
            score = 3
        elif any(
            low.startswith(prefix) for prefix in ("examples/", "example/", "samples/")
        ):
            if name.startswith("readme"):
                score = 2
            elif suffix == ".py":
                score = 3
            elif suffix in {".md", ".rst", ".txt"}:
                score = 4
            else:
                score = 5
        elif low.startswith("docs/") and any(
            keyword in low
            for keyword in (
                "quickstart",
                "quick-start",
                "getting-started",
                "getting_started",
                "usage",
                "example",
                "tutorial",
                "minimal",
            )
        ):
            score = 3
        elif name == "__main__.py":
            score = 4

        if score is not None:
            scored.append(((score, depth, size, path), path))
    return _rank_and_cut(scored, max_files)


def select_issue_doc_paths(
    paths: Sequence[RepositoryPath], scope: Sequence[str], max_files: int
) -> list[str]:
    """README/FAQ/troubleshooting documents for D."""

    scored: list[tuple[tuple[float, ...], str]] = []
    for item in paths:
        path = item.path
        if not in_scope(path, scope) or not is_text_candidate(path):
            continue
        low = path.lower()
        name = _name(path)
        root = _is_root(path)
        size = float(item.size) if item.size is not None else float(10**9)
        score: int | None = None

        if root and name == "readme.md":
            score = 0
        elif (
            _is_root_readme(path)
            or root
            and name.startswith(
                (
                    "faq",
                    "troubleshoot",
                    "known-issues",
                    "known_issues",
                    "common-issues",
                    "common_issues",
                    "common-errors",
                    "common_errors",
                    "support",
                )
            )
        ):
            score = 1
        elif low.startswith("docs/") and any(
            keyword in name
            for keyword in (
                "faq",
                "troubleshoot",
                "common",
                "error",
                "problem",
                "known-issue",
                "known_issue",
                "debug",
            )
        ):
            score = 2
        elif root and name.startswith("contributing"):
            score = 4

        if score is not None:
            scored.append(((score, size, path), path))
    return _rank_and_cut(scored, max_files)


_ISSUE_TERMS = (
    "error",
    "exception",
    "traceback",
    "fail",
    "failure",
    "crash",
    "bug",
    "cannot",
    "can't",
    "doesn't work",
    "not work",
    "unable",
    "broken",
    "install",
    "import",
    "modulenotfounderror",
    "importerror",
    "version",
    "unsupported",
    "problem",
)


def rank_issues(
    issues: Sequence[RepositoryIssue], max_issues: int
) -> tuple[RepositoryIssue, ...]:
    """Pick a small set of problem-like Issues while preserving API order on ties."""

    if max_issues <= 0:
        return ()
    scored: list[tuple[int, int, RepositoryIssue]] = []
    for index, issue in enumerate(issues):
        text = f"{issue.title}\n{issue.body}".lower()
        hits = sum(1 for term in _ISSUE_TERMS if term in text)
        labels = {label.lower() for label in issue.labels}
        label_bonus = 2 if labels & {"bug", "question", "documentation"} else 0
        open_bonus = 1 if issue.state.lower() == "open" else 0
        score = hits * 3 + label_bonus + open_bonus
        scored.append((-score, index, issue))
    scored.sort(key=lambda item: (item[0], item[1]))
    return tuple(item[2] for item in scored[:max_issues])
