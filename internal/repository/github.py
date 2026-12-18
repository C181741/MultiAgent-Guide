"""GitHub reader that pins every file request to one commit SHA."""

from __future__ import annotations

import re
from typing import Self
from urllib.parse import quote, urlparse

import httpx

from .models import RepositoryFile, RepositoryIssue, RepositoryPath

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


class RepositoryError(RuntimeError):
    """A repository could not be listed, fetched, or decoded."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "REPOSITORY_ERROR",
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable


def parse_github_repository_url(url: str) -> tuple[str, str]:
    """Return ``(owner, repo)`` for a public GitHub repository URL."""

    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or parsed.netloc.lower() not in {
        "github.com",
        "www.github.com",
    }:
        raise RepositoryError(
            "Only public https://github.com/<owner>/<repo> URLs are supported",
            code="INVALID_REPOSITORY_URL",
        )

    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) != 2:
        raise RepositoryError(
            "Repository URL must point to <owner>/<repo> without extra path segments",
            code="INVALID_REPOSITORY_URL",
        )

    owner, repo = parts
    repo = repo.removesuffix(".git")
    if (
        not owner
        or not repo
        or owner in {".", ".."}
        or repo in {".", ".."}
        or not _SEGMENT_RE.fullmatch(owner)
        or not _SEGMENT_RE.fullmatch(repo)
    ):
        raise RepositoryError(
            "Invalid repository owner or name", code="INVALID_REPOSITORY_URL"
        )
    return owner, repo


class GitHubRepository:
    """Minimal async GitHub reader for the worker agents.

    - File reads use ``raw.githubusercontent.com`` at the assignment's commit.
    - Tree and Issue metadata use the GitHub REST API.
    - An optional token raises the API rate limit; public repositories work
      without one.
    """

    def __init__(
        self,
        repository_url: str,
        commit_sha: str,
        *,
        token: str | None = None,
        api_base_url: str = "https://api.github.com",
        raw_base_url: str = "https://raw.githubusercontent.com",
        web_base_url: str = "https://github.com",
        timeout_seconds: float = 20.0,
        max_file_bytes: int = 20_000,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.owner, self.repo = parse_github_repository_url(repository_url)
        normalized_sha = commit_sha.strip().lower()
        if not _SHA_RE.fullmatch(normalized_sha):
            raise RepositoryError(
                "commit_sha must be a full 40-character hexadecimal commit SHA",
                code="INVALID_COMMIT_SHA",
            )

        self.commit_sha = normalized_sha
        self._token = token.strip() if token else None
        self._api_base = api_base_url.rstrip("/")
        self._raw_base = raw_base_url.rstrip("/")
        self._web_base = web_base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._max_file_bytes = max_file_bytes
        self._client = client
        self._owns_client = client is None
        self._tree: tuple[RepositoryPath, ...] | None = None
        self.tree_truncated = False

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.repo}"

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self._timeout,
                follow_redirects=True,
                headers={"User-Agent": "MultiAgent-Guide-Worker/1.0"},
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
        self._client = None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    def _api_headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def permalink(self, path: str) -> str:
        encoded_path = quote(path.lstrip("/"), safe="/")
        return (
            f"{self._web_base}/{quote(self.owner, safe='')}/{quote(self.repo, safe='')}"
            f"/blob/{self.commit_sha}/{encoded_path}"
        )

    async def _request(
        self,
        url: str,
        *,
        params: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        client = await self._ensure_client()
        merged_headers = {"User-Agent": "MultiAgent-Guide-Worker/1.0"}
        if headers:
            merged_headers.update(headers)
        try:
            response = await client.get(url, params=params, headers=merged_headers)
        except httpx.TimeoutException as exc:
            raise RepositoryError(
                "GitHub request timed out", code="GITHUB_TIMEOUT", retryable=True
            ) from exc
        except httpx.HTTPError as exc:
            raise RepositoryError(
                "GitHub request failed", code="GITHUB_TRANSPORT_ERROR", retryable=True
            ) from exc

        if response.status_code >= 400:
            self._raise_http_error(response)
        return response

    @staticmethod
    def _raise_http_error(response: httpx.Response) -> None:
        status = response.status_code
        body = response.text[:500].lower()
        if status == 404:
            raise RepositoryError(
                "Repository, commit, or requested resource was not found (HTTP 404)",
                code="GITHUB_NOT_FOUND",
            )
        if status == 429 or (
            status == 403
            and (
                response.headers.get("x-ratelimit-remaining") == "0"
                or "rate limit" in body
            )
        ):
            raise RepositoryError(
                "GitHub API rate limit exceeded (HTTP 403/429)",
                code="GITHUB_RATE_LIMITED",
                retryable=True,
            )
        if status in {401, 403}:
            raise RepositoryError(
                f"GitHub denied access (HTTP {status})", code="GITHUB_ACCESS_DENIED"
            )
        if status >= 500:
            raise RepositoryError(
                f"GitHub is temporarily unavailable (HTTP {status})",
                code="GITHUB_UNAVAILABLE",
                retryable=True,
            )
        raise RepositoryError(
            f"GitHub request failed (HTTP {status})", code="GITHUB_REQUEST_FAILED"
        )

    async def list_paths(self) -> tuple[RepositoryPath, ...]:
        """List all files in the pinned commit's recursive Git tree."""

        if self._tree is not None:
            return self._tree
        url = (
            f"{self._api_base}/repos/{quote(self.owner, safe='')}/{quote(self.repo, safe='')}"
            f"/git/trees/{self.commit_sha}"
        )
        response = await self._request(
            url, params={"recursive": "1"}, headers=self._api_headers()
        )
        try:
            data = response.json()
        except ValueError as exc:
            raise RepositoryError(
                "GitHub tree response was not valid JSON", code="GITHUB_BAD_RESPONSE"
            ) from exc

        entries = data.get("tree") if isinstance(data, dict) else None
        if not isinstance(entries, list):
            raise RepositoryError(
                "GitHub tree response did not contain a file list",
                code="GITHUB_BAD_RESPONSE",
            )

        self.tree_truncated = bool(data.get("truncated", False))
        paths: list[RepositoryPath] = []
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("type") != "blob":
                continue
            path = entry.get("path")
            if not isinstance(path, str) or not path:
                continue
            size = entry.get("size")
            paths.append(
                RepositoryPath(path=path, size=size if isinstance(size, int) else None)
            )
        self._tree = tuple(paths)
        return self._tree

    async def read_file(self, path: str) -> RepositoryFile:
        """Read one text file at the pinned commit, truncating to the byte limit."""

        cleaned = path.lstrip("/")
        url = (
            f"{self._raw_base}/{quote(self.owner, safe='')}/{quote(self.repo, safe='')}"
            f"/{self.commit_sha}/{quote(cleaned, safe='/')}"
        )
        response = await self._request(url)
        raw = response.content
        truncated = len(raw) > self._max_file_bytes
        raw = raw[: self._max_file_bytes]
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError:
            content = raw.decode("utf-8", errors="replace")
        return RepositoryFile(
            path=cleaned,
            content=content,
            url=self.permalink(cleaned),
            truncated=truncated,
        )

    async def list_issues(self, *, limit: int = 20) -> tuple[RepositoryIssue, ...]:
        """Return up to ``limit`` recent issues, excluding pull requests."""

        if limit <= 0:
            return ()
        per_page = min(max(limit * 2, 10), 100)
        url = (
            f"{self._api_base}/repos/{quote(self.owner, safe='')}/{quote(self.repo, safe='')}"
            "/issues"
        )
        response = await self._request(
            url,
            params={
                "state": "all",
                "sort": "updated",
                "direction": "desc",
                "per_page": per_page,
            },
            headers=self._api_headers(),
        )
        try:
            data = response.json()
        except ValueError as exc:
            raise RepositoryError(
                "GitHub issues response was not valid JSON", code="GITHUB_BAD_RESPONSE"
            ) from exc
        if not isinstance(data, list):
            raise RepositoryError(
                "GitHub issues response was not a list", code="GITHUB_BAD_RESPONSE"
            )

        issues: list[RepositoryIssue] = []
        for item in data:
            if not isinstance(item, dict) or "pull_request" in item:
                continue
            number = item.get("number")
            if not isinstance(number, int):
                continue
            labels = tuple(
                str(label.get("name"))
                for label in item.get("labels", [])
                if isinstance(label, dict) and label.get("name")
            )
            issues.append(
                RepositoryIssue(
                    number=number,
                    title=str(item.get("title") or f"Issue #{number}"),
                    body=str(item.get("body") or "")[: self._max_file_bytes],
                    url=str(
                        item.get("html_url")
                        or f"{self._web_base}/{self.owner}/{self.repo}/issues/{number}"
                    ),
                    state=str(item.get("state") or "open"),
                    labels=labels,
                )
            )
            if len(issues) >= limit:
                break
        return tuple(issues)
