import unittest

import httpx

from internal.repository import (
    GitHubRepository,
    RepositoryError,
    parse_github_repository_url,
)

SHA = "b" * 40


class GitHubRepositoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests: list[httpx.Request] = []
        self.http = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        self.addAsyncCleanup(self.http.aclose)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.host == "api.test" and request.url.path.endswith(
            "/git/trees/" + SHA
        ):
            return httpx.Response(
                200,
                json={
                    "sha": SHA,
                    "tree": [
                        {"path": "README.md", "type": "blob", "size": 11},
                        {"path": "src", "type": "tree"},
                        {"path": "examples/demo.py", "type": "blob", "size": 12},
                    ],
                    "truncated": False,
                },
            )
        if request.url.host == "raw.test" and request.url.path.endswith("/README.md"):
            return httpx.Response(200, content=b"hello world")
        if request.url.host == "api.test" and request.url.path.endswith("/issues"):
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 1,
                        "title": "PR",
                        "body": "",
                        "html_url": "https://web.test/pr/1",
                        "pull_request": {},
                    },
                    {
                        "number": 2,
                        "title": "ImportError",
                        "body": "traceback",
                        "state": "open",
                        "labels": [{"name": "bug"}],
                        "html_url": "https://web.test/issues/2",
                    },
                    {
                        "number": 3,
                        "title": "Second",
                        "body": "body",
                        "state": "closed",
                        "labels": [],
                        "html_url": "https://web.test/issues/3",
                    },
                    {
                        "number": 4,
                        "title": "Third",
                        "body": "body",
                        "state": "open",
                        "labels": [],
                        "html_url": "https://web.test/issues/4",
                    },
                ],
            )
        return httpx.Response(404, json={"message": "Not Found"})

    def make_repo(self, *, max_file_bytes: int = 10) -> GitHubRepository:
        return GitHubRepository(
            "https://github.com/acme/demo",
            SHA,
            token="secret-token",
            api_base_url="https://api.test",
            raw_base_url="https://raw.test",
            web_base_url="https://web.test",
            max_file_bytes=max_file_bytes,
            client=self.http,
        )

    async def test_lists_pinned_tree_and_reads_truncated_file(self):
        repo = self.make_repo()
        paths = await repo.list_paths()
        self.assertEqual(
            [(item.path, item.size) for item in paths],
            [("README.md", 11), ("examples/demo.py", 12)],
        )
        self.assertFalse(repo.tree_truncated)

        file = await repo.read_file("README.md")
        self.assertEqual(file.content, "hello worl")
        self.assertTrue(file.truncated)
        self.assertEqual(file.path, "README.md")
        self.assertEqual(file.url, f"https://web.test/acme/demo/blob/{SHA}/README.md")
        self.assertEqual(
            repo.permalink("examples/demo.py"),
            f"https://web.test/acme/demo/blob/{SHA}/examples/demo.py",
        )

        await repo.list_paths()
        tree_requests = [
            request for request in self.requests if "/git/trees/" in request.url.path
        ]
        self.assertEqual(len(tree_requests), 1)
        self.assertEqual(tree_requests[0].url.params["recursive"], "1")
        self.assertEqual(
            tree_requests[0].headers["authorization"], "Bearer secret-token"
        )
        raw_request = next(
            request for request in self.requests if request.url.host == "raw.test"
        )
        self.assertEqual(raw_request.url.path, f"/acme/demo/{SHA}/README.md")

    async def test_http_errors_are_classified(self):
        cases = [
            (403, {"x-ratelimit-remaining": "0"}, "GITHUB_RATE_LIMITED", True),
            (404, {}, "GITHUB_NOT_FOUND", False),
            (500, {}, "GITHUB_UNAVAILABLE", True),
        ]
        for status, headers, code, retryable in cases:
            with self.subTest(status=status):
                client = httpx.AsyncClient(
                    transport=httpx.MockTransport(
                        lambda request, s=status, h=headers: httpx.Response(
                            s, headers=h
                        )
                    )
                )
                try:
                    repo = GitHubRepository(
                        "https://github.com/acme/demo",
                        SHA,
                        api_base_url="https://api.test",
                        raw_base_url="https://raw.test",
                        client=client,
                    )
                    with self.assertRaises(RepositoryError) as failure:
                        await repo.list_paths()
                    self.assertEqual(failure.exception.code, code)
                    self.assertEqual(failure.exception.retryable, retryable)
                finally:
                    await client.aclose()

    async def test_issues_exclude_pull_requests_and_respect_limit(self):
        repo = self.make_repo(max_file_bytes=1000)
        issues = await repo.list_issues(limit=2)
        self.assertEqual([issue.number for issue in issues], [2, 3])
        self.assertEqual(issues[0].title, "ImportError")
        self.assertEqual(issues[0].labels, ("bug",))
        self.assertEqual(issues[0].url, "https://web.test/issues/2")
        request = next(
            request for request in self.requests if request.url.path.endswith("/issues")
        )
        self.assertEqual(request.url.params["state"], "all")
        self.assertEqual(request.headers.get("authorization"), "Bearer secret-token")


class RepositoryUrlTests(unittest.TestCase):
    def test_accepts_common_github_urls(self):
        for url in (
            "https://github.com/acme/demo",
            "https://github.com/acme/demo/",
            "https://www.github.com/acme/demo.git",
            "http://github.com/acme/demo",
        ):
            with self.subTest(url=url):
                self.assertEqual(parse_github_repository_url(url), ("acme", "demo"))

    def test_rejects_non_repository_urls(self):
        for url in (
            "https://gitlab.com/acme/demo",
            "https://github.com/acme",
            "https://github.com/acme/demo/tree/main",
            "https://github.com/../demo",
            "not-a-url",
        ):
            with self.subTest(url=url), self.assertRaises(RepositoryError) as failure:
                parse_github_repository_url(url)
            self.assertEqual(failure.exception.code, "INVALID_REPOSITORY_URL")

    def test_commit_must_be_full_sha(self):
        with self.assertRaises(RepositoryError) as failure:
            GitHubRepository("https://github.com/acme/demo", "main")
        self.assertEqual(failure.exception.code, "INVALID_COMMIT_SHA")


if __name__ == "__main__":
    unittest.main()
