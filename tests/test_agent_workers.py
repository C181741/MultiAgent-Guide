import unittest
from pathlib import Path

from contracts.task import TaskAssignment, TaskType
from contracts.task_result import ResultStatus
from internal.agent import WorkerConfig, create_agents
from internal.llm import LLMError
from internal.repository import (
    RepositoryError,
    RepositoryFile,
    RepositoryIssue,
    RepositoryPath,
)

ROOT = Path(__file__).resolve().parents[1]
SHA = "c" * 40
REPO = "https://github.com/acme/demo"


def load_config(role: str) -> WorkerConfig:
    return WorkerConfig.from_file(ROOT / "configs" / f"agent-{role}.json")


def make_task(task_type: TaskType, *, scope: list[str] | None = None) -> TaskAssignment:
    return TaskAssignment(
        task_id="task-1",
        subtask_id="sub-1",
        task_type=task_type,
        repository_url=REPO,
        commit_sha=SHA,
        material_scope=scope or [],
    )


class FakeRepository:
    def __init__(
        self,
        paths: list[RepositoryPath],
        files: dict[str, str],
        *,
        issues: tuple[RepositoryIssue, ...] = (),
        list_error: RepositoryError | None = None,
        issue_error: RepositoryError | None = None,
        truncated_files: set[str] | None = None,
    ) -> None:
        self._paths = paths
        self._files = files
        self._issues = issues
        self._list_error = list_error
        self._issue_error = issue_error
        self._truncated_files = truncated_files or set()
        self.requested_files: list[str] = []
        self.issue_requests: list[int] = []
        self.closed = False
        self.tree_truncated = False

    async def list_paths(self) -> tuple[RepositoryPath, ...]:
        if self._list_error is not None:
            raise self._list_error
        return tuple(self._paths)

    async def read_file(self, path: str) -> RepositoryFile:
        self.requested_files.append(path)
        if path not in self._files:
            raise RepositoryError("not found", code="GITHUB_NOT_FOUND")
        return RepositoryFile(
            path=path,
            content=self._files[path],
            url=f"{REPO}/blob/{SHA}/{path}",
            truncated=path in self._truncated_files,
        )

    async def list_issues(self, *, limit: int = 20) -> tuple[RepositoryIssue, ...]:
        self.issue_requests.append(limit)
        if self._issue_error is not None:
            raise self._issue_error
        return self._issues[:limit]

    async def aclose(self) -> None:
        self.closed = True


class FakeLLM:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    async def complete_json(self, *, system_prompt: str, user_prompt: str) -> dict:
        self.calls.append((system_prompt, user_prompt))
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def finding(text: str, source_id: str, locator: str = "L1-L2") -> dict:
    return {
        "findings": [
            {"text": text, "citations": [{"source_id": source_id, "locator": locator}]}
        ]
    }


class WorkerAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_b_install_prompt_and_citation_to_permalink(self):
        config = load_config("b")
        repo = FakeRepository(
            [
                RepositoryPath("README.md", 120),
                RepositoryPath("pyproject.toml", 150),
                RepositoryPath("requirements.txt", 20),
                RepositoryPath("docs/installation.md", 80),
                RepositoryPath("LICENSE", 50),
                RepositoryPath("examples/basic.py", 30),
            ],
            {
                "README.md": "# Demo\n## Installation\npip install -e .\n",
                "pyproject.toml": "[project]\nrequires-python = '>=3.10'\ndependencies = ['httpx']\n",
                "requirements.txt": "httpx==0.29.0\n",
                "docs/installation.md": "# Install\nUse a virtual environment.\n",
            },
        )
        llm = FakeLLM(
            [
                {
                    "findings": [
                        {
                            "text": "项目要求 Python >= 3.10",
                            "citations": [{"source_id": "S2", "locator": "L2-L2"}],
                        },
                        {
                            "text": "README 给出的安装命令是 pip install -e .",
                            "citations": [{"source_id": "S1", "locator": "L4-L4"}],
                        },
                    ]
                }
            ]
        )
        agent = create_agents(config, llm, lambda _url, _sha: repo)[
            TaskType.INSTALL_DEPENDENCIES
        ]
        result = await agent.execute(make_task(TaskType.INSTALL_DEPENDENCIES))

        self.assertEqual(result.status, ResultStatus.SUCCEEDED)
        self.assertEqual(result.agent_id, "agent-b")
        self.assertEqual(result.task_id, "task-1")
        self.assertEqual(result.subtask_id, "sub-1")
        self.assertEqual(len(result.findings), 2)
        self.assertEqual(result.findings[0].source_ids, ["e1"])
        self.assertEqual(result.sources[0].source, f"{REPO}/blob/{SHA}/pyproject.toml")
        self.assertEqual(result.sources[0].locator, "L2-L2")
        self.assertEqual(result.sources[1].source, f"{REPO}/blob/{SHA}/README.md")
        self.assertIsInstance(result.fetch_ms, int)
        self.assertGreaterEqual(result.fetch_ms, 0)
        self.assertGreaterEqual(result.model_ms, 0)
        self.assertIsNone(result.error)
        self.assertTrue(repo.closed)
        self.assertEqual(
            repo.requested_files,
            ["README.md", "pyproject.toml", "requirements.txt", "docs/installation.md"],
        )
        system_prompt, user_prompt = llm.calls[0]
        self.assertIn("安装与依赖专家", system_prompt)
        self.assertIn(f"固定 commit：{SHA}", user_prompt)
        self.assertIn("[资料 S1] 文件: README.md", user_prompt)
        self.assertIn("[资料 S2] 文件: pyproject.toml", user_prompt)

    async def test_b_and_c_use_different_minimal_example_material(self):
        paths = [
            RepositoryPath("README.md", 500),
            RepositoryPath("pyproject.toml", 200),
            RepositoryPath("examples/minimal.py", 150),
            RepositoryPath("src/demo/__main__.py", 80),
        ]
        files = {
            "README.md": "# Demo\n## Quickstart\n`python examples/minimal.py`\n",
            "pyproject.toml": "[project.scripts]\ndemo = 'demo:main'\n",
            "examples/minimal.py": "from demo import main\nmain()\n",
            "src/demo/__main__.py": "print('hello')\n",
        }
        response = finding("按 README 运行最小示例", "S1")

        repo_c = FakeRepository(paths, files)
        llm_c = FakeLLM([response])
        agent_c = create_agents(load_config("c"), llm_c, lambda _url, _sha: repo_c)[
            TaskType.MINIMAL_EXAMPLE
        ]
        result_c = await agent_c.execute(make_task(TaskType.MINIMAL_EXAMPLE))

        repo_b = FakeRepository(paths, files)
        llm_b = FakeLLM([response])
        agent_b = create_agents(load_config("b"), llm_b, lambda _url, _sha: repo_b)[
            TaskType.MINIMAL_EXAMPLE
        ]
        result_b = await agent_b.execute(make_task(TaskType.MINIMAL_EXAMPLE))

        self.assertEqual(result_c.status, ResultStatus.SUCCEEDED)
        self.assertEqual(result_b.status, ResultStatus.SUCCEEDED)
        self.assertEqual(result_c.agent_id, "agent-c")
        self.assertEqual(result_b.agent_id, "agent-b")
        self.assertIn("examples/minimal.py", repo_c.requested_files)
        self.assertIn("src/demo/__main__.py", repo_c.requested_files)
        self.assertIn("pyproject.toml", repo_c.requested_files)
        self.assertEqual(repo_b.requested_files, ["README.md"])
        self.assertIn("[资料 S3] 文件: examples/minimal.py", llm_c.calls[0][1])
        self.assertNotIn("[资料 S2] 文件: examples/minimal.py", llm_b.calls[0][1])
        self.assertIn("最小示例专家", llm_c.calls[0][0])
        self.assertIn("低成本", llm_b.calls[0][0])

    async def test_d_combines_troubleshooting_docs_and_public_issues(self):
        config = load_config("d")
        repo = FakeRepository(
            [
                RepositoryPath("README.md", 300),
                RepositoryPath("FAQ.md", 200),
                RepositoryPath("docs/troubleshooting.md", 300),
                RepositoryPath("docs/api.md", 500),
                RepositoryPath("examples/basic.py", 30),
            ],
            {
                "README.md": "# Demo\nKnown issues: see FAQ.\n",
                "FAQ.md": "# FAQ\nQ: import fails?\nA: install first.\n",
                "docs/troubleshooting.md": "# Troubleshooting\nImportError: run pip install -e .\n",
            },
            issues=(
                RepositoryIssue(
                    1,
                    "Feature request",
                    "Please add X",
                    "https://github.com/acme/demo/issues/1",
                    "open",
                    ("enhancement",),
                ),
                RepositoryIssue(
                    2,
                    "ImportError when installing",
                    "ModuleNotFoundError after pip install",
                    "https://github.com/acme/demo/issues/2",
                    "open",
                    ("bug",),
                ),
                RepositoryIssue(
                    3,
                    "Crash on startup",
                    "It crashes",
                    "https://github.com/acme/demo/issues/3",
                    "closed",
                ),
            ),
        )
        llm = FakeLLM(
            [
                {
                    "findings": [
                        {
                            "text": "有用户报告安装后出现 ImportError/ModuleNotFoundError。",
                            "citations": [{"source_id": "I1", "locator": "L1-L5"}],
                        },
                        {
                            "text": "排查文档建议先执行 pip install -e .。",
                            "citations": [{"source_id": "S3", "locator": "L2-L2"}],
                        },
                    ]
                }
            ]
        )
        agent = create_agents(config, llm, lambda _url, _sha: repo)[
            TaskType.COMMON_ISSUES
        ]
        result = await agent.execute(make_task(TaskType.COMMON_ISSUES))

        self.assertEqual(result.status, ResultStatus.SUCCEEDED)
        self.assertEqual(result.agent_id, "agent-d")
        issue_source = next(source for source in result.sources if source.id == "e1")
        self.assertEqual(issue_source.source, "https://github.com/acme/demo/issues/2")
        self.assertEqual(issue_source.locator, "L1-L5")
        self.assertEqual(result.findings[0].source_ids, ["e1"])
        self.assertNotIn("docs/api.md", repo.requested_files)
        self.assertNotIn("examples/basic.py", repo.requested_files)
        self.assertEqual(len(repo.issue_requests), 1)
        user_prompt = llm.calls[0][1]
        self.assertIn(
            "[资料 I1] Issue: Issue #2: ImportError when installing", user_prompt
        )
        self.assertIn("[资料 S3] 文件: docs/troubleshooting.md", user_prompt)
        self.assertIn("常见问题专家", llm.calls[0][0])

    async def test_d_degrades_to_partial_when_issues_are_unavailable(self):
        repo = FakeRepository(
            [RepositoryPath("README.md", 100)],
            {"README.md": "# Demo\n## FAQ\nKnown issue.\n"},
            issue_error=RepositoryError(
                "rate limit", code="GITHUB_RATE_LIMITED", retryable=True
            ),
        )
        llm = FakeLLM([finding("仓库文档没有说明更多常见问题", "S1")])
        agent = create_agents(load_config("d"), llm, lambda _url, _sha: repo)[
            TaskType.COMMON_ISSUES
        ]
        result = await agent.execute(make_task(TaskType.COMMON_ISSUES))
        self.assertEqual(result.status, ResultStatus.PARTIAL)
        self.assertEqual(len(result.findings), 1)
        self.assertIsNone(result.error)
        self.assertTrue(repo.issue_requests)

    async def test_invalid_citation_is_retried_with_correction_feedback(self):
        repo = FakeRepository(
            [RepositoryPath("README.md", 100)],
            {"README.md": "# Demo\n## Installation\npip install demo\n"},
        )
        llm = FakeLLM(
            [
                finding("错误的引用", "S99"),
                finding("README 给出 pip install demo", "S1", "L3-L3"),
            ]
        )
        agent = create_agents(load_config("c"), llm, lambda _url, _sha: repo)[
            TaskType.MINIMAL_EXAMPLE
        ]
        result = await agent.execute(make_task(TaskType.MINIMAL_EXAMPLE))
        self.assertEqual(result.status, ResultStatus.SUCCEEDED)
        self.assertEqual(len(llm.calls), 2)
        self.assertIn("上一次输出无效", llm.calls[1][1])
        self.assertIn("S99", llm.calls[1][1])
        self.assertEqual(result.sources[0].source, f"{REPO}/blob/{SHA}/README.md")

    async def test_persistently_invalid_citations_return_failed_result(self):
        repo = FakeRepository(
            [RepositoryPath("README.md", 100)],
            {"README.md": "# Demo\n"},
        )
        llm = FakeLLM([finding("坏引用一", "S99"), finding("坏引用二", "S98")])
        agent = create_agents(load_config("c"), llm, lambda _url, _sha: repo)[
            TaskType.MINIMAL_EXAMPLE
        ]
        result = await agent.execute(make_task(TaskType.MINIMAL_EXAMPLE))
        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertEqual(result.error.code, "INVALID_MODEL_OUTPUT")
        self.assertTrue(result.error.retryable)
        self.assertEqual(result.findings, [])
        self.assertEqual(result.sources, [])
        self.assertEqual(len(llm.calls), 2)

    async def test_findings_without_citations_are_allowed_for_undocumented_items(self):
        repo = FakeRepository(
            [RepositoryPath("README.md", 100)],
            {"README.md": "# Demo\nA small library.\n"},
        )
        llm = FakeLLM(
            [{"findings": [{"text": "仓库文档未说明最小运行命令。", "citations": []}]}]
        )
        agent = create_agents(load_config("c"), llm, lambda _url, _sha: repo)[
            TaskType.MINIMAL_EXAMPLE
        ]
        result = await agent.execute(make_task(TaskType.MINIMAL_EXAMPLE))
        self.assertEqual(result.status, ResultStatus.SUCCEEDED)
        self.assertEqual(result.findings[0].source_ids, [])
        self.assertEqual(result.sources, [])

    async def test_repository_error_returns_failed_without_calling_model(self):
        repo = FakeRepository(
            [],
            {},
            list_error=RepositoryError(
                "rate limited", code="GITHUB_RATE_LIMITED", retryable=True
            ),
        )
        llm = FakeLLM([])
        agent = create_agents(load_config("b"), llm, lambda _url, _sha: repo)[
            TaskType.INSTALL_DEPENDENCIES
        ]
        result = await agent.execute(make_task(TaskType.INSTALL_DEPENDENCIES))
        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertEqual(result.error.code, "GITHUB_RATE_LIMITED")
        self.assertTrue(result.error.retryable)
        self.assertEqual(llm.calls, [])
        self.assertGreaterEqual(result.fetch_ms, 0)
        self.assertEqual(result.model_ms, 0)
        self.assertTrue(repo.closed)

    async def test_llm_error_returns_failed_with_timings(self):
        repo = FakeRepository(
            [RepositoryPath("README.md", 100)],
            {"README.md": "# Demo\n### Install\npip install demo\n"},
        )
        llm = FakeLLM(
            [LLMError("upstream timeout", code="LLM_TIMEOUT", retryable=True)]
        )
        agent = create_agents(load_config("b"), llm, lambda _url, _sha: repo)[
            TaskType.INSTALL_DEPENDENCIES
        ]
        result = await agent.execute(make_task(TaskType.INSTALL_DEPENDENCIES))
        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertEqual(result.error.code, "LLM_TIMEOUT")
        self.assertTrue(result.error.retryable)
        self.assertEqual(result.findings, [])
        self.assertGreaterEqual(result.fetch_ms, 0)
        self.assertGreaterEqual(result.model_ms, 0)


if __name__ == "__main__":
    unittest.main()
