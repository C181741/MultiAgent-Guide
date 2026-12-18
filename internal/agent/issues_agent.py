"""Node D: summarize FAQ/troubleshooting docs and a few public Issues."""

from __future__ import annotations

from contracts.task import TaskAssignment, TaskType
from internal.repository import RepositoryError, RepositoryIssue, RepositoryReader

from .base import BaseWorkerAgent
from .materials import (
    MaterialSet,
    SourceDocument,
    rank_issues,
    select_issue_doc_paths,
)


class CommonIssuesAgent(BaseWorkerAgent):
    """Common-problems specialist (node D)."""

    task_types = (TaskType.COMMON_ISSUES,)

    async def _collect(
        self, assignment: TaskAssignment, repository: RepositoryReader
    ) -> MaterialSet:
        warnings: list[str] = []
        documents: list[SourceDocument] = []
        budget = self._config.github.max_total_chars
        used = 0

        try:
            paths = await repository.list_paths()
        except RepositoryError as exc:
            warnings.append(f"repository tree unavailable: {exc.code}")
            paths = ()

        if paths:
            if getattr(repository, "tree_truncated", False):
                warnings.append("GitHub tree response was truncated")
            selected = select_issue_doc_paths(
                paths, assignment.material_scope, self._config.github.max_files
            )
            documents = await self._read_files(repository, selected, warnings)
            used = sum(len(document.content) for document in documents)

        issue_limit = self._config.github.max_issues
        issues: tuple[RepositoryIssue, ...] = ()
        if issue_limit > 0:
            try:
                issues = await repository.list_issues(limit=max(issue_limit * 4, 10))
            except RepositoryError as exc:
                warnings.append(f"GitHub Issues unavailable: {exc.code}")

        for index, issue in enumerate(rank_issues(issues, issue_limit), start=1):
            remaining = budget - used
            if remaining <= 0:
                warnings.append("total material budget reached before all Issues")
                break
            issue_text = (
                f"Issue #{issue.number}: {issue.title}\n"
                f"State: {issue.state}\n"
                f"Labels: {', '.join(issue.labels) if issue.labels else '(none)'}\n\n"
                f"{issue.body.strip() or '(no body)'}"
            )
            truncated = len(issue_text) > remaining
            if truncated:
                issue_text = issue_text[:remaining]
                warnings.append(f"Issue #{issue.number}: truncated by material budget")
            documents.append(
                SourceDocument(
                    source_id=f"I{index}",
                    title=f"Issue #{issue.number}: {issue.title}",
                    url=issue.url,
                    default_locator=f"Issue #{issue.number}",
                    content=issue_text,
                    kind="issue",
                    truncated=truncated,
                )
            )
            used += len(issue_text)

        if not documents:
            warnings.append("no FAQ, troubleshooting document, or Issue available")
        return MaterialSet(documents=documents, warnings=warnings)

    def _role_instructions(self) -> str:
        return """你的角色是节点 D：常见问题专家。资料包括 README/FAQ/故障排查文档，以及少量公开 GitHub Issues。
请提取“常见问题”所需事实，优先选择对首次使用者最有代表性的 2 到 6 个问题：
1. 每条尽量说明：错误现象、适用条件/触发环境、资料给出的处理办法。
2. FAQ/项目文档与用户 Issue 必须区分：Issue 是用户报告，不一定经过维护者确认；应写“有用户报告……”而不要写成官方结论。
3. 如果问题没有给出确认的解决办法，明确写“该 Issue 未给出确认的解决办法”或“文档未说明解决办法”，不要猜。
4. 每个问题尽量给出对应资料引用；有错误原文、命令或版本条件时优先保留原文。
输出 2 到 6 条中文 findings，每条聚焦一个错误现象，不要编造不存在的 FAQ 或 Issue。"""
