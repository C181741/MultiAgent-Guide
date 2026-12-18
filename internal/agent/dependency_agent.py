"""Node B: extract Python requirements, dependencies and install commands."""

from __future__ import annotations

from contracts.task import TaskAssignment, TaskType
from internal.repository import RepositoryReader

from .base import BaseWorkerAgent
from .materials import MaterialSet, select_dependency_paths


class DependencyAgent(BaseWorkerAgent):
    """The installation/dependency specialist (node B's primary task)."""

    task_types = (TaskType.INSTALL_DEPENDENCIES,)

    async def _collect(
        self, assignment: TaskAssignment, repository: RepositoryReader
    ) -> MaterialSet:
        warnings: list[str] = []
        paths = await repository.list_paths()
        if getattr(repository, "tree_truncated", False):
            warnings.append("GitHub tree response was truncated")
        selected = select_dependency_paths(
            paths, assignment.material_scope, self._config.github.max_files
        )
        documents = await self._read_files(repository, selected, warnings)
        if not documents:
            warnings.append("no dependency or installation document matched")
        return MaterialSet(documents=documents, warnings=warnings)

    def _role_instructions(self) -> str:
        return """你的角色是节点 B：安装与依赖专家。请从资料中提取“环境要求”和“安装步骤”所需事实。
需要覆盖（有则写，没有就明确写“仓库文档未说明”）：
1. Python 版本要求（例如 requires-python；只能引用资料原文，不要自行推断）。
2. 依赖声明：项目依赖清单或主要依赖；如果有可选依赖/开发依赖，可简要区分。
3. 文档给出的安装命令：必须逐字保留命令和关键参数，不要补全文档没写的步骤。
4. 系统级前置条件或安装注意事项（如果资料写明）。
输出 3 到 7 条中文 findings，每条只表达一个结论。依赖版本、命令等内容应尽量带对应资料引用。
区分“文档写明的版本要求”和“资料未说明”，不得把猜测当成项目要求。"""
