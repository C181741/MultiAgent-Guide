"""Node C (and B's low-cost bid): extract a minimal runnable example."""

from __future__ import annotations

from contracts.task import TaskAssignment, TaskType
from internal.repository import RepositoryReader

from .base import BaseWorkerAgent
from .materials import (
    MaterialSet,
    select_deep_example_paths,
    select_readme_example_paths,
)


class MinimalExampleAgent(BaseWorkerAgent):
    """Minimal-example specialist.

    ``deep=True`` is node C's higher-capability variant: it cross-checks
    README, examples and lightweight entry-point files.  ``deep=False`` is
    node B's cheaper variant that only reads the root README.
    """

    task_types = (TaskType.MINIMAL_EXAMPLE,)

    def __init__(self, *args: object, deep: bool = True, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._deep = deep

    async def _collect(
        self, assignment: TaskAssignment, repository: RepositoryReader
    ) -> MaterialSet:
        warnings: list[str] = []
        paths = await repository.list_paths()
        if getattr(repository, "tree_truncated", False):
            warnings.append("GitHub tree response was truncated")
        if self._deep:
            selected = select_deep_example_paths(
                paths, assignment.material_scope, self._config.github.max_files
            )
        else:
            selected = select_readme_example_paths(
                paths, assignment.material_scope, self._config.github.max_files
            )
        documents = await self._read_files(repository, selected, warnings)
        if not documents:
            warnings.append("no README or example document matched")
        return MaterialSet(documents=documents, warnings=warnings)

    def _role_instructions(self) -> str:
        if self._deep:
            return """你的角色是节点 C：最小示例专家。你拿到的是 README、examples/ 下的少量示例、相关快速开始文档以及项目入口配置（如 pyproject.toml / __main__.py）。
请提取“最小运行示例”所需事实：
1. 文档给出的最小运行命令、调用入口或示例脚本（命令/代码必须忠实于资料）。
2. 运行前需要满足的条件，例如需要先安装项目、进入哪个目录、需要哪些输入文件或环境变量。
3. 文档描述的预期输出或可观察到的运行结果。
4. 如果 examples 与 README 的说明不一致或只给出部分步骤，要明确指出来源差异，不要擅自合并成资料没有的命令。
5. 若资料没有说明运行命令、最小输入或预期输出，逐项写“仓库文档未说明”，不要猜测。
输出 3 到 7 条中文 findings；引用来源时优先指出对应的 README、example 文件或入口配置。"""
        return """你的角色是节点 B 的低成本最小示例提取路径。你只拿到了根目录 README，请直接从 README 已有的快速开始、安装或使用说明中提取最小示例信息。
需要覆盖：文档给出的最小运行命令或入口、运行前置条件、最小输入/示例文件、文档描述的预期输出。
必须忠实于 README 原文：不要分析你没有拿到的 examples 源码，不要补全或改写命令；README 没写的内容就明确写“仓库文档未说明”。
输出 2 到 6 条中文 findings，每条关键结论都尽量引用 README 的行号来源。"""
