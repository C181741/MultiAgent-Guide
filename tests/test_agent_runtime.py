import asyncio
import unittest
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from contracts.enums import MessageType
from contracts.message import Message
from contracts.task import Bid, TaskAnnouncement, TaskAssignment, TaskType
from contracts.task_result import Finding, ResultStatus, TaskResult
from internal.agent import AgentRuntime, WorkerConfig
from internal.protocol import PROTOCOL_VERSION
from internal.registry import NodeRegistry, NodeStatus
from internal.transport import TCPServer

ROOT = Path(__file__).resolve().parents[1]
SHA = "d" * 40
REPO = "https://github.com/acme/demo"


def make_message(
    kind: MessageType,
    *,
    sender: str = "coordinator",
    receiver: str = "agent-b",
    run_id: str | None = "run-1",
    task_id: str | None = None,
    subtask_id: str | None = None,
    payload: dict | None = None,
) -> Message:
    return Message(
        version=PROTOCOL_VERSION,
        message_id=str(uuid4()),
        type=kind,
        sender=sender,
        receiver=receiver,
        run_id=run_id,
        task_id=task_id,
        subtask_id=subtask_id,
        timestamp=datetime.now(UTC),
        payload=payload or {},
    )


class StubAgent:
    def __init__(
        self,
        name: str,
        *,
        log: list[str] | None = None,
        started: asyncio.Event | None = None,
        gate: asyncio.Event | None = None,
    ) -> None:
        self.name = name
        self.log = log
        self.started = started
        self.gate = gate
        self.assignments: list[TaskAssignment] = []

    async def execute(self, assignment: TaskAssignment) -> TaskResult:
        self.assignments.append(assignment)
        if self.log is not None:
            self.log.append(self.name)
        if self.started is not None:
            self.started.set()
        if self.gate is not None:
            await self.gate.wait()
        return TaskResult(
            task_id=assignment.task_id,
            subtask_id=assignment.subtask_id,
            agent_id="agent-b",
            status=ResultStatus.SUCCEEDED,
            findings=[Finding(id="f1", text=f"{self.name} completed", source_ids=[])],
            fetch_ms=11,
            model_ms=22,
        )


class AgentRuntimeIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.server = TCPServer("127.0.0.1", 0, io_timeout=2)
        self.registry = NodeRegistry(self.server)
        self.bids: asyncio.Queue[Message] = asyncio.Queue()
        self.results: asyncio.Queue[Message] = asyncio.Queue()
        self.errors: asyncio.Queue[Message] = asyncio.Queue()
        self.server.register_handler(MessageType.BID, self.bids.put)
        self.server.register_handler(MessageType.RESULT, self.results.put)
        self.server.register_handler(MessageType.ERROR, self.errors.put)
        self.addAsyncCleanup(self.server.close)
        await self.server.start()
        self.port = self.server.addresses[0][1]

    def config(self, role: str = "b") -> WorkerConfig:
        config = WorkerConfig.from_file(ROOT / "configs" / f"agent-{role}.json")
        return config.model_copy(
            update={
                "coordinator_host": "127.0.0.1",
                "coordinator_port": self.port,
                "connect_timeout_seconds": 1.0,
                "registration_timeout_seconds": 2.0,
                "io_timeout_seconds": 2.0,
                "reconnect_delay_seconds": 0.05,
            }
        )

    async def start_runtime(
        self, runtime: AgentRuntime
    ) -> tuple[AgentRuntime, asyncio.Task[None]]:
        task = asyncio.create_task(runtime.run())

        async def cleanup() -> None:
            runtime.stop()
            try:
                await asyncio.wait_for(task, timeout=3)
            except TimeoutError:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        self.addAsyncCleanup(cleanup)
        await runtime.wait_registered(timeout=3)
        return runtime, task

    async def wait_node_ready(self, node_id: str = "agent-b") -> None:
        for _ in range(200):
            node = self.registry.get_node(node_id)
            if node is not None and node.status == NodeStatus.READY:
                return
            await asyncio.sleep(0.01)
        self.fail(f"{node_id} did not become READY")

    async def test_registers_reports_capability_and_bids_only_supported_subtasks(self):
        runtime = AgentRuntime(
            self.config("b"),
            {
                TaskType.INSTALL_DEPENDENCIES: StubAgent("install"),
                TaskType.MINIMAL_EXAMPLE: StubAgent("minimal"),
            },
        )
        await self.start_runtime(runtime)
        await self.wait_node_ready()
        node = self.registry.get_node("agent-b")
        self.assertIsNotNone(node)
        self.assertEqual(node.name, "Installation & Dependencies Agent")
        self.assertEqual(
            set(node.capability.supported_tasks),
            {"INSTALL_DEPENDENCIES", "MINIMAL_EXAMPLE"},
        )

        announcement = TaskAnnouncement(
            task_id="task-1",
            repository_url=REPO,
            repository_ref="main",
            preference="cost_first",
            weights={"capability": 0.3, "price": 0.7},
            bid_window_ms=2000,
            subtasks=[
                {
                    "subtask_id": "sub-install",
                    "task_type": "INSTALL_DEPENDENCIES",
                },
                {
                    "subtask_id": "sub-minimal",
                    "task_type": "MINIMAL_EXAMPLE",
                },
                {
                    "subtask_id": "sub-issues",
                    "task_type": "COMMON_ISSUES",
                },
            ],
        )
        await self.server.send(
            make_message(
                MessageType.TASK_ANNOUNCE,
                task_id="task-1",
                payload=announcement.model_dump(mode="json"),
            )
        )

        bids = [await asyncio.wait_for(self.bids.get(), 2) for _ in range(2)]
        by_subtask = {message.subtask_id: message for message in bids}
        self.assertEqual(set(by_subtask), {"sub-install", "sub-minimal"})
        self.assertNotIn("sub-issues", by_subtask)
        for message in bids:
            self.assertEqual(message.type, MessageType.BID)
            self.assertEqual(
                (message.sender, message.receiver), ("agent-b", "coordinator")
            )
            self.assertEqual((message.run_id, message.task_id), ("run-1", "task-1"))
            bid = Bid.model_validate(message.payload)
            self.assertEqual(bid.subtask_id, message.subtask_id)

        install_bid = Bid.model_validate(by_subtask["sub-install"].payload)
        self.assertEqual((install_bid.capability_score, install_bid.quote), (95, 20))
        minimal_bid = Bid.model_validate(by_subtask["sub-minimal"].payload)
        self.assertEqual((minimal_bid.capability_score, minimal_bid.quote), (70, 15))

        # A repeated announcement on the same connection must not create duplicate bids.
        await self.server.send(
            make_message(
                MessageType.TASK_ANNOUNCE,
                task_id="task-1",
                payload=announcement.model_dump(mode="json"),
            )
        )
        with self.assertRaises(TimeoutError):
            await asyncio.wait_for(self.bids.get(), 0.2)

    async def test_assignments_are_queued_and_returned_as_ordered_result_messages(self):
        release = asyncio.Event()
        started = asyncio.Event()
        order: list[str] = []
        install_agent = StubAgent("install", log=order, started=started, gate=release)
        minimal_agent = StubAgent("minimal", log=order)
        runtime = AgentRuntime(
            self.config("b"),
            {
                TaskType.INSTALL_DEPENDENCIES: install_agent,
                TaskType.MINIMAL_EXAMPLE: minimal_agent,
            },
        )
        await self.start_runtime(runtime)
        await self.wait_node_ready()

        first = TaskAssignment(
            task_id="task-1",
            subtask_id="sub-install",
            task_type=TaskType.INSTALL_DEPENDENCIES,
            repository_url=REPO,
            commit_sha=SHA,
            description="安装依赖分析",
            material_scope=["README.md", "pyproject.toml"],
            timeout_seconds=30,
        )
        second = TaskAssignment(
            task_id="task-1",
            subtask_id="sub-minimal",
            task_type=TaskType.MINIMAL_EXAMPLE,
            repository_url=REPO,
            commit_sha=SHA,
            description="最小示例分析",
            material_scope=["README.md", "examples/**"],
            timeout_seconds=30,
        )
        await self.server.send(
            make_message(
                MessageType.ASSIGN,
                task_id="task-1",
                subtask_id="sub-install",
                payload=first.model_dump(mode="json"),
            )
        )
        await asyncio.wait_for(started.wait(), 2)
        self.assertEqual(order, ["install"])

        # The first assignment is still blocked, but the receive loop must accept the second.
        await self.server.send(
            make_message(
                MessageType.ASSIGN,
                task_id="task-1",
                subtask_id="sub-minimal",
                payload=second.model_dump(mode="json"),
            )
        )
        for _ in range(100):
            if runtime._queue.qsize() == 1:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(runtime._queue.qsize(), 1)
        self.assertEqual(order, ["install"])
        self.assertEqual(minimal_agent.assignments, [])
        release.set()

        messages = [await asyncio.wait_for(self.results.get(), 2) for _ in range(2)]
        self.assertEqual(order, ["install", "minimal"])
        self.assertEqual(
            [message.subtask_id for message in messages], ["sub-install", "sub-minimal"]
        )
        for message, expected in zip(messages, (first, second), strict=True):
            self.assertEqual(message.type, MessageType.RESULT)
            self.assertEqual(
                (message.sender, message.receiver), ("agent-b", "coordinator")
            )
            self.assertEqual(message.run_id, "run-1")
            self.assertEqual(
                (message.task_id, message.subtask_id),
                (expected.task_id, expected.subtask_id),
            )
            result = TaskResult.model_validate(message.payload)
            self.assertEqual(result.status, ResultStatus.SUCCEEDED)
            self.assertEqual(result.agent_id, "agent-b")
            self.assertEqual((result.fetch_ms, result.model_ms), (11, 22))

        self.assertEqual(install_agent.assignments, [first])
        self.assertEqual(minimal_agent.assignments, [second])
        texts = {
            result.findings[0].text
            for result in map(
                TaskResult.model_validate, [message.payload for message in messages]
            )
        }
        self.assertEqual(texts, {"install completed", "minimal completed"})

    async def test_malformed_assignment_is_rejected_with_failed_result(self):
        runtime = AgentRuntime(
            self.config("b"),
            {
                TaskType.INSTALL_DEPENDENCIES: StubAgent("install"),
                TaskType.MINIMAL_EXAMPLE: StubAgent("minimal"),
            },
        )
        await self.start_runtime(runtime)
        await self.wait_node_ready()
        await self.server.send(
            make_message(
                MessageType.ASSIGN,
                task_id="task-bad",
                subtask_id="sub-bad",
                payload={
                    "task_id": "task-bad",
                    "subtask_id": "sub-bad",
                    "task_type": "INSTALL_DEPENDENCIES",
                },
            )
        )
        message = await asyncio.wait_for(self.results.get(), 2)
        result = TaskResult.model_validate(message.payload)
        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertEqual(result.error.code, "INVALID_ASSIGNMENT")
        self.assertEqual((message.task_id, message.subtask_id), ("task-bad", "sub-bad"))


if __name__ == "__main__":
    unittest.main()
