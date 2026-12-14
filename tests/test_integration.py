import asyncio
import unittest
from datetime import datetime, timezone
from uuid import uuid4

from internal.protocol import PROTOCOL_VERSION, Message, MessageType, encode_message, read_message
from internal.registry import NodeRegistry, NodeStatus
from internal.transport import TCPClient, TCPServer

COORDINATOR = "coordinator"
AGENTS = {
    "agent-analyst": "REPOSITORY_ANALYSIS",
    "agent-deployment": "DEPLOYMENT_PLANNING",
    "agent-support": "USAGE_GUIDANCE",
}


def message(
    kind: MessageType,
    sender: str,
    receiver: str,
    payload: dict,
    *,
    run_id: str | None = None,
    task_id: str | None = None,
) -> Message:
    return Message(
        version=PROTOCOL_VERSION,
        message_id=str(uuid4()),
        type=kind,
        sender=sender,
        receiver=receiver,
        run_id=run_id,
        task_id=task_id,
        timestamp=datetime.now(timezone.utc),
        payload=payload,
    )


def registration(node_id: str) -> Message:
    return message(MessageType.REGISTER, node_id, COORDINATOR, {
        "node_id": node_id, "role": "AGENT", "name": node_id, "agent_version": "1.0",
    })


def capability_report(node_id: str, task_type: str) -> Message:
    return message(MessageType.CAPABILITY_REPORT, node_id, COORDINATOR, {
        "agent_id": node_id,
        "name": node_id,
        "description": "提供项目使用指导",
        "supported_tasks": [task_type],
    })


class CoordinatorIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.server = TCPServer("127.0.0.1", 0, io_timeout=5)
        self.registry = NodeRegistry(self.server)
        self.heartbeats: asyncio.Queue[Message] = asyncio.Queue()
        self.acceptances: asyncio.Queue[Message] = asyncio.Queue()
        self.results: asyncio.Queue[Message] = asyncio.Queue()
        self.started: asyncio.Queue[Message] = asyncio.Queue()
        self.release_tasks = asyncio.Event()
        self.server.register_handler(MessageType.HEARTBEAT, self.heartbeats.put)
        self.server.register_handler(MessageType.TASK_ACCEPTED, self.acceptances.put)
        self.server.register_handler(MessageType.TASK_RESULT, self.results.put)
        self.addAsyncCleanup(self.server.close)
        await self.server.start()

    async def connect_agent(self, node_id: str, task_type: str) -> TCPClient:
        client = TCPClient(*self.server.addresses[0], node_id=node_id, connect_timeout=5, io_timeout=5)
        self.addAsyncCleanup(client.close)
        acknowledgements: asyncio.Queue[Message] = asyncio.Queue()

        async def execute(task: Message) -> None:
            await client.send(message(MessageType.TASK_ACCEPTED, node_id, COORDINATOR, {
                "task_id": task.task_id, "accepted": True,
            }, run_id=task.run_id, task_id=task.task_id))
            await self.started.put(task)
            await self.release_tasks.wait()
            await client.send(message(MessageType.TASK_RESULT, node_id, COORDINATOR, {
                "task_id": task.task_id,
                "agent_id": node_id,
                "status": "SUCCEEDED",
                "output": {"task_type": task.payload["task_type"], "input": task.payload["input"]},
                "error": None,
                "questions": [],
                "evidence": [],
            }, run_id=task.run_id, task_id=task.task_id))

        client.register_handler(MessageType.REGISTER_ACK, acknowledgements.put)
        client.register_handler(MessageType.TASK_ASSIGN, execute)
        await client.start()
        await client.send(registration(node_id))
        ack = await acknowledgements.get()
        self.assertEqual((ack.sender, ack.receiver), (COORDINATOR, node_id))
        self.assertEqual(ack.payload, {"accepted": True, "coordinator_id": COORDINATOR, "reason": None})
        await client.send(capability_report(node_id, task_type))
        await client.send(message(MessageType.HEARTBEAT, node_id, COORDINATOR, {}))
        return client

    async def test_three_agents_register_and_run_independent_tasks_concurrently(self):
        async with asyncio.timeout(5):
            clients = await asyncio.gather(*(self.connect_agent(node_id, kind) for node_id, kind in AGENTS.items()))
            self.assertCountEqual([(await self.heartbeats.get()).sender for _ in AGENTS], AGENTS.keys())
            self.assertEqual(self.server.connected_node_ids, set(AGENTS))
            self.assertEqual(len({node.connection_id for node in self.registry.list_nodes(online_only=True)}), 3)
            assignments = {}
            for index, (node_id, task_type) in enumerate(AGENTS.items()):
                agent, = self.registry.find_agents(task_type)
                self.assertEqual((agent.node_id, agent.status), (node_id, NodeStatus.READY))
                run_id, task_id = f"run-{index % 2}", f"task-{index}"
                assignments[agent.node_id, run_id, task_id] = message(
                    MessageType.TASK_ASSIGN, COORDINATOR, agent.node_id, {
                        "task_id": task_id,
                        "run_id": run_id,
                        "task_type": task_type,
                        "description": "分析项目并返回结果",
                        "input": {"repository_url": "https://github.com/example/project"},
                        "depends_on": [],
                        "timeout_seconds": 120,
                    }, run_id=run_id, task_id=task_id,
                )
            await asyncio.gather(*(self.server.send(task) for task in assignments.values()))

            # Each Agent must reach the barrier while the other tasks are still running.
            self.assertCountEqual([await self.started.get() for _ in AGENTS], assignments.values())
            acceptances = [await self.acceptances.get() for _ in AGENTS]
            self.assertCountEqual([(ack.sender, ack.run_id, ack.task_id) for ack in acceptances], assignments.keys())
            for ack in acceptances:
                self.assertEqual(ack.payload, {"task_id": ack.task_id, "accepted": True})
            self.assertTrue(self.results.empty())

            self.release_tasks.set()
            results = [await self.results.get() for _ in AGENTS]
            self.assertCountEqual(
                [(result.sender, result.run_id, result.task_id) for result in results], assignments.keys(),
            )
            for result in results:
                task = assignments[result.sender, result.run_id, result.task_id]
                self.assertEqual(result.receiver, COORDINATOR)
                self.assertEqual(result.payload["agent_id"], task.receiver)
                self.assertEqual(result.payload["task_id"], task.task_id)
                self.assertEqual(result.payload["status"], "SUCCEEDED")
                self.assertEqual(result.payload["output"], {
                    "task_type": task.payload["task_type"], "input": task.payload["input"],
                })

            await clients[0].close()
            while self.registry.get_node("agent-analyst").status != NodeStatus.OFFLINE:
                await asyncio.sleep(0)
            self.assertEqual(self.registry.find_agents(AGENTS["agent-analyst"]), ())
            self.assertEqual({node.node_id for node in self.registry.list_nodes(online_only=True)}, {
                "agent-deployment", "agent-support",
            })

    async def test_tcp_server_handles_split_header_and_body_and_consecutive_frames(self):
        node_id = "agent-fragmented"
        register_frame = encode_message(registration(node_id))
        report = capability_report(node_id, "USAGE_GUIDANCE")
        heartbeat = message(MessageType.HEARTBEAT, node_id, COORDINATOR, {"note": "连续消息"})

        async with asyncio.timeout(5):
            reader, writer = await asyncio.open_connection(*self.server.addresses[0])
            try:
                for chunk in (register_frame[:2], register_frame[2:9]):
                    writer.write(chunk)
                    await writer.drain()
                    await asyncio.sleep(0)
                writer.write(register_frame[9:] + encode_message(report) + encode_message(heartbeat))
                await writer.drain()

                ack = await read_message(reader)
                self.assertIsNotNone(ack)
                self.assertEqual(ack.type, MessageType.REGISTER_ACK)
                self.assertTrue(ack.payload["accepted"])
                self.assertEqual(await self.heartbeats.get(), heartbeat)
                agent, = self.registry.find_agents("USAGE_GUIDANCE")
                self.assertEqual(agent.node_id, node_id)
                self.assertEqual(agent.capability.model_dump(), report.payload)
            finally:
                writer.close()
                await writer.wait_closed()
