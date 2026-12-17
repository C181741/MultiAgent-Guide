import asyncio
import unittest
from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

from internal.protocol import PROTOCOL_VERSION, Message, MessageType
from internal.registry import NodeRegistry, NodeStatus
from internal.transport import ConnectionAwareTransport, TCPClient, TCPServer, TransportConnectionError

COORDINATOR = "coordinator-test"
AGENT = "agent-analyst"
TASK = "REPOSITORY_ANALYSIS"


def from_agent(kind: MessageType, **payload: object) -> Message:
    return Message(
        version=PROTOCOL_VERSION,
        message_id=str(uuid4()),
        type=kind,
        sender=AGENT,
        receiver=COORDINATOR,
        timestamp=datetime.now(timezone.utc),
        payload=payload,
    )


def register(role: str = "AGENT") -> Message:
    return from_agent(MessageType.REGISTER, node_id=AGENT, role=role, name="Repository Analyst", agent_version="1.0")


def capability(agent_id: str = AGENT) -> Message:
    return from_agent(
        MessageType.CAPABILITY_REPORT, agent_id=agent_id, name="Repository Analyst",
        description="Analyzes repositories", supported_tasks=[TASK],
    )


class RegistryIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.server = TCPServer("127.0.0.1", 0, node_id=COORDINATOR, io_timeout=2)
        self.registry = NodeRegistry(self.server)
        self.processed: asyncio.Queue[Message] = asyncio.Queue()
        self.server.register_handler(MessageType.HEARTBEAT, self.processed.put)
        self.server.register_handler(MessageType.TASK_RESULT, self.processed.put)
        await self.server.start()
        self.addAsyncCleanup(self.server.close)

        self.inbox: asyncio.Queue[Message] = asyncio.Queue()
        self.client = TCPClient(*self.server.addresses[0], node_id=AGENT, peer_id=COORDINATOR, io_timeout=2)
        self.client.register_handler(MessageType.REGISTER_ACK, self.inbox.put)
        self.client.register_handler(MessageType.ERROR, self.inbox.put)
        self.addAsyncCleanup(self.client.close)
        await self.client.start()

    async def receive(self) -> Message:
        return await asyncio.wait_for(self.inbox.get(), 2)

    async def register_agent(self) -> None:
        await self.client.send(register())
        reply = await self.receive()
        self.assertEqual(reply.type, MessageType.REGISTER_ACK)
        self.assertEqual(reply.payload, {"accepted": True, "coordinator_id": COORDINATOR, "reason": None})

    async def report_capability(self) -> None:
        await self.client.send(capability())
        await self.client.send(from_agent(MessageType.HEARTBEAT))
        self.assertEqual((await asyncio.wait_for(self.processed.get(), 2)).type, MessageType.HEARTBEAT)

    async def test_registers_and_finds_ready_agents_by_task(self):
        self.assertEqual(self.registry.list_nodes(), ())
        await self.register_agent()
        registered = self.registry.get_node(AGENT)
        self.assertEqual(registered.status, NodeStatus.REGISTERED)
        self.assertEqual(registered.connection_id, self.server.get_connection_id(AGENT))
        self.assertEqual(self.registry.list_nodes(online_only=True), (registered,))
        self.assertEqual(self.registry.find_agents(TASK), ())

        await self.report_capability()
        ready, = self.registry.find_agents(TASK)
        self.assertEqual(ready.status, NodeStatus.READY)
        self.assertEqual(ready.capability.supported_tasks, [TASK])
        self.assertEqual(self.registry.find_agents("USAGE_GUIDANCE"), ())
        ready.capability.supported_tasks.clear()
        self.assertEqual(self.registry.find_agents(TASK)[0].capability.supported_tasks, [TASK])

        await self.register_agent()
        self.assertEqual(self.registry.find_agents(TASK)[0].connection_id, ready.connection_id)

    async def test_rejects_invalid_registration_and_blocks_business_messages_until_retry(self):
        await self.client.send(register(role="COORDINATOR"))
        reply = await self.receive()
        self.assertEqual(reply.type, MessageType.REGISTER_ACK)
        self.assertFalse(reply.payload["accepted"])
        self.assertIn("role", reply.payload["reason"])
        self.assertIsNone(self.registry.get_node(AGENT))

        for message in (capability(), from_agent(MessageType.TASK_RESULT)):
            await self.client.send(message)
            response = await self.receive()
            self.assertEqual(response.type, MessageType.ERROR)
            self.assertEqual(response.payload["code"], "REGISTRATION_REQUIRED")
        self.assertTrue(self.processed.empty())

        await self.register_agent()
        task_result = from_agent(MessageType.TASK_RESULT)
        await self.client.send(task_result)
        self.assertEqual(await asyncio.wait_for(self.processed.get(), 2), task_result)

    async def test_rejects_invalid_capability_without_changing_the_previous_report(self):
        await self.register_agent()
        await self.report_capability()
        previous = self.registry.get_node(AGENT)

        for message in (capability("another-agent"), from_agent(MessageType.CAPABILITY_REPORT, agent_id=AGENT)):
            await self.client.send(message)
            reply = await self.receive()
            self.assertEqual(reply.type, MessageType.ERROR)
            self.assertEqual(reply.payload["code"], "INVALID_CAPABILITY")
            self.assertEqual(self.registry.get_node(AGENT), previous)

    async def test_disconnect_and_reconnect_require_a_fresh_capability_report(self):
        await self.register_agent()
        await self.report_capability()
        ready = self.registry.get_node(AGENT)
        await self.client.close()
        async with asyncio.timeout(2):
            while self.server.get_connection_id(AGENT) is not None:
                await asyncio.sleep(0)
        self.assertEqual(self.registry.get_node(AGENT).status, NodeStatus.OFFLINE)
        self.assertEqual(self.registry.list_nodes(online_only=True), ())
        self.assertEqual(self.registry.find_agents(TASK), ())

        await self.client.start()
        await self.register_agent()
        reconnected = self.registry.get_node(AGENT)
        self.assertNotEqual(reconnected.connection_id, ready.connection_id)
        self.assertEqual(reconnected.status, NodeStatus.REGISTERED)
        self.assertIsNone(reconnected.capability)
        self.assertEqual(self.registry.find_agents(TASK), ())
        await self.report_capability()
        self.assertEqual(self.registry.find_agents(TASK)[0].connection_id, reconnected.connection_id)


class RegistryAcknowledgementTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_or_stale_ack_does_not_commit_a_registration(self):
        for connection_changes in (False, True):
            with self.subTest(connection_changes=connection_changes):
                transport = Mock(spec=ConnectionAwareTransport)
                transport.node_id = COORDINATOR
                transport.get_connection_id.side_effect = [uuid4(), uuid4()]
                error = None if connection_changes else TransportConnectionError("disconnected")
                transport.send = AsyncMock(side_effect=error)
                registry = NodeRegistry(transport)
                handlers = dict(call.args for call in transport.register_handler.call_args_list)
                await handlers[MessageType.REGISTER](register())
                transport.send.assert_awaited_once()
                self.assertIsNone(registry.get_node(AGENT))
