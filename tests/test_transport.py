import asyncio
import unittest
from datetime import datetime, timezone
from struct import pack
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from internal.protocol import (
    MAX_PAYLOAD_SIZE,
    PROTOCOL_VERSION,
    Message,
    MessageType,
    encode_message,
    read_message,
)
from internal.transport import TCPClient, TCPServer, TransportConnectionError


def make_message(
    sender: str, receiver: str, kind: str, *, task_id: str | None = None, **payload: object
) -> Message:
    return Message(
        version=PROTOCOL_VERSION,
        message_id=str(uuid4()),
        sender=sender,
        receiver=receiver,
        type=kind,
        task_id=task_id,
        timestamp=datetime.now(timezone.utc),
        payload=payload,
    )


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.server = TCPServer("127.0.0.1", 0, io_timeout=2)
        self.server.register_handler(MessageType.REGISTER, self.acknowledge)
        await self.server.start()
        self.addAsyncCleanup(self.server.close)
        self.host, self.port = self.server.addresses[0]

    async def acknowledge(self, request: Message) -> None:
        await self.server.send(make_message(
            "coordinator", request.sender, MessageType.REGISTER_ACK,
            accepted=True, coordinator_id="coordinator", reason=None,
        ))

    def register(self, node_id: str) -> Message:
        return make_message(
            node_id, "coordinator", MessageType.REGISTER,
            node_id=node_id, role="AGENT", name=node_id, agent_version="1.0",
        )

    async def client(self, node_id: str) -> tuple[TCPClient, asyncio.Queue[Message]]:
        client = TCPClient(self.host, self.port, node_id=node_id, io_timeout=2)
        self.addAsyncCleanup(client.close)
        messages: asyncio.Queue[Message] = asyncio.Queue()
        for kind in (MessageType.REGISTER_ACK, MessageType.TASK_ASSIGN, MessageType.ERROR):
            client.register_handler(kind, messages.put)
        await client.start()
        await client.send(self.register(node_id))
        return client, messages

    async def read_with_deadline(self, reader: asyncio.StreamReader) -> Message | None:
        return await asyncio.wait_for(read_message(reader), 2)

    async def test_routes_concurrent_sends_and_dispatches_in_both_directions(self):
        (client_a, inbox_a), (client_b, inbox_b) = await asyncio.gather(
            self.client("agent-a"), self.client("agent-b"),
        )
        for inbox in (inbox_a, inbox_b):
            self.assertEqual((await asyncio.wait_for(inbox.get(), 2)).type, MessageType.REGISTER_ACK)
        self.assertEqual(self.server.connected_node_ids, {"agent-a", "agent-b"})

        results: asyncio.Queue[Message] = asyncio.Queue()
        self.server.register_handler(MessageType.TASK_RESULT, results.put)
        tasks_a = [
            make_message("coordinator", "agent-a", MessageType.TASK_ASSIGN, task_id=f"a-{i}")
            for i in range(8)
        ]
        task_b = make_message("coordinator", "agent-b", MessageType.TASK_ASSIGN, task_id="b")
        await asyncio.gather(*(self.server.send(task) for task in [*tasks_a, task_b]))
        received_a = [await asyncio.wait_for(inbox_a.get(), 2) for _ in tasks_a]
        self.assertCountEqual(received_a, tasks_a)
        self.assertEqual(await asyncio.wait_for(inbox_b.get(), 2), task_b)
        self.assertTrue(inbox_a.empty() and inbox_b.empty())

        responses = [
            make_message(task.receiver, "coordinator", MessageType.TASK_RESULT, task_id=task.task_id)
            for task in (tasks_a[0], task_b)
        ]
        await asyncio.gather(client_a.send(responses[0]), client_b.send(responses[1]))
        self.assertCountEqual([await asyncio.wait_for(results.get(), 2) for _ in responses], responses)

    async def test_blocked_handler_preserves_socket_order_without_blocking_other_connections(self):
        first = make_message("agent-a", "coordinator", MessageType.TASK_RESULT, task_id="a-1")
        second = make_message("agent-a", "coordinator", MessageType.TASK_RESULT, task_id="a-2")
        other = make_message("agent-b", "coordinator", MessageType.TASK_RESULT, task_id="b-1")
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        handled: asyncio.Queue[Message] = asyncio.Queue()

        async def handle(message: Message) -> None:
            if message.task_id == first.task_id:
                first_started.set()
                await release_first.wait()
            await handled.put(message)

        self.server.register_handler(MessageType.TASK_RESULT, handle)
        async with asyncio.timeout(5):
            (client_a, inbox_a), (client_b, inbox_b) = await asyncio.gather(
                self.client("agent-a"), self.client("agent-b"),
            )
            for inbox in (inbox_a, inbox_b):
                self.assertEqual((await inbox.get()).type, MessageType.REGISTER_ACK)

            await client_a.send(first)
            await first_started.wait()
            await asyncio.gather(client_a.send(second), client_b.send(other))
            self.assertEqual(await handled.get(), other)
            self.assertTrue(handled.empty())

            release_first.set()
            self.assertEqual(await handled.get(), first)
            self.assertEqual(await handled.get(), second)

    async def test_client_can_retry_after_a_refused_connection(self):
        client = TCPClient(self.host, self.port, node_id="agent", connect_timeout=2)
        self.addAsyncCleanup(client.close)
        inbox: asyncio.Queue[Message] = asyncio.Queue()
        client.register_handler(MessageType.REGISTER_ACK, inbox.put)

        error = ConnectionRefusedError("connection refused")
        with patch("internal.transport.client.asyncio.open_connection", new=AsyncMock(side_effect=error)):
            with self.assertRaises(TransportConnectionError) as failure:
                await client.start()
        self.assertIs(failure.exception.__cause__, error)
        self.assertFalse(client.connected)
        self.assertEqual(self.server.connected_node_ids, set())

        await client.start()
        self.assertTrue(client.connected)
        await client.send(self.register("agent"))
        self.assertEqual((await asyncio.wait_for(inbox.get(), 2)).type, MessageType.REGISTER_ACK)

    async def test_duplicate_node_cannot_take_over_the_original_route(self):
        _, original = await self.client("agent")
        await asyncio.wait_for(original.get(), 2)
        _, duplicate = await self.client("agent")

        error = await asyncio.wait_for(duplicate.get(), 2)
        self.assertEqual(error.type, MessageType.ERROR)
        self.assertEqual(error.payload["code"], "DUPLICATE_NODE_ID")
        task = make_message("coordinator", "agent", MessageType.TASK_ASSIGN)
        await self.server.send(task)
        self.assertEqual(await asyncio.wait_for(original.get(), 2), task)

    async def test_servers_have_independent_routes_for_the_same_node_id(self):
        _, first_inbox = await self.client("agent")
        await asyncio.wait_for(first_inbox.get(), 2)

        other_server = TCPServer("127.0.0.1", 0, io_timeout=2)
        registrations: asyncio.Queue[Message] = asyncio.Queue()
        other_server.register_handler(MessageType.REGISTER, registrations.put)
        await other_server.start()
        self.addAsyncCleanup(other_server.close)

        other_client = TCPClient(*other_server.addresses[0], node_id="agent", io_timeout=2)
        second_inbox: asyncio.Queue[Message] = asyncio.Queue()
        other_client.register_handler(MessageType.TASK_ASSIGN, second_inbox.put)
        self.addAsyncCleanup(other_client.close)
        await other_client.start()
        await other_client.send(self.register("agent"))
        self.assertEqual((await asyncio.wait_for(registrations.get(), 2)).sender, "agent")
        self.assertEqual(self.server.connected_node_ids, {"agent"})
        self.assertEqual(other_server.connected_node_ids, {"agent"})

        await self.server.close()
        self.assertEqual(self.server.connected_node_ids, set())
        self.assertEqual(other_server.connected_node_ids, {"agent"})
        task = make_message("coordinator", "agent", MessageType.TASK_ASSIGN)
        await other_server.send(task)
        self.assertEqual(await asyncio.wait_for(second_inbox.get(), 2), task)
        self.assertTrue(first_inbox.empty())

    async def test_socket_abort_clears_route_and_same_node_can_reconnect(self):
        reader, writer = await asyncio.open_connection(self.host, self.port)
        try:
            writer.write(encode_message(self.register("agent")))
            self.assertEqual((await self.read_with_deadline(reader)).type, MessageType.REGISTER_ACK)
        finally:
            writer.transport.abort()
            await writer.wait_closed()

        async with asyncio.timeout(2):
            while "agent" in self.server.connected_node_ids:
                await asyncio.sleep(0)
        with self.assertRaises(TransportConnectionError):
            await self.server.send(make_message("coordinator", "agent", MessageType.TASK_ASSIGN))

        client, inbox = await self.client("agent")
        self.assertEqual((await asyncio.wait_for(inbox.get(), 2)).type, MessageType.REGISTER_ACK)
        await client.close()
        async with asyncio.timeout(2):
            while "agent" in self.server.connected_node_ids:
                await asyncio.sleep(0)
        await client.start()
        await client.send(self.register("agent"))
        self.assertEqual((await asyncio.wait_for(inbox.get(), 2)).type, MessageType.REGISTER_ACK)

    async def test_protocol_errors_are_scoped_to_the_connection(self):
        _, other_inbox = await self.client("other-agent")
        await asyncio.wait_for(other_inbox.get(), 2)
        reader, writer = await asyncio.open_connection(self.host, self.port)
        try:
            writer.write(encode_message(self.register("raw-agent")))
            self.assertEqual((await self.read_with_deadline(reader)).type, MessageType.REGISTER_ACK)

            invalid_message = make_message("raw-agent", "coordinator", "UNKNOWN", task_id="task-1")
            spoofed = make_message("other-agent", "coordinator", MessageType.TASK_RESULT)
            invalid_register = make_message("raw-agent", "coordinator", MessageType.REGISTER, node_id="other-agent")
            writer.write(pack(">I", 1) + b"{" + b"".join(
                map(encode_message, (invalid_message, spoofed, invalid_register)),
            ))
            for code in ("INVALID_MESSAGE", "UNKNOWN_MESSAGE_TYPE", "WRONG_SENDER", "INVALID_NODE_ID"):
                response = await self.read_with_deadline(reader)
                self.assertEqual(response.type, MessageType.ERROR)
                self.assertEqual(response.receiver, "raw-agent")
                self.assertEqual(response.payload["code"], code)
                if code == "UNKNOWN_MESSAGE_TYPE":
                    self.assertEqual(response.task_id, "task-1")

            writer.write(pack(">I", MAX_PAYLOAD_SIZE + 1))
            self.assertEqual((await self.read_with_deadline(reader)).payload["code"], "INVALID_FRAME")
            self.assertIsNone(await self.read_with_deadline(reader))

            task = make_message("coordinator", "other-agent", MessageType.TASK_ASSIGN)
            await self.server.send(task)
            self.assertEqual(await asyncio.wait_for(other_inbox.get(), 2), task)
        finally:
            writer.close()
            await writer.wait_closed()

    async def test_handler_failure_reports_error_and_keeps_connection_open(self):
        client, inbox = await self.client("agent")
        await asyncio.wait_for(inbox.get(), 2)

        async def broken_handler(message: Message) -> None:
            raise RuntimeError("handler failed")

        self.server.register_handler(MessageType.HEARTBEAT, broken_handler)
        with self.assertLogs("internal.transport", level="ERROR"):
            await client.send(make_message("agent", "coordinator", MessageType.HEARTBEAT))
            self.assertEqual((await asyncio.wait_for(inbox.get(), 2)).payload["code"], "HANDLER_FAILED")

        task = make_message("coordinator", "agent", MessageType.TASK_ASSIGN)
        await self.server.send(task)
        self.assertEqual(await asyncio.wait_for(inbox.get(), 2), task)

    async def test_server_can_close_from_a_handler_and_restart(self):
        client, inbox = await self.client("agent")
        await asyncio.wait_for(inbox.get(), 2)
        closed = asyncio.Event()

        async def close_server(message: Message) -> None:
            await self.server.close()
            closed.set()

        self.server.register_handler(MessageType.HEARTBEAT, close_server)
        await client.send(make_message("agent", "coordinator", MessageType.HEARTBEAT))
        await asyncio.wait_for(closed.wait(), 2)
        self.assertEqual(self.server.addresses, ())
        self.assertEqual(self.server.connected_node_ids, set())
        await self.server.start()
        self.host, self.port = self.server.addresses[0]
        _, restarted = await self.client("agent")
        self.assertEqual((await asyncio.wait_for(restarted.get(), 2)).type, MessageType.REGISTER_ACK)

    async def test_client_can_close_its_connection_from_its_handler(self):
        client, inbox = await self.client("agent")
        await asyncio.wait_for(inbox.get(), 2)
        closed = asyncio.Event()

        async def close_client(message: Message) -> None:
            await client.close()
            closed.set()

        client.register_handler(MessageType.TASK_ASSIGN, close_client)
        await self.server.send(make_message("coordinator", "agent", MessageType.TASK_ASSIGN))
        await asyncio.wait_for(closed.wait(), 2)
        self.assertFalse(client.connected)
        async with asyncio.timeout(2):
            while "agent" in self.server.connected_node_ids:
                await asyncio.sleep(0)

        await client.start()
        await client.send(self.register("agent"))
        self.assertEqual((await asyncio.wait_for(inbox.get(), 2)).type, MessageType.REGISTER_ACK)
