import asyncio
import unittest
from unittest.mock import Mock, call

from internal.transport import TransportConnectionError
from internal.transport.connection import Connection, ConnectionManager


def mock_writer() -> Mock:
    writer = Mock(spec=asyncio.StreamWriter)
    writer.is_closing.side_effect = lambda: writer.close.called
    return writer


async def receive_until(event: asyncio.Event) -> None:
    await event.wait()


class ConnectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_sends_wait_for_the_previous_drain(self):
        writer = mock_writer()
        first_drain_started = asyncio.Event()
        release_drain = asyncio.Event()
        second_send_started = asyncio.Event()

        async def drain() -> None:
            first_drain_started.set()
            await release_drain.wait()

        writer.drain.side_effect = drain
        connection = Connection(asyncio.StreamReader(), writer, io_timeout=5)
        self.addAsyncCleanup(connection.close)

        async def send_second() -> None:
            second_send_started.set()
            await connection.send(b"frame-2")

        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            group.create_task(connection.send(b"frame-1"))
            await first_drain_started.wait()
            second = group.create_task(send_second())
            await second_send_started.wait()
            writer.write.assert_called_once_with(b"frame-1")
            self.assertFalse(second.done())
            release_drain.set()

        self.assertEqual(writer.write.call_args_list, [call(b"frame-1"), call(b"frame-2")])
        self.assertEqual(writer.drain.await_count, 2)

    async def test_write_timeout_aborts_connection_and_repeated_close_is_safe(self):
        writer = mock_writer()
        blocked = asyncio.Event()
        writer.drain.side_effect = blocked.wait
        connection = Connection(asyncio.StreamReader(), writer, io_timeout=0)
        self.addAsyncCleanup(connection.close)

        with self.assertRaises(TransportConnectionError) as failure:
            await connection.send(b"frame")
        self.assertIsInstance(failure.exception.__cause__, TimeoutError)
        writer.transport.abort.assert_called_once()
        self.assertFalse(connection.is_open)
        with self.assertRaises(TransportConnectionError):
            await connection.send(b"too late")

        await connection.close()
        await connection.close()
        writer.write.assert_called_once_with(b"frame")
        writer.close.assert_called_once()
        writer.wait_closed.assert_awaited_once()


class ConnectionManagerTests(unittest.IsolatedAsyncioTestCase):
    async def test_stale_receive_cleanup_preserves_replacement_and_closes_unbound_streams(self):
        manager = ConnectionManager()
        self.addAsyncCleanup(manager.close)
        finish_previous = asyncio.Event()
        finish_replacement = asyncio.Event()
        finish_unbound = asyncio.Event()

        previous = Connection(asyncio.StreamReader(), mock_writer(), io_timeout=5)
        previous_task = previous.start_receiving(receive_until(finish_previous))
        manager.track(previous, previous_task)
        replacement = Connection(asyncio.StreamReader(), mock_writer(), io_timeout=5)
        replacement_task = replacement.start_receiving(receive_until(finish_replacement))
        manager.track(replacement, replacement_task)
        unbound = Connection(asyncio.StreamReader(), mock_writer(), io_timeout=5)
        unbound_task = unbound.start_receiving(receive_until(finish_unbound))
        manager.track(unbound, unbound_task)

        self.assertTrue(manager.bind(previous, "agent"))
        self.assertFalse(manager.bind(replacement, "agent"))
        self.assertIs(manager.get("agent"), previous)
        async with asyncio.timeout(5):
            await previous.begin_close()
            self.assertIsNone(manager.get("agent"))
            self.assertTrue(manager.bind(replacement, "agent"))

            finish_previous.set()
            await previous_task
            self.assertIs(manager.get("agent"), replacement)
            self.assertEqual(manager.connected_node_ids, {"agent"})

            await manager.close()
        self.assertTrue(replacement_task.cancelled())
        self.assertTrue(unbound_task.cancelled())
        self.assertFalse(unbound.is_open)
        self.assertEqual(manager.connected_node_ids, set())
