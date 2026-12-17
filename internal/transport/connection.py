"""TCP stream lifetime and the server's independent connection table."""

import asyncio
import logging
from collections.abc import Coroutine
from typing import Any
from uuid import uuid4

from .interface import TransportConnectionError

logger = logging.getLogger(__name__)


class Connection:
    """Own a single TCP stream, its receive task, and serialized writes."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        io_timeout: float,
        peer_id: str | None = None,
    ) -> None:
        self.reader = reader
        self.peer_id = peer_id
        self.connection_id = uuid4()
        self._writer = writer
        self._io_timeout = io_timeout
        self._send_lock = asyncio.Lock()
        self._receive_task: asyncio.Task[None] | None = None
        self._close_task: asyncio.Task[None] | None = None

    @property
    def is_open(self) -> bool:
        return not self._writer.is_closing()

    def start_receiving(self, receive: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = asyncio.create_task(receive)
        self._receive_task = task
        task.add_done_callback(self._report_receive_failure)
        return task

    async def send(self, frame: bytes) -> None:
        async with self._send_lock:
            if not self.is_open:
                raise TransportConnectionError("Connection is closing")
            try:
                self._writer.write(frame)
                async with asyncio.timeout(self._io_timeout):
                    await self._writer.drain()
            except OSError as exc:
                self._writer.transport.abort()
                self.begin_close()
                raise TransportConnectionError("TCP send failed") from exc

    def begin_close(self) -> asyncio.Task[None]:
        if self._close_task is None:
            self._writer.close()
            self._close_task = asyncio.create_task(self._wait_closed())
        return self._close_task

    async def close(self, *, initiator: asyncio.Task[Any] | None = None) -> None:
        """Release the stream without waiting on the handler that initiated shutdown."""
        pending = [asyncio.shield(self.begin_close())]
        receiver = self._receive_task
        if receiver is not None and receiver is not (initiator or asyncio.current_task()):
            receiver.cancel()
            pending.append(receiver)
        await asyncio.gather(*pending, return_exceptions=True)

    async def _wait_closed(self) -> None:
        try:
            async with asyncio.timeout(self._io_timeout):
                await self._writer.wait_closed()
        except OSError:
            self._writer.transport.abort()

    @staticmethod
    def _report_receive_failure(task: asyncio.Task[None]) -> None:
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("TCP receive loop failed (%s)", type(error).__name__)


class ConnectionManager:
    """Track a server's open streams and the node IDs bound to them."""

    def __init__(self) -> None:
        self._connections: set[Connection] = set()
        self._routes: dict[str, Connection] = {}

    def track(self, connection: Connection, receiver: asyncio.Task[None]) -> None:
        self._connections.add(connection)
        receiver.add_done_callback(lambda _: self._discard(connection))

    def bind(self, connection: Connection, peer_id: str) -> bool:
        """Bind an identified peer unless that node already has an open stream."""
        if self.get(peer_id) is not None:
            return False
        connection.peer_id = peer_id
        self._routes[peer_id] = connection
        return True

    def get(self, peer_id: str) -> Connection | None:
        connection = self._routes.get(peer_id)
        if connection is not None and connection.is_open:
            return connection
        return None

    @property
    def connected_node_ids(self) -> frozenset[str]:
        return frozenset(peer_id for peer_id, connection in self._routes.items() if connection.is_open)

    async def close(self) -> None:
        connections = tuple(self._connections)
        for connection in connections:
            connection.begin_close()
        initiator = asyncio.current_task()
        await asyncio.gather(*(connection.close(initiator=initiator) for connection in connections))

    def _discard(self, connection: Connection) -> None:
        self._connections.discard(connection)
        peer_id = connection.peer_id
        if peer_id is not None and self._routes.get(peer_id) is connection:
            del self._routes[peer_id]
