"""Coordinator TCP listener and Agent routing."""

import asyncio
from uuid import UUID

from internal.protocol import Message, MessageType

from ._base import TCPTransport
from .connection import Connection, ConnectionManager
from .interface import MessageGuard, MessageRejected, TransportConnectionError


class TCPServer(TCPTransport):
    """Listen for Agents and route messages to their claimed node IDs."""

    def __init__(
        self, host: str, port: int, *, node_id: str = "coordinator", io_timeout: float = 10.0
    ) -> None:
        super().__init__(node_id, io_timeout)
        self._host = host
        self._port = port
        self._server: asyncio.Server | None = None
        self._connections = ConnectionManager()
        self._message_guard: MessageGuard | None = None

    @property
    def addresses(self) -> tuple[tuple[str, int], ...]:
        """Return the bound host and port of each listening socket."""
        if self._server is None:
            return ()
        return tuple(sock.getsockname()[:2] for sock in self._server.sockets)

    @property
    def connected_node_ids(self) -> frozenset[str]:
        """Return the node IDs currently associated with open TCP connections."""
        return self._connections.connected_node_ids

    def get_connection_id(self, node_id: str) -> UUID | None:
        """Return the identity of the current open socket bound to this node."""
        connection = self._connections.get(node_id)
        return connection.connection_id if connection is not None else None

    def set_message_guard(self, guard: MessageGuard) -> None:
        """Run a synchronous validation hook before invoking a message handler."""
        self._message_guard = guard

    async def start(self) -> None:
        async with self._lifecycle_lock:
            if self._server is not None:
                return
            try:
                self._server = await asyncio.start_server(
                    self._accept, self._host, self._port, start_serving=False
                )
                try:
                    await self._server.start_serving()
                except (asyncio.CancelledError, OSError):
                    await self._stop()
                    raise
            except OSError as exc:
                raise TransportConnectionError("Could not start the TCP server") from exc

    async def close(self) -> None:
        async with self._lifecycle_lock:
            await self._stop()

    def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._server is None:
            writer.close()
            return
        connection = Connection(reader, writer, self._io_timeout)
        task = connection.start_receiving(self._receive(connection))
        self._connections.track(connection, task)

    def _connection_for(self, receiver: str) -> Connection | None:
        return self._connections.get(receiver)

    def _validate_peer(self, connection: Connection, message: Message, message_type: MessageType) -> None:
        if connection.peer_id is None:
            if message_type != MessageType.REGISTER:
                raise MessageRejected("REGISTRATION_REQUIRED", "The first message must be REGISTER")
            if not self._connections.bind(connection, message.sender):
                raise MessageRejected("DUPLICATE_NODE_ID", "Node ID is already connected")
        super()._validate_peer(connection, message, message_type)
        if self._connections.get(message.sender) is not connection:
            raise MessageRejected("CONNECTION_CLOSED", "The connection is no longer active")
        if self._message_guard is not None:
            self._message_guard(message)

    async def _stop(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.close()
        try:
            await self._connections.close()
        finally:
            if server is not None:
                await server.wait_closed()
