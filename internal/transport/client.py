"""Agent TCP client with a single Coordinator connection."""

import asyncio

from ._base import TCPTransport
from .connection import Connection
from .interface import TransportConnectionError


class TCPClient(TCPTransport):
    """Open an Agent connection to the configured Coordinator."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        node_id: str,
        peer_id: str = "coordinator",
        connect_timeout: float = 10.0,
        io_timeout: float = 10.0,
    ) -> None:
        super().__init__(node_id, io_timeout)
        self._host = host
        self._port = port
        self._peer_id = peer_id
        self._connect_timeout = connect_timeout
        self._connection: Connection | None = None

    @property
    def connected(self) -> bool:
        """Report whether the Coordinator connection can accept sends."""
        return self._connection is not None and self._connection.is_open

    async def start(self) -> None:
        async with self._lifecycle_lock:
            if self.connected:
                return
            await self._close_connection()
            try:
                async with asyncio.timeout(self._connect_timeout):
                    reader, writer = await asyncio.open_connection(self._host, self._port)
            except OSError as exc:
                raise TransportConnectionError("Could not connect to the Coordinator") from exc

            connection = Connection(reader, writer, self._io_timeout, self._peer_id)
            self._connection = connection
            task = connection.start_receiving(self._receive(connection))
            task.add_done_callback(lambda _: self._discard(connection))

    async def close(self) -> None:
        async with self._lifecycle_lock:
            await self._close_connection()

    def _connection_for(self, receiver: str) -> Connection | None:
        if receiver == self._peer_id and self.connected:
            return self._connection
        return None

    async def _close_connection(self) -> None:
        connection, self._connection = self._connection, None
        if connection is not None:
            await connection.close()

    def _discard(self, connection: Connection) -> None:
        if self._connection is connection:
            self._connection = None
