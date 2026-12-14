"""Transport contract used by the Coordinator and Agent runtimes."""

from collections.abc import Awaitable, Callable
from typing import Protocol
from uuid import UUID

from contracts.message import Message

MessageHandler = Callable[[Message], Awaitable[None]]
MessageGuard = Callable[[Message], None]


class TransportConnectionError(ConnectionError):
    """The TCP transport could not start or deliver to a peer."""


class MessageRejected(Exception):
    """Reject an inbound message with a protocol ERROR response."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code


class Transport(Protocol):
    async def start(self) -> None:
        ...

    async def send(self, message: Message) -> None:
        ...

    def register_handler(self, message_type: str, handler: MessageHandler) -> None:
        ...

    async def close(self) -> None:
        ...


class ConnectionAwareTransport(Transport, Protocol):
    """Coordinator transport that exposes live peer identity and inbound validation."""

    @property
    def node_id(self) -> str:
        ...

    def get_connection_id(self, node_id: str) -> UUID | None:
        ...

    def set_message_guard(self, guard: MessageGuard) -> None:
        ...
