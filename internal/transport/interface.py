"""Transport contract used by the Coordinator and Agent runtimes."""

from collections.abc import Awaitable, Callable
from typing import Protocol

from contracts.message import Message

MessageHandler = Callable[[Message], Awaitable[None]]


class TransportConnectionError(ConnectionError):
    """The TCP transport could not start or deliver to a peer."""


class Transport(Protocol):
    async def start(self) -> None:
        ...

    async def send(self, message: Message) -> None:
        ...

    def register_handler(self, message_type: str, handler: MessageHandler) -> None:
        ...

    async def close(self) -> None:
        ...
