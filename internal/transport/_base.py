"""Message delivery behavior shared by the server and client."""

import asyncio
import logging
from datetime import datetime, timezone
from uuid import uuid4

from internal.protocol import (
    PROTOCOL_VERSION,
    FrameError,
    Message,
    MessageCodecError,
    MessageType,
    encode_message,
    read_message,
)

from .connection import Connection
from .interface import MessageHandler, TransportConnectionError

logger = logging.getLogger(__name__)


class MessageRejected(Exception):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code


class TCPTransport:
    def __init__(self, node_id: str, io_timeout: float) -> None:
        self.node_id = node_id
        self._io_timeout = io_timeout
        self._handlers: dict[MessageType, MessageHandler] = {}
        self._lifecycle_lock = asyncio.Lock()

    def register_handler(self, message_type: str, handler: MessageHandler) -> None:
        """Install or replace the handler for a documented message type."""
        self._handlers[MessageType(message_type)] = handler

    async def send(self, message: Message) -> None:
        """Send the message over the connection associated with its receiver."""
        if message.sender != self.node_id:
            raise ValueError("Message sender must match the local node ID")

        connection = self._connection_for(message.receiver)
        if connection is None:
            raise TransportConnectionError(f"Node {message.receiver!r} is not connected")
        await connection.send(encode_message(message))

    def _connection_for(self, receiver: str) -> Connection | None:
        raise NotImplementedError

    async def _receive(self, connection: Connection) -> None:
        try:
            while connection.is_open:
                try:
                    message = await read_message(connection.reader)
                except FrameError:
                    await self._send_error(connection, "INVALID_FRAME", "Invalid or incomplete TCP frame")
                    return
                except MessageCodecError:
                    await self._send_error(connection, "INVALID_MESSAGE", "Invalid UTF-8 JSON or Message envelope")
                    if connection.peer_id is None:
                        return
                    continue

                if message is None:
                    return

                try:
                    await self._dispatch(connection, message)
                except MessageRejected as exc:
                    await self._send_error(connection, exc.code, str(exc), message)
                    if connection.peer_id is None:
                        return
        except OSError as exc:
            logger.info("TCP connection ended (%s)", type(exc).__name__)
        finally:
            await asyncio.shield(connection.begin_close())

    async def _dispatch(self, connection: Connection, message: Message) -> None:
        if message.version != PROTOCOL_VERSION:
            raise MessageRejected("UNSUPPORTED_VERSION", "Unsupported protocol version")
        if message.receiver != self.node_id:
            raise MessageRejected("WRONG_RECEIVER", "Message receiver does not match the local node ID")
        try:
            message_type = MessageType(message.type)
        except ValueError as exc:
            raise MessageRejected("UNKNOWN_MESSAGE_TYPE", "Unknown message type") from exc

        if message_type == MessageType.REGISTER:
            if not message.sender or message.payload.get("node_id") != message.sender:
                raise MessageRejected("INVALID_NODE_ID", "REGISTER node_id must match the sender")
        self._validate_peer(connection, message, message_type)

        handler = self._handlers.get(message_type)
        if handler is None:
            if message_type == MessageType.ERROR:
                logger.warning("Received an ERROR message without a registered handler")
                return
            raise MessageRejected("NO_HANDLER", "No handler registered for this message type")

        try:
            await handler(message)
        except Exception as exc:
            logger.error("Handler for %s failed (%s)", message_type, type(exc).__name__)
            raise MessageRejected("HANDLER_FAILED", "Message handler failed") from exc

    def _validate_peer(self, connection: Connection, message: Message, message_type: MessageType) -> None:
        if message.sender != connection.peer_id:
            raise MessageRejected("WRONG_SENDER", "Message sender does not match the connected node ID")

    async def _send_error(
        self,
        connection: Connection,
        code: str,
        detail: str,
        request: Message | None = None,
    ) -> None:
        if request is not None and request.type == MessageType.ERROR:
            return
        peer_id = connection.peer_id or (request.sender if request is not None else None)
        if not peer_id:
            return

        error = Message(
            version=PROTOCOL_VERSION,
            message_id=str(uuid4()),
            type=MessageType.ERROR,
            sender=self.node_id,
            receiver=peer_id,
            run_id=request.run_id if request is not None else None,
            task_id=request.task_id if request is not None else None,
            timestamp=datetime.now(timezone.utc),
            payload={"code": code, "message": detail},
        )
        await connection.send(encode_message(error))
