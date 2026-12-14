"""Associate Agent registration and capability reports with live connections."""

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import StrEnum
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, ValidationError

from contracts.capability import Capability
from internal.protocol import PROTOCOL_VERSION, Message, MessageType
from internal.transport import ConnectionAwareTransport, MessageRejected, TransportConnectionError


class NodeStatus(StrEnum):
    """Readiness of the Agent registration on its TCP connection."""

    OFFLINE = "OFFLINE"
    REGISTERED = "REGISTERED"
    READY = "READY"


@dataclass(frozen=True)
class NodeRecord:
    node_id: str
    role: Literal["AGENT"]
    name: str
    agent_version: str
    connection_id: UUID
    status: NodeStatus
    capability: Capability | None = None


class _Registration(BaseModel):
    node_id: str = Field(min_length=1)
    role: Literal["AGENT"]
    name: str = Field(min_length=1)
    agent_version: str = Field(min_length=1)


class NodeRegistry:
    """Install the Coordinator's Agent registration handlers on a transport."""

    def __init__(self, transport: ConnectionAwareTransport) -> None:
        self._transport = transport
        self._nodes: dict[str, NodeRecord] = {}
        transport.register_handler(MessageType.REGISTER, self._handle_register)
        transport.register_handler(MessageType.CAPABILITY_REPORT, self._handle_capability)
        transport.set_message_guard(self._require_registration)

    def get_node(self, node_id: str) -> NodeRecord | None:
        """Return a snapshot of a registered node, including its current status."""
        node = self._nodes.get(node_id)
        return self._snapshot(node) if node is not None else None

    def list_nodes(self, *, online_only: bool = False) -> tuple[NodeRecord, ...]:
        return tuple(
            self._snapshot(node)
            for node in self._nodes.values()
            if not online_only or self._is_current(node)
        )

    def find_agents(self, task_type: str) -> tuple[NodeRecord, ...]:
        """Find current connections that have reported support for this task."""
        return tuple(
            self._snapshot(node)
            for node in self._nodes.values()
            if node.capability is not None
            and task_type in node.capability.supported_tasks
            and self._is_current(node)
        )

    def _is_current(self, node: NodeRecord) -> bool:
        return self._transport.get_connection_id(node.node_id) == node.connection_id

    def _snapshot(self, node: NodeRecord) -> NodeRecord:
        return replace(
            node,
            status=node.status if self._is_current(node) else NodeStatus.OFFLINE,
            capability=node.capability.model_copy(deep=True) if node.capability is not None else None,
        )

    def _require_registration(self, message: Message) -> None:
        if message.type in (MessageType.REGISTER, MessageType.ERROR):
            return
        node = self._nodes.get(message.sender)
        if node is None or not self._is_current(node):
            raise MessageRejected("REGISTRATION_REQUIRED", "Agent must register on this connection")

    async def _handle_register(self, message: Message) -> None:
        connection_id = self._transport.get_connection_id(message.sender)
        if connection_id is None:
            return
        try:
            registration = _Registration.model_validate(message.payload)
        except ValidationError as exc:
            error = exc.errors(include_input=False, include_context=False, include_url=False)[0]
            await self._send_ack(message.sender, f"Invalid REGISTER field {error['loc'][0]}: {error['msg']}")
            return

        if registration.node_id != message.sender:
            await self._send_ack(message.sender, "REGISTER node_id must match the sender")
            return
        if not await self._send_ack(message.sender):
            return
        if self._transport.get_connection_id(message.sender) != connection_id:
            return

        previous = self._nodes.get(message.sender)
        capability = None
        if previous is not None and previous.connection_id == connection_id:
            capability = previous.capability
        self._nodes[message.sender] = NodeRecord(
            node_id=registration.node_id,
            role=registration.role,
            name=registration.name,
            agent_version=registration.agent_version,
            connection_id=connection_id,
            status=NodeStatus.READY if capability is not None else NodeStatus.REGISTERED,
            capability=capability,
        )

    async def _handle_capability(self, message: Message) -> None:
        self._require_registration(message)
        try:
            capability = Capability.model_validate(message.payload)
        except ValidationError as exc:
            raise MessageRejected("INVALID_CAPABILITY", "Invalid CAPABILITY_REPORT payload") from exc

        if capability.agent_id != message.sender:
            raise MessageRejected("INVALID_CAPABILITY", "Capability agent_id must match the sender")

        node = self._nodes[message.sender]
        self._nodes[message.sender] = replace(node, status=NodeStatus.READY, capability=capability)

    async def _send_ack(self, receiver: str, reason: str | None = None) -> bool:
        try:
            await self._transport.send(Message(
                version=PROTOCOL_VERSION,
                message_id=str(uuid4()),
                type=MessageType.REGISTER_ACK,
                sender=self._transport.node_id,
                receiver=receiver,
                timestamp=datetime.now(timezone.utc),
                payload={"accepted": reason is None, "coordinator_id": self._transport.node_id, "reason": reason},
            ))
        except TransportConnectionError:
            return False
        return True
