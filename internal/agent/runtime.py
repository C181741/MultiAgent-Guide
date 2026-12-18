"""Agent-side runtime: registration, bidding, assignment queue and RESULT."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import uuid4

from pydantic import ValidationError

from contracts.capability import Capability
from contracts.enums import MessageType
from contracts.message import Message
from contracts.task import Bid, TaskAnnouncement, TaskAssignment, TaskType
from contracts.task_result import ResultStatus, TaskError, TaskResult
from internal.protocol import PROTOCOL_VERSION
from internal.transport import TCPClient, TransportConnectionError

from .base import BaseWorkerAgent
from .config import WorkerConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _QueuedWork:
    assignment: TaskAssignment
    run_id: str | None


class AgentRuntime:
    """Run one B/C/D worker against the Coordinator over TCP."""

    def __init__(
        self,
        config: WorkerConfig,
        agents: Mapping[TaskType, BaseWorkerAgent],
        *,
        client_factory: Callable[..., TCPClient] = TCPClient,
    ) -> None:
        unknown = set(config.bids) - set(agents)
        if unknown:
            raise ValueError(
                "No agent implementation for configured bid task types: "
                + ", ".join(sorted(task_type.value for task_type in unknown))
            )
        self._config = config
        self._agents = {TaskType(key): agent for key, agent in agents.items()}
        self._client_factory = client_factory
        self._client: TCPClient | None = None
        self._registered = asyncio.Event()
        self._stop_event = asyncio.Event()
        self._queue: asyncio.Queue[_QueuedWork] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None
        self._seen_assignments: set[tuple[str, str]] = set()
        self._bids_sent: set[tuple[str, str]] = set()

    @property
    def registered(self) -> bool:
        return self._registered.is_set() and self._client is not None

    async def wait_registered(self, timeout: float = 5.0) -> None:
        await asyncio.wait_for(self._registered.wait(), timeout=timeout)

    def stop(self) -> None:
        """Ask ``run()`` to disconnect and exit."""

        self._stop_event.set()

    def _message(
        self,
        kind: MessageType,
        payload: dict,
        *,
        run_id: str | None = None,
        task_id: str | None = None,
        subtask_id: str | None = None,
    ) -> Message:
        return Message(
            version=PROTOCOL_VERSION,
            message_id=str(uuid4()),
            type=kind,
            sender=self._config.node_id,
            receiver=self._config.coordinator_id,
            run_id=run_id,
            task_id=task_id,
            subtask_id=subtask_id,
            timestamp=datetime.now(UTC),
            payload=payload,
        )

    async def _connect_once(self) -> TCPClient:
        client = self._client_factory(
            self._config.coordinator_host,
            self._config.coordinator_port,
            node_id=self._config.node_id,
            peer_id=self._config.coordinator_id,
            connect_timeout=self._config.connect_timeout_seconds,
            io_timeout=self._config.io_timeout_seconds,
        )
        self._client = client
        self._registered.clear()
        self._bids_sent.clear()
        client.register_handler(
            MessageType.REGISTER_ACK,
            lambda message: self._on_register_ack(client, message),
        )
        client.register_handler(
            MessageType.TASK_ANNOUNCE,
            lambda message: self._on_task_announce(client, message),
        )
        client.register_handler(
            MessageType.ASSIGN,
            lambda message: self._on_assign(client, message),
        )
        client.register_handler(
            MessageType.ERROR,
            lambda message: self._on_error(client, message),
        )
        try:
            await client.start()
            await client.send(
                self._message(
                    MessageType.REGISTER,
                    {
                        "node_id": self._config.node_id,
                        "role": "AGENT",
                        "name": self._config.name,
                        "agent_version": "1.0",
                    },
                )
            )
        except Exception:
            await self._disconnect()
            raise
        return client

    async def run(self) -> None:
        """Keep the worker connected, reconnecting with a fixed delay."""

        self._stop_event.clear()
        logger.info(
            "worker.starting node_id=%s role=%s coordinator=%s:%s",
            self._config.node_id,
            self._config.role.value,
            self._config.coordinator_host,
            self._config.coordinator_port,
        )
        worker_task = asyncio.create_task(
            self._worker_loop(), name=f"{self._config.node_id}-executor"
        )
        self._worker_task = worker_task
        loop = asyncio.get_running_loop()
        try:
            while not self._stop_event.is_set():
                try:
                    client = await self._connect_once()
                except (TransportConnectionError, OSError, ValueError) as exc:
                    logger.warning(
                        "worker.connect_failed node_id=%s error=%s",
                        self._config.node_id,
                        type(exc).__name__,
                    )
                    await self._wait_or_stop(self._config.reconnect_delay_seconds)
                    continue

                logger.info(
                    "worker.connected node_id=%s coordinator=%s:%s",
                    self._config.node_id,
                    self._config.coordinator_host,
                    self._config.coordinator_port,
                )
                deadline = loop.time() + self._config.registration_timeout_seconds
                while (
                    not self._stop_event.is_set()
                    and client.connected
                    and self._client is client
                    and not self._registered.is_set()
                    and loop.time() < deadline
                ):
                    await self._wait_or_stop(0.05)

                if self._stop_event.is_set():
                    break
                if not self._registered.is_set():
                    logger.warning(
                        "worker.registration_not_completed node_id=%s reason=%s",
                        self._config.node_id,
                        "connection_lost"
                        if not client.connected
                        else "registration_timeout",
                    )
                else:
                    while (
                        not self._stop_event.is_set()
                        and client.connected
                        and self._client is client
                    ):
                        await self._wait_or_stop(0.05)
                    if not self._stop_event.is_set():
                        logger.warning(
                            "worker.connection_lost node_id=%s",
                            self._config.node_id,
                        )

                await self._disconnect()
                await self._wait_or_stop(self._config.reconnect_delay_seconds)
        finally:
            self._stop_event.set()
            await self._disconnect()
            worker_task.cancel()
            await asyncio.gather(worker_task, return_exceptions=True)
            self._worker_task = None
            logger.info("worker.stopped node_id=%s", self._config.node_id)

    async def _wait_or_stop(self, seconds: float) -> None:
        if seconds <= 0:
            await asyncio.sleep(0)
            return
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=seconds)
        except TimeoutError:
            pass

    async def _disconnect(self) -> None:
        client, self._client = self._client, None
        self._registered.clear()
        if client is not None:
            try:
                await client.close()
            except Exception:  # pragma: no cover - defensive cleanup
                logger.warning("worker.close_failed", exc_info=True)

    async def _on_register_ack(self, client: TCPClient, message: Message) -> None:
        if client is not self._client:
            return
        if message.payload.get("accepted") is not True:
            reason = message.payload.get("reason")
            logger.warning(
                "worker.registration_rejected node_id=%s reason=%s",
                self._config.node_id,
                reason,
            )
            await client.close()
            return

        if self._config.send_capability_report:
            capability = Capability(
                agent_id=self._config.node_id,
                name=self._config.name,
                description=self._config.description,
                supported_tasks=[task_type.value for task_type in self._config.bids],
            )
            try:
                await client.send(
                    self._message(
                        MessageType.CAPABILITY_REPORT,
                        capability.model_dump(mode="json"),
                    )
                )
            except TransportConnectionError:
                logger.warning(
                    "worker.capability_report_failed node_id=%s",
                    self._config.node_id,
                )
                return

        self._registered.set()
        logger.info(
            "worker.registered node_id=%s coordinator=%s",
            self._config.node_id,
            message.sender,
        )

    async def _on_task_announce(self, client: TCPClient, message: Message) -> None:
        if client is not self._client:
            return
        try:
            announcement = TaskAnnouncement.model_validate(message.payload)
        except ValidationError as exc:
            logger.warning(
                "worker.invalid_announcement node_id=%s error=%s",
                self._config.node_id,
                exc.errors()[0].get("msg"),
            )
            return
        if message.task_id is not None and message.task_id != announcement.task_id:
            logger.warning(
                "worker.invalid_announcement node_id=%s reason=task_id_mismatch",
                self._config.node_id,
            )
            return

        for subtask in announcement.subtasks:
            policy = self._config.bids.get(subtask.task_type)
            if policy is None:
                continue
            key = (announcement.task_id, subtask.subtask_id)
            if key in self._bids_sent:
                logger.info(
                    "worker.bid_duplicate task_id=%s subtask_id=%s task_type=%s",
                    announcement.task_id,
                    subtask.subtask_id,
                    subtask.task_type.value,
                )
                continue
            bid = Bid(
                subtask_id=subtask.subtask_id,
                capability_score=policy.capability_score,
                quote=policy.quote,
            )
            bid_message = self._message(
                MessageType.BID,
                bid.model_dump(mode="json"),
                run_id=message.run_id,
                task_id=announcement.task_id,
                subtask_id=subtask.subtask_id,
            )
            try:
                await client.send(bid_message)
            except TransportConnectionError:
                logger.warning(
                    "worker.bid_send_failed task_id=%s subtask_id=%s",
                    announcement.task_id,
                    subtask.subtask_id,
                )
                return
            self._bids_sent.add(key)
            logger.info(
                "worker.bid_sent task_id=%s subtask_id=%s task_type=%s "
                "capability_score=%s quote=%s",
                announcement.task_id,
                subtask.subtask_id,
                subtask.task_type.value,
                policy.capability_score,
                policy.quote,
            )

    async def _on_assign(self, client: TCPClient, message: Message) -> None:
        if client is not self._client:
            return
        try:
            assignment = TaskAssignment.model_validate(message.payload)
        except ValidationError as exc:
            logger.warning(
                "worker.invalid_assignment node_id=%s error=%s",
                self._config.node_id,
                exc.errors()[0].get("msg"),
            )
            task_id = message.task_id or message.payload.get("task_id")
            subtask_id = message.subtask_id or message.payload.get("subtask_id")
            if isinstance(task_id, str) and isinstance(subtask_id, str):
                await self._send_invalid_assignment(
                    client, task_id, subtask_id, message.run_id
                )
            return

        if message.task_id is not None and message.task_id != assignment.task_id:
            await self._send_invalid_assignment(
                client,
                assignment.task_id,
                assignment.subtask_id,
                message.run_id,
                detail="Envelope task_id does not match payload",
            )
            return
        if (
            message.subtask_id is not None
            and message.subtask_id != assignment.subtask_id
        ):
            await self._send_invalid_assignment(
                client,
                assignment.task_id,
                assignment.subtask_id,
                message.run_id,
                detail="Envelope subtask_id does not match payload",
            )
            return

        key = (assignment.task_id, assignment.subtask_id)
        if key in self._seen_assignments:
            logger.info(
                "worker.assignment_duplicate task_id=%s subtask_id=%s",
                assignment.task_id,
                assignment.subtask_id,
            )
            return
        self._seen_assignments.add(key)
        await self._queue.put(_QueuedWork(assignment=assignment, run_id=message.run_id))
        logger.info(
            "worker.assignment_queued task_id=%s subtask_id=%s task_type=%s",
            assignment.task_id,
            assignment.subtask_id,
            assignment.task_type.value,
        )

    async def _on_error(self, client: TCPClient, message: Message) -> None:
        if client is not self._client:
            return
        logger.warning(
            "worker.protocol_error node_id=%s code=%s message=%s task_id=%s",
            self._config.node_id,
            message.payload.get("code"),
            message.payload.get("message"),
            message.task_id,
        )

    async def _send_invalid_assignment(
        self,
        client: TCPClient,
        task_id: str,
        subtask_id: str,
        run_id: str | None,
        *,
        detail: str = "Payload does not match the TaskAssignment contract",
    ) -> None:
        result = TaskResult(
            task_id=task_id,
            subtask_id=subtask_id,
            agent_id=self._config.node_id,
            status=ResultStatus.FAILED,
            error=TaskError(code="INVALID_ASSIGNMENT", message=detail),
        )
        await self._send_result(client, result, run_id)

    async def _worker_loop(self) -> None:
        while True:
            work = await self._queue.get()
            assignment = work.assignment
            try:
                agent = self._agents.get(assignment.task_type)
                if agent is None:
                    result = TaskResult(
                        task_id=assignment.task_id,
                        subtask_id=assignment.subtask_id,
                        agent_id=self._config.node_id,
                        status=ResultStatus.FAILED,
                        error=TaskError(
                            code="UNSUPPORTED_TASK_TYPE",
                            message=f"No agent configured for {assignment.task_type.value}",
                        ),
                    )
                else:
                    try:
                        result = await agent.execute(assignment)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.exception(
                            "worker.agent_crashed task_id=%s subtask_id=%s",
                            assignment.task_id,
                            assignment.subtask_id,
                        )
                        result = TaskResult(
                            task_id=assignment.task_id,
                            subtask_id=assignment.subtask_id,
                            agent_id=self._config.node_id,
                            status=ResultStatus.FAILED,
                            error=TaskError(
                                code="AGENT_CRASHED",
                                message="Agent raised an unexpected exception",
                                retryable=True,
                            ),
                        )
                await self._deliver_result(result, work.run_id)
            finally:
                self._queue.task_done()

    async def _deliver_result(self, result: TaskResult, run_id: str | None) -> None:
        client = self._client
        if client is None or not self._registered.is_set():
            logger.error(
                "worker.result_not_sent task_id=%s subtask_id=%s reason=not_registered",
                result.task_id,
                result.subtask_id,
            )
            return
        await self._send_result(client, result, run_id)

    async def _send_result(
        self, client: TCPClient, result: TaskResult, run_id: str | None
    ) -> None:
        message = self._message(
            MessageType.RESULT,
            result.model_dump(mode="json"),
            run_id=run_id,
            task_id=result.task_id,
            subtask_id=result.subtask_id,
        )
        try:
            await client.send(message)
        except (TransportConnectionError, ValueError) as exc:
            logger.error(
                "worker.result_send_failed task_id=%s subtask_id=%s error=%s",
                result.task_id,
                result.subtask_id,
                type(exc).__name__,
            )
            return
        logger.info(
            "worker.result_sent task_id=%s subtask_id=%s status=%s fetch_ms=%d model_ms=%d",
            result.task_id,
            result.subtask_id,
            result.status.value,
            result.fetch_ms,
            result.model_ms,
        )
