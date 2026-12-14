"""Enumerations shared by the protocol and application layers."""

from enum import StrEnum


class MessageType(StrEnum):
    """Message types defined by protocol V1.0."""

    REGISTER = "REGISTER"
    REGISTER_ACK = "REGISTER_ACK"
    CAPABILITY_REPORT = "CAPABILITY_REPORT"
    TASK_ASSIGN = "TASK_ASSIGN"
    TASK_ACCEPTED = "TASK_ACCEPTED"
    TASK_PROGRESS = "TASK_PROGRESS"
    TASK_RESULT = "TASK_RESULT"
    ERROR = "ERROR"
    HEARTBEAT = "HEARTBEAT"
