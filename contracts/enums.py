"""Enumerations shared by the protocol and application layers."""

from enum import StrEnum


class MessageType(StrEnum):
    """Message types defined by the original protocol and the bidding extension.

    The message types below ``CAPABILITY_REPORT`` belong to the original static
    capability model.  The four types after it implement the bid-based
    scheduling flow used by the guide generator.
    """

    REGISTER = "REGISTER"
    REGISTER_ACK = "REGISTER_ACK"
    CAPABILITY_REPORT = "CAPABILITY_REPORT"
    TASK_ASSIGN = "TASK_ASSIGN"
    TASK_ACCEPTED = "TASK_ACCEPTED"
    TASK_PROGRESS = "TASK_PROGRESS"
    TASK_RESULT = "TASK_RESULT"
    ERROR = "ERROR"
    HEARTBEAT = "HEARTBEAT"

    # Bidding extension (V1.1 draft).
    TASK_ANNOUNCE = "TASK_ANNOUNCE"
    BID = "BID"
    ASSIGN = "ASSIGN"
    RESULT = "RESULT"
