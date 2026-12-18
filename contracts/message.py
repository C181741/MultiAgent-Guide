"""Shared message envelope for the TCP/JSON protocol."""

from datetime import datetime, timezone
from uuid import UUID

from pydantic import BaseModel, field_validator


class Message(BaseModel):
    """Envelope exchanged by the Coordinator and Agent nodes."""

    version: str
    message_id: str
    type: str
    sender: str
    receiver: str
    run_id: str | None = None
    task_id: str | None = None
    subtask_id: str | None = None
    timestamp: datetime
    payload: dict

    @field_validator("message_id")
    @classmethod
    def validate_message_id(cls, value: str) -> str:
        UUID(value)
        return value

    @field_validator("timestamp", mode="before")
    @classmethod
    def normalize_timestamp(cls, value: object) -> datetime:
        if isinstance(value, str):
            value = datetime.fromisoformat(value)

        if not isinstance(value, datetime) or value.utcoffset() is None:
            raise ValueError("timestamp must be an ISO 8601 datetime with a time zone")

        try:
            return value.astimezone(timezone.utc)
        except OverflowError as exc:
            raise ValueError("timestamp is out of range in UTC") from exc
