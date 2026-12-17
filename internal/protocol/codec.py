"""UTF-8 JSON serialization and length-prefixed TCP frames."""

import json
import math
from asyncio import IncompleteReadError, StreamReader
from struct import Struct
from typing import Never

from contracts.message import Message

PROTOCOL_VERSION = "1.0"
MAX_PAYLOAD_SIZE = 4 * 1024 * 1024
_FRAME_HEADER = Struct(">I")


class ProtocolError(ValueError):
    """A message could not be encoded or decoded according to the protocol."""


class MessageCodecError(ProtocolError):
    """A message body is invalid UTF-8 JSON or violates the Message schema."""


class FrameError(ProtocolError):
    """A frame declares an invalid length or ends before it is complete."""


def encode_json(message: Message) -> bytes:
    """Serialize a message as UTF-8 JSON without a frame header."""
    try:
        envelope = message.model_dump(mode="json", exclude={"payload"})
        envelope["payload"] = message.payload
        return json.dumps(
            envelope,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise MessageCodecError("Message cannot be encoded as UTF-8 JSON") from exc


def decode_json(payload: bytes) -> Message:
    """Decode one UTF-8 JSON object and validate the shared envelope."""
    try:
        data = json.loads(
            payload.decode("utf-8"),
            parse_constant=_reject_nonfinite_constant,
            parse_float=_parse_finite_float,
        )
    except (ValueError, RecursionError) as exc:
        raise MessageCodecError("Message body is not valid UTF-8 JSON") from exc

    try:
        return Message.model_validate(data)
    except ValueError as exc:
        raise MessageCodecError("Message body does not match the Message schema") from exc


def encode_message(message: Message) -> bytes:
    """Return one complete frame, ready to write to the TCP stream."""
    payload = encode_json(message)
    _validate_payload_size(len(payload))
    return _FRAME_HEADER.pack(len(payload)) + payload


async def read_message(reader: StreamReader) -> Message | None:
    """Read one frame, returning None when EOF occurs between frames.

    After a FrameError the caller must discard the stream.
    A MessageCodecError consumes the declared frame and preserves its boundary.
    """
    try:
        header = await reader.readexactly(_FRAME_HEADER.size)
    except IncompleteReadError as exc:
        if not exc.partial:
            return None
        raise FrameError("Connection ended inside the frame header") from exc

    (payload_size,) = _FRAME_HEADER.unpack(header)
    _validate_payload_size(payload_size)

    try:
        payload = await reader.readexactly(payload_size)
    except IncompleteReadError as exc:
        raise FrameError("Connection ended inside the frame payload") from exc

    return decode_json(payload)


def _validate_payload_size(size: int) -> None:
    if size == 0:
        raise FrameError("Frame payload must not be empty")
    if size > MAX_PAYLOAD_SIZE:
        raise FrameError(f"Frame payload exceeds {MAX_PAYLOAD_SIZE} bytes")


def _reject_nonfinite_constant(token: str) -> Never:
    raise ValueError(f"Invalid JSON numeric constant: {token}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("JSON number is outside the supported floating-point range")
    return value
