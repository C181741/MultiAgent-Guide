"""Public interface for the TCP/JSON wire protocol."""

from contracts.enums import MessageType
from contracts.message import Message

from .codec import (
    MAX_PAYLOAD_SIZE,
    PROTOCOL_VERSION,
    FrameError,
    MessageCodecError,
    ProtocolError,
    decode_json,
    encode_json,
    encode_message,
    read_message,
)

__all__ = [
    "MAX_PAYLOAD_SIZE",
    "PROTOCOL_VERSION",
    "FrameError",
    "Message",
    "MessageCodecError",
    "MessageType",
    "ProtocolError",
    "decode_json",
    "encode_json",
    "encode_message",
    "read_message",
]
