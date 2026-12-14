import asyncio
import json
import unittest
from datetime import datetime, timezone
from struct import pack, unpack
from uuid import uuid4

from pydantic import ValidationError

from internal.protocol import (
    MAX_PAYLOAD_SIZE,
    PROTOCOL_VERSION,
    FrameError,
    Message,
    MessageCodecError,
    MessageType,
    decode_json,
    encode_json,
    encode_message,
    read_message,
)


def make_message(**payload: object) -> Message:
    return Message(
        version=PROTOCOL_VERSION,
        message_id=str(uuid4()),
        type=MessageType.REGISTER,
        sender="agent-analyst",
        receiver="coordinator",
        timestamp=datetime(2026, 12, 14, tzinfo=timezone.utc),
        payload=payload,
    )


class MessageContractTests(unittest.TestCase):
    def test_normalizes_timestamp_and_defaults_optional_ids_to_null(self):
        data = make_message(name="仓库分析").model_dump(mode="json", exclude={"run_id", "task_id"})
        data["timestamp"] = "2026-12-14T08:00:00+08:00"

        message = Message.model_validate(data)

        self.assertEqual(message.timestamp, datetime(2026, 12, 14, tzinfo=timezone.utc))
        self.assertIs(message.timestamp.tzinfo, timezone.utc)
        self.assertIsNone(message.run_id)
        self.assertIsNone(message.task_id)
        self.assertEqual(json.loads(encode_json(message))["timestamp"], "2026-12-14T00:00:00Z")

    def test_rejects_invalid_uuid_naive_datetime_and_non_object_payload(self):
        data = make_message().model_dump(mode="json")
        for field, value in (
            ("message_id", "not-a-uuid"),
            ("timestamp", "2026-12-14T00:00:00"),
            ("payload", ["not an object"]),
        ):
            with self.subTest(field=field), self.assertRaises(ValidationError) as failure:
                Message.model_validate(data | {field: value})
            self.assertEqual(failure.exception.errors()[0]["loc"], (field,))


class MessageCodecTests(unittest.TestCase):
    def test_frame_length_counts_utf8_bytes(self):
        message = make_message(name="仓库分析", accepted=True)
        frame = encode_message(message)
        payload = frame[4:]

        self.assertEqual(unpack(">I", frame[:4]), (len(payload),))
        self.assertIn("仓库分析".encode("utf-8"), payload)
        self.assertEqual(decode_json(payload), message)
        self.assertIsNone(json.loads(payload)["task_id"])

    def test_rejects_invalid_json_and_message_envelopes(self):
        for payload in (b"\xff", b"{", b"{}", b"[]"):
            with self.subTest(payload=payload), self.assertRaises(MessageCodecError):
                decode_json(payload)

    def test_rejects_nonfinite_payload_numbers(self):
        encoded = encode_json(make_message(number=None))
        for number in (b"NaN", b"Infinity", b"1e400"):
            payload = encoded.replace(b'"number":null', b'"number":' + number)
            with self.subTest(number=number), self.assertRaises(MessageCodecError):
                decode_json(payload)

        with self.assertRaises(MessageCodecError):
            encode_json(make_message(number=float("inf")))

    def test_preserves_unknown_type_for_transport(self):
        data = make_message().model_dump(mode="json")
        data["type"] = "FUTURE_TYPE"
        data["version"] = "2.0"

        message = decode_json(json.dumps(data).encode("utf-8"))

        self.assertEqual(message.type, "FUTURE_TYPE")
        self.assertEqual(message.version, "2.0")


class FrameTests(unittest.IsolatedAsyncioTestCase):
    async def test_reads_split_header_and_body_then_buffered_frame(self):
        reader = asyncio.StreamReader()
        first = make_message(name="仓库分析")
        second = make_message(name="部署")
        first_frame = encode_message(first)

        reader.feed_data(first_frame[:2])
        pending = asyncio.create_task(read_message(reader))
        await asyncio.sleep(0)
        self.assertFalse(pending.done())

        reader.feed_data(first_frame[2:8])
        await asyncio.sleep(0)
        self.assertFalse(pending.done())

        reader.feed_data(first_frame[8:] + encode_message(second))
        reader.feed_eof()
        self.assertEqual(await pending, first)
        self.assertEqual(await read_message(reader), second)
        self.assertIsNone(await read_message(reader))

    async def test_rejects_invalid_lengths_before_reading_payload(self):
        for length in (0, MAX_PAYLOAD_SIZE + 1):
            with self.subTest(length=length):
                reader = asyncio.StreamReader()
                reader.feed_data(pack(">I", length))
                with self.assertRaises(FrameError):
                    await asyncio.wait_for(read_message(reader), timeout=1)

    async def test_rejects_truncated_header_and_payload(self):
        for data in (b"\x00\x00", pack(">I", 2) + b"{"):
            with self.subTest(data=data):
                reader = asyncio.StreamReader()
                reader.feed_data(data)
                reader.feed_eof()
                with self.assertRaises(FrameError):
                    await read_message(reader)

    async def test_invalid_json_frame_preserves_next_frame(self):
        message = make_message()
        reader = asyncio.StreamReader()
        reader.feed_data(pack(">I", 1) + b"{" + encode_message(message))
        reader.feed_eof()

        with self.assertRaises(MessageCodecError):
            await read_message(reader)
        self.assertEqual(await read_message(reader), message)

    async def test_accepts_exact_limit_and_rejects_larger_outgoing_frame(self):
        message = make_message(text="")
        padding_size = MAX_PAYLOAD_SIZE - len(encode_json(message))
        message.payload["text"] = "x" * padding_size

        reader = asyncio.StreamReader()
        reader.feed_data(encode_message(message))
        self.assertEqual(await read_message(reader), message)

        message.payload["text"] += "x"
        with self.assertRaises(FrameError):
            encode_message(message)
