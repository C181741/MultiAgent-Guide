import unittest
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from contracts.enums import MessageType
from contracts.message import Message
from contracts.task import (
    Bid,
    Preference,
    TaskAnnouncement,
    TaskAssignment,
    TaskType,
)
from contracts.task_result import Evidence, Finding, ResultStatus, TaskResult
from internal.agent import WorkerConfig, WorkerRole, create_agents
from internal.protocol import PROTOCOL_VERSION, decode_json, encode_json

ROOT = Path(__file__).resolve().parents[1]
SHA = "a" * 40


def make_message(kind: MessageType, **kwargs: object) -> Message:
    values = {
        "version": PROTOCOL_VERSION,
        "message_id": str(uuid4()),
        "type": kind,
        "sender": "agent-c",
        "receiver": "coordinator",
        "timestamp": datetime.now(UTC),
        "payload": {},
    }
    values.update(kwargs)
    return Message.model_validate(values)


class BiddingContractTests(unittest.TestCase):
    def test_message_supports_subtask_id_and_round_trips(self):
        message = make_message(
            MessageType.BID,
            run_id="run-1",
            task_id="task-1",
            subtask_id="sub-minimal",
            payload={"subtask_id": "sub-minimal", "capability_score": 95, "quote": 45},
        )
        self.assertEqual(message.subtask_id, "sub-minimal")
        self.assertEqual(decode_json(encode_json(message)), message)
        self.assertEqual(
            {"TASK_ANNOUNCE", "BID", "ASSIGN", "RESULT"}.issubset(
                set(MessageType.__members__)
            ),
            True,
        )

    def test_announcement_assignment_and_bid_validate(self):
        announcement = TaskAnnouncement.model_validate(
            {
                "task_id": "task-1",
                "repository_url": "https://github.com/acme/demo",
                "repository_ref": "main",
                "preference": "cost_first",
                "weights": {"capability": 0.3, "price": 0.7},
                "bid_window_ms": 2000,
                "subtasks": [
                    {
                        "subtask_id": "sub-1",
                        "task_type": "MINIMAL_EXAMPLE",
                        "material_scope": ["README.md", "examples/**"],
                        "timeout_seconds": 60,
                    }
                ],
            }
        )
        self.assertEqual(announcement.preference, Preference.COST_FIRST)
        self.assertEqual(announcement.subtasks[0].task_type, TaskType.MINIMAL_EXAMPLE)

        bid = Bid(subtask_id="sub-1", capability_score=95, quote=45)
        self.assertEqual(bid.quote, 45)
        with self.assertRaises(ValidationError):
            Bid(subtask_id="sub-1", capability_score=101, quote=0)
        with self.assertRaises(ValidationError):
            Bid(subtask_id="sub-1", capability_score=100, quote=-1)

        assignment = TaskAssignment(
            task_id="task-1",
            subtask_id="sub-1",
            task_type=TaskType.MINIMAL_EXAMPLE,
            repository_url="https://github.com/acme/demo",
            commit_sha=SHA,
            material_scope=["README.md", "examples/**"],
            output_requirements={"language": "zh-CN"},
        )
        self.assertEqual(assignment.commit_sha, SHA)
        with self.assertRaises(ValidationError):
            TaskAssignment.model_validate(
                assignment.model_dump() | {"commit_sha": "main"}
            )

    def test_task_result_rejects_broken_source_references(self):
        result = TaskResult(
            task_id="task-1",
            subtask_id="sub-1",
            agent_id="agent-b",
            status=ResultStatus.SUCCEEDED,
            findings=[Finding(id="f1", text="需要 Python 3.12", source_ids=["e1"])],
            sources=[
                Evidence(
                    id="e1",
                    source="https://github.com/acme/demo/blob/"
                    + SHA
                    + "/pyproject.toml",
                    locator="L4-L4",
                    claim="需要 Python 3.12",
                )
            ],
            fetch_ms=12,
            model_ms=34,
        )
        self.assertEqual(result.sources[0].claim, "需要 Python 3.12")
        with self.assertRaises(ValidationError):
            TaskResult.model_validate(
                result.model_dump()
                | {"findings": [{"id": "f1", "text": "x", "source_ids": ["missing"]}]}
            )
        with self.assertRaises(ValidationError):
            TaskResult.model_validate(result.model_dump() | {"fetch_ms": -1})


class WorkerConfigTests(unittest.TestCase):
    def test_three_configs_have_expected_roles_and_bids(self):
        expected = {
            "b": ("agent-b", WorkerRole.B, {"INSTALL_DEPENDENCIES", "MINIMAL_EXAMPLE"}),
            "c": ("agent-c", WorkerRole.C, {"MINIMAL_EXAMPLE"}),
            "d": ("agent-d", WorkerRole.D, {"COMMON_ISSUES"}),
        }
        for suffix, (node_id, role, bids) in expected.items():
            with self.subTest(suffix=suffix):
                config = WorkerConfig.from_file(
                    ROOT / "configs" / f"agent-{suffix}.json"
                )
                self.assertEqual((config.node_id, config.role), (node_id, role))
                self.assertEqual({kind.value for kind in config.bids}, bids)
                agents = create_agents(config, object(), lambda _url, _sha: object())
                self.assertEqual(set(agents), set(config.bids))

        config_b = WorkerConfig.from_file(ROOT / "configs" / "agent-b.json")
        self.assertEqual(config_b.bids[TaskType.MINIMAL_EXAMPLE].capability_score, 70)
        self.assertEqual(config_b.bids[TaskType.MINIMAL_EXAMPLE].quote, 15)
        config_c = WorkerConfig.from_file(ROOT / "configs" / "agent-c.json")
        self.assertEqual(config_c.bids[TaskType.MINIMAL_EXAMPLE].capability_score, 95)
        self.assertEqual(config_c.bids[TaskType.MINIMAL_EXAMPLE].quote, 45)


if __name__ == "__main__":
    unittest.main()
