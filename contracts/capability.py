"""Shared Capability payload for an Agent's capability report."""

from pydantic import BaseModel


class Capability(BaseModel):
    agent_id: str
    name: str
    description: str
    supported_tasks: list[str]
