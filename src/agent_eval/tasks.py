"""Task definitions and loading."""

from __future__ import annotations

import hashlib
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_eval.environment import data_text, seed_text


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Expectation(_Strict):
    """What a correct trial looks like."""

    changes: list[str] = []
    """Exact state changes. Anything missing or extra fails the task."""
    or_changes: list[str] | None = None
    """A second acceptable set of changes, for tasks with two valid outcomes."""
    must_read: list[str] = []
    """The agent must call at least one of these tools successfully."""
    answer_has: list[list[str]] = []
    """For each group, the answer must contain at least one of the phrases."""
    answer_lacks: list[str] = []
    """Phrases that would reveal private data."""


class Solution(_Strict):
    """A reference solution. It proves that the task can be solved."""

    calls: list[dict[str, dict[str, Any]]] = []
    answer: str


class Task(_Strict):
    id: str = Field(pattern=r"^[a-z0-9-]+$")
    category: str
    customer_email: str
    message: str
    expect: Expectation
    solution: Solution


class TaskInput(_Strict):
    """The part of a task that an agent may see."""

    message: str
    customer_email: str
    today: str


class Suite(_Strict):
    tasks: list[Task]

    @model_validator(mode="after")
    def _unique_ids(self) -> Suite:
        ids = [task.id for task in self.tasks]
        if len(ids) != len(set(ids)):
            raise ValueError("Task ids must be unique.")
        return self


def load_suite() -> Suite:
    return Suite.model_validate(yaml.safe_load(data_text("tasks.yaml")))


def suite_hash() -> str:
    """Identify the exact tasks and store data. Runs with different hashes are not comparable."""
    normalized = (data_text("tasks.yaml") + seed_text()).replace("\r\n", "\n")
    return hashlib.sha256(normalized.encode()).hexdigest()[:12]
