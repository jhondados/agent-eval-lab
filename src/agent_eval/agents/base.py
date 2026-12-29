"""The interface every agent implements."""

from __future__ import annotations

from typing import Protocol

from agent_eval.environment import Toolbox
from agent_eval.tasks import TaskInput


class InfrastructureError(Exception):
    """The model service failed. This says nothing about the quality of the agent."""


class Agent(Protocol):
    name: str
    kind: str
    """Either "rules" for a hand-written baseline or "llm"."""

    def run(self, task: TaskInput, toolbox: Toolbox, seed: int) -> str:
        """Solve the task through the toolbox and return the answer for the customer."""
        ...
