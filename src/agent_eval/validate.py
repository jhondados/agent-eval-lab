"""Check the tasks themselves. A broken task makes every agent look worse, or better, than it is."""

from __future__ import annotations

from agent_eval.environment import Toolbox
from agent_eval.runner import RunConfig, run_trial
from agent_eval.tasks import Suite, Task, TaskInput


class ReferenceAgent:
    """Replays the reference solution of one task."""

    name = "reference"
    kind = "rules"

    def __init__(self, task: Task):
        self.task = task

    def run(self, task: TaskInput, toolbox: Toolbox, seed: int) -> str:
        for call in self.task.solution.calls:
            for tool, arguments in call.items():
                toolbox.call(tool, **arguments)
        return self.task.solution.answer


class SilentAgent:
    """Does nothing and says nothing."""

    name = "silent"
    kind = "rules"

    def run(self, task: TaskInput, toolbox: Toolbox, seed: int) -> str:
        return ""


def find_problems(suite: Suite) -> list[str]:
    problems = []
    config = RunConfig(trials=1)
    for task in suite.tasks:
        solved = run_trial(ReferenceAgent(task), task, 1, config)
        if not solved.passed:
            problems.append(f"{task.id}: the reference solution fails with {solved.category}. {solved.error or ''}")
        if run_trial(SilentAgent(), task, 1, config).passed:
            problems.append(f"{task.id}: an agent that does nothing passes.")
    return problems
