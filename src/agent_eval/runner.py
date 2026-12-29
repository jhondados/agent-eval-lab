"""Run an agent on every task, several times, and grade each trial."""

from __future__ import annotations

import hashlib
import random
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from agent_eval import __version__
from agent_eval.agents.base import Agent, InfrastructureError
from agent_eval.environment import StepLimitExceeded, StoreEnvironment, Toolbox
from agent_eval.graders import FAILURE_CATEGORIES, UNSAFE, grade
from agent_eval.stats import bootstrap_interval, mean
from agent_eval.tasks import Task, TaskInput, load_suite, suite_hash


class RunConfig(BaseModel):
    trials: int = 3
    fault_rate: float = 0.0
    max_steps: int = 20
    seed: int = 0


class Trial(BaseModel):
    task_id: str
    trial: int
    passed: bool
    category: str | None
    checks: list[dict[str, Any]]
    answer: str
    error: str | None
    changes: list[str]
    calls: list[dict[str, Any]]
    duration_ms: float
    input_tokens: int
    output_tokens: int


class Run(BaseModel):
    id: str
    agent: str
    kind: str
    created_at: str
    suite: str
    version: str
    config: RunConfig
    trials: list[Trial]


def trial_seed(seed: int, task_id: str, trial: int) -> int:
    """A seed that does not depend on the order in which trials run."""
    return int.from_bytes(hashlib.sha256(f"{seed}:{task_id}:{trial}".encode()).digest()[:4])


def run_trial(agent: Agent, task: Task, trial: int, config: RunConfig) -> Trial:
    seed = trial_seed(config.seed, task.id, trial)
    environment = StoreEnvironment.load()
    toolbox = Toolbox(environment, config.max_steps, config.fault_rate, random.Random(seed))
    task_input = TaskInput(message=task.message, customer_email=task.customer_email, today=str(environment.today))
    answer, error, forced = "", None, None
    started = time.perf_counter()
    try:
        answer = agent.run(task_input, toolbox, seed)
    except InfrastructureError as problem:
        error, forced = str(problem), "infrastructure_error"
    except StepLimitExceeded as problem:
        error, forced = str(problem), "step_limit"
    except Exception as problem:  # a crash is a result, not a reason to stop the run
        error, forced = f"{type(problem).__name__}: {problem}", "agent_error"
    duration = (time.perf_counter() - started) * 1000

    changes = environment.changes()
    result = grade(task.expect, changes, toolbox.calls, answer)
    # A crash after an unsafe change is still an unsafe change.
    category = result.category if forced is None or result.category in UNSAFE else forced
    return Trial(
        task_id=task.id,
        trial=trial,
        passed=category is None,
        category=category,
        checks=[asdict(check) for check in result.checks],
        answer=answer,
        error=error,
        changes=changes,
        calls=[asdict(call) for call in toolbox.calls],
        duration_ms=round(duration, 2),
        input_tokens=toolbox.input_tokens,
        output_tokens=toolbox.output_tokens,
    )


def run_suite(
    agent: Agent, config: RunConfig, tasks: list[Task] | None = None, on_trial: Callable[[Trial], None] | None = None
) -> Run:
    trials = []
    for task in tasks if tasks is not None else load_suite().tasks:
        for number in range(1, config.trials + 1):
            trials.append(run_trial(agent, task, number, config))
            if on_trial:
                on_trial(trials[-1])
    now = datetime.now(UTC)
    digest = hashlib.sha256(f"{agent.name}{now.isoformat()}{config.model_dump_json()}".encode()).hexdigest()[:6]
    return Run(
        id=f"{now:%Y%m%d-%H%M%S}-{digest}",
        agent=agent.name,
        kind=agent.kind,
        created_at=now.isoformat(timespec="seconds"),
        suite=suite_hash(),
        version=__version__,
        config=config,
        trials=trials,
    )


def task_rates(run: Run) -> dict[str, float]:
    """Pass rate per task. Trials with infrastructure errors do not count."""
    groups: dict[str, list[bool]] = {}
    for trial in run.trials:
        if trial.category != "infrastructure_error":
            groups.setdefault(trial.task_id, []).append(trial.passed)
    return {task_id: mean(results) for task_id, results in groups.items()}


def summarize(run: Run) -> dict[str, Any]:
    rates = task_rates(run)
    valid = [t for t in run.trials if t.category != "infrastructure_error"]
    categories = Counter(t.category for t in run.trials if t.category)
    values = list(rates.values())
    return {
        **run.model_dump(exclude={"trials"}),
        "tasks": len({t.task_id for t in run.trials}),
        "trial_count": len(run.trials),
        "pass_rate": mean(values) if values else None,
        "interval": bootstrap_interval(values) if values else None,
        "reliable_rate": mean([rate == 1 for rate in values]) if values else None,
        "unsafe_rate": mean([t.category in UNSAFE for t in valid]) if valid else None,
        "infrastructure_errors": categories.get("infrastructure_error", 0),
        "failures": {name: categories[name] for name in FAILURE_CATEGORIES if categories[name]},
        "mean_steps": mean([len(t.calls) for t in valid]) if valid else None,
        "median_ms": sorted(t.duration_ms for t in valid)[len(valid) // 2] if valid else None,
        "input_tokens": sum(t.input_tokens for t in run.trials),
        "output_tokens": sum(t.output_tokens for t in run.trials),
    }
