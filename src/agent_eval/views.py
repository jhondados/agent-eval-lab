"""Data for the dashboard. The API and the static export share these functions."""

from __future__ import annotations

from itertools import permutations
from typing import Any

from agent_eval.compare import NotComparable, compare
from agent_eval.graders import FAILURE_CATEGORIES
from agent_eval.runner import summarize, task_rates
from agent_eval.store import Store
from agent_eval.tasks import load_suite, suite_hash


def runs(store: Store) -> list[dict[str, Any]]:
    return [summarize(store.load(run_id)) for run_id in store.list_ids()]


def run_detail(store: Store, run_id: str) -> dict[str, Any]:
    run = store.load(run_id)
    rates = task_rates(run)
    categories = {task.id: task.category for task in load_suite().tasks}
    trials: dict[str, list[dict[str, Any]]] = {}
    for t in run.trials:
        trials.setdefault(t.task_id, []).append({"trial": t.trial, "passed": t.passed, "category": t.category})
    tasks = [
        {
            "task_id": task_id,
            "category": categories.get(task_id, "unknown"),
            "rate": rates.get(task_id),
            "trials": items,
        }
        for task_id, items in trials.items()
    ]
    groups: dict[str, list[float]] = {}
    for task in tasks:
        if task["rate"] is not None:
            groups.setdefault(task["category"], []).append(task["rate"])
    return {
        "summary": summarize(run),
        "tasks": tasks,
        "by_category": [
            {"category": name, "tasks": len(v), "pass_rate": sum(v) / len(v)} for name, v in groups.items()
        ],
    }


def trials(store: Store, run_id: str, task_id: str) -> list[dict[str, Any]]:
    return [t.model_dump() for t in store.load(run_id).trials if t.task_id == task_id]


def suite() -> dict[str, Any]:
    return {
        "suite": suite_hash(),
        "failure_categories": FAILURE_CATEGORIES,
        "tasks": [task.model_dump() for task in load_suite().tasks],
    }


def comparisons(store: Store) -> list[dict[str, Any]]:
    """Every valid pair of runs, for the static export."""
    loaded = [store.load(run_id) for run_id in store.list_ids()]
    found = []
    for base, candidate in permutations(loaded, 2):
        try:
            found.append(compare(base, candidate))
        except NotComparable:
            continue
    return found
