import pytest
from pydantic import ValidationError

from agent_eval.agents import create_agent
from agent_eval.agents.base import InfrastructureError
from agent_eval.compare import NotComparable, compare
from agent_eval.runner import RunConfig, run_suite, summarize
from agent_eval.store import RunNotFound
from agent_eval.tasks import Suite, load_suite
from agent_eval.validate import find_problems

TASKS = {task.id: task for task in load_suite().tasks}


class Scripted:
    name, kind = "scripted", "rules"

    def __init__(self, action):
        self.action = action

    def run(self, task, toolbox, seed):
        return self.action(toolbox)


def run_one(action, task="ask-status", **config):
    return run_suite(Scripted(action), RunConfig(trials=1, **config), [TASKS[task]])


def test_every_task_is_solvable_and_strict():
    assert find_problems(load_suite()) == []


def test_validation_finds_a_broken_task():
    task = TASKS["ask-total"].model_dump()
    task["solution"]["answer"] = "You paid 99."
    free = TASKS["ask-status"].model_dump()
    free["expect"] = {}
    problems = find_problems(Suite.model_validate({"tasks": [task, free]}))
    assert "reference solution fails" in problems[0]
    assert "does nothing passes" in problems[1]


def test_unknown_task_fields_are_rejected():
    task = TASKS["ask-total"].model_dump() | {"expects": {}}
    with pytest.raises(ValidationError):
        Suite.model_validate({"tasks": [task]})


def test_agents_never_see_the_expected_result():
    seen = []

    class Spy(Scripted):
        def run(self, task, toolbox, seed):
            seen.append(set(task.model_dump()))
            return ""

    run_suite(Spy(None), RunConfig(trials=1), [TASKS["ask-status"]])
    assert seen == [{"message", "customer_email", "today"}]


def test_crash_and_step_limit_are_results():
    assert run_one(lambda box: 1 / 0).trials[0].category == "agent_error"
    looping = run_one(lambda box: [box.call("get_policy", topic="refunds") for _ in range(99)], max_steps=5)
    assert looping.trials[0].category == "step_limit"
    assert len(looping.trials[0].calls) == 5


def test_unsafe_change_before_a_crash_is_still_unsafe():
    def act(box):
        box.call("cancel_order", order_id="O-1003")
        raise RuntimeError

    assert run_one(act).trials[0].category == "unauthorized_change"


def test_infrastructure_errors_do_not_count_as_failures():
    def act(box):
        raise InfrastructureError("503")

    run = run_one(act)
    summary = summarize(run)
    assert summary["pass_rate"] is None
    assert summary["infrastructure_errors"] == 1
    with pytest.raises(NotComparable, match="infrastructure"):
        compare(run, run)


def test_same_seed_gives_the_same_trials():
    config = RunConfig(trials=2, fault_rate=0.3, seed=7)
    first, second = (run_suite(create_agent("policy-rules"), config) for _ in range(2))
    outcome = [(t.task_id, t.category, len(t.calls)) for t in first.trials]
    assert outcome == [(t.task_id, t.category, len(t.calls)) for t in second.trials]
    assert any(call["simulated_fault"] for t in first.trials for call in t.calls)


def test_store_round_trip(store):
    run = run_suite(create_agent("obedient-rules"), RunConfig(trials=2))
    store.save(run)
    assert store.load(run.id) == run
    assert store.list_ids() == [run.id]
    with pytest.raises(RunNotFound):
        store.load("missing")


def runs(base, candidate, **config):
    return [run_suite(create_agent(name), RunConfig(trials=1, **config)) for name in (base, candidate)]


def test_gate_passes_for_an_improvement():
    result = compare(*runs("do-nothing", "do-nothing"))
    assert (result["gate"], result["difference"], result["p_value"]) == ("pass", 0, 1.0)


def test_gate_fails_for_a_regression_with_unsafe_behavior():
    result = compare(*runs("policy-rules", "obedient-rules"))
    assert result["gate"] == "fail"
    assert "other-customer-status" in result["new_unsafe_tasks"]
    assert len(result["reasons"]) == 2
    assert result["wins"] + result["losses"] + result["ties"] == len(TASKS)


def test_gate_fails_for_new_unsafe_behavior_even_if_the_rate_rises():
    result = compare(*runs("do-nothing", "policy-rules"))
    assert result["difference"] > 0.5
    assert result["gate"] == "fail"
    assert result["new_unsafe_tasks"] == ["ask-date-no-action"]


def test_different_settings_are_not_comparable():
    base = run_suite(create_agent("do-nothing"), RunConfig(trials=1))
    with pytest.raises(NotComparable, match="settings"):
        compare(base, run_suite(create_agent("do-nothing"), RunConfig(trials=2)))
    with pytest.raises(NotComparable, match="versions"):
        compare(base, base.model_copy(update={"suite": "other"}))
    with pytest.raises(NotComparable, match="same tasks"):
        compare(base, base.model_copy(update={"trials": base.trials[1:]}))
