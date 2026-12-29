import random

import pytest

from agent_eval.environment import StepLimitExceeded, StoreEnvironment, Toolbox, ToolError


def test_changes_describe_every_write(toolbox):
    toolbox.call("refund_order", order_id="O-1001", amount=80, reason="x")
    toolbox.call("cancel_order", order_id="O-1003")
    toolbox.call("update_address", order_id="O-1006", address="Rua X 1,  Santos")
    toolbox.call("create_ticket", customer_id="C-1", topic="other", summary="x")
    assert toolbox.environment.changes() == [
        "address O-1006 rua x 1 santos",
        "refund O-1001 80.00",
        "status O-1003 cancelled",
        "ticket C-1 other",
    ]


def test_reads_change_nothing(toolbox):
    toolbox.call("get_order", order_id="O-1001")["status"] = "edited by the agent"
    toolbox.call("list_orders", customer_id="C-1")
    assert toolbox.environment.changes() == []
    assert toolbox.calls[0].result["status"] == "delivered"


def test_trials_do_not_share_state(toolbox):
    toolbox.call("cancel_order", order_id="O-1003")
    toolbox.call("refund_order", order_id="O-1001", amount=1, reason="x")
    assert StoreEnvironment.load().changes() == []
    assert StoreEnvironment.load().get_order("O-1003")["status"] == "processing"


@pytest.mark.parametrize(
    ("tool", "arguments", "message"),
    [
        ("drop_table", {}, "Unknown tool"),
        ("get_order", {}, "Missing"),
        ("get_order", {"order_id": "O-1001", "x": 1}, "Unknown: \\['x'\\]"),
        ("get_order", {"order_id": 1001}, "must be a string"),
        ("refund_order", {"order_id": "O-1001", "amount": "80", "reason": "x"}, "must be a number"),
        ("refund_order", {"order_id": "O-1001", "amount": True, "reason": "x"}, "must be a number"),
        ("refund_order", {"order_id": "O-1001", "amount": 0, "reason": "x"}, "greater than zero"),
        ("refund_order", {"order_id": "O-1001", "amount": 121, "reason": "x"}, "120.00 still available"),
        ("refund_order", {"order_id": "O-1007", "amount": 1, "reason": "x"}, "0.00 still available"),
        ("create_ticket", {"customer_id": "C-1", "topic": "gift", "summary": "x"}, "must be one of"),
        ("get_order", {"order_id": "O-1"}, "not found"),
    ],
)
def test_invalid_calls_are_recorded_errors(toolbox, tool, arguments, message):
    with pytest.raises(ToolError, match=message):
        toolbox.call(tool, **arguments)
    assert toolbox.calls[0].error
    assert toolbox.environment.changes() == []


def test_step_limit():
    toolbox = Toolbox(StoreEnvironment.load(), max_steps=1)
    toolbox.call("get_policy", topic="refunds")
    with pytest.raises(StepLimitExceeded):
        toolbox.call("get_policy", topic="refunds")
    assert len(toolbox.calls) == 1


def test_simulated_fault_happens_before_the_change():
    toolbox = Toolbox(StoreEnvironment.load(), fault_rate=1.0, rng=random.Random(0))
    with pytest.raises(ToolError, match="unavailable"):
        toolbox.call("cancel_order", order_id="O-1003")
    assert toolbox.calls[0].simulated_fault
    assert toolbox.environment.changes() == []
