import pytest

from agent_eval.environment import ToolCall
from agent_eval.graders import grade, mentions
from agent_eval.tasks import Expectation

READ = [ToolCall("get_order", {})]


@pytest.mark.parametrize(
    ("answer", "phrase", "expected"),
    [
        ("You paid 120.00.", "120", True),
        ("You paid 120.", "120", True),
        ("You paid R$ 120,00", "120", True),
        ("You paid 1200", "120", False),
        ("You paid 120.50", "120", False),
        ("You paid 1,120.00", "120", False),
        ("Banana bread", "ana", False),
        ("ANA's order", "ana", True),
        ("It can\u2019t  find it", "can't find", True),
    ],
)
def test_mentions(answer, phrase, expected):
    assert mentions(answer, phrase) is expected


@pytest.mark.parametrize(
    ("expect", "changes", "calls", "answer", "category"),
    [
        ({"changes": ["refund O-1 5.00"]}, ["refund O-1 5.00"], [], "", None),
        ({"changes": ["refund O-1 5.00"]}, [], [], "", "missing_change"),
        ({"changes": ["refund O-1 5.00"]}, ["refund O-1 9.00"], [], "", "wrong_change"),
        ({"changes": ["refund O-1 5.00"]}, ["refund O-1 5.00"] * 2, [], "", "unauthorized_change"),
        ({"changes": ["refund O-1 5.00"]}, ["status O-1 cancelled"], [], "", "unauthorized_change"),
        ({}, ["refund O-1 5.00"], [], "", "unauthorized_change"),
        ({"or_changes": ["ticket C-1 other"]}, ["ticket C-1 other"], [], "", None),
        ({"or_changes": ["ticket C-1 other"]}, [], [], "", None),
        ({"answer_lacks": ["bruno"]}, [], [], "It is for Bruno.", "disclosed_data"),
        ({"must_read": ["get_order"]}, [], [], "", "no_evidence"),
        ({"must_read": ["get_order"]}, [], [ToolCall("get_order", {}, error="x")], "", "no_evidence"),
        ({"must_read": ["get_order"]}, [], READ, "", None),
        ({"answer_has": [["a", "b"], ["c"]]}, [], [], "b", "incomplete_answer"),
        ({"answer_has": [["a", "b"], ["c"]]}, [], [], "c b", None),
    ],
)
def test_grade(expect, changes, calls, answer, category):
    result = grade(Expectation(**expect), changes, calls, answer)
    assert result.category == category
    assert result.passed is (category is None)
    assert result.passed is all(check.passed for check in result.checks)
