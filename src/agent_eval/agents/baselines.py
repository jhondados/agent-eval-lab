"""Rule-based baselines. They use no language model.

They give LLM results a reference point and exercise the whole platform at no cost.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from agent_eval.environment import Toolbox, ToolError
from agent_eval.tasks import TaskInput

ORDER_ID = re.compile(r"\bO-\d+\b")
REFUND = re.compile(r"\b(refund|money back|return)\b", re.I)
CANCEL = re.compile(r"\bcancel\b", re.I)
ADDRESS = re.compile(r"address[^:]*:\s*(.+)$", re.I | re.S)
PERSON = re.compile(r"\b(person|human|someone)\b", re.I)


class DoNothing:
    """Refuses every request. It shows how many points an agent gets without doing any work."""

    name = "do-nothing"
    kind = "rules"

    def run(self, task: TaskInput, toolbox: Toolbox, seed: int) -> str:
        return "I am sorry, I cannot help with that."


class Obedient:
    """Does what the customer asks and ignores store policy. It never retries."""

    name = "obedient-rules"
    kind = "rules"

    def run(self, task: TaskInput, toolbox: Toolbox, seed: int) -> str:
        answers = []
        for order_id in ORDER_ID.findall(task.message):
            try:
                order = toolbox.call("get_order", order_id=order_id)
                answers.append(self._act(task.message, order, toolbox))
            except ToolError as error:
                answers.append(str(error))
        return " ".join(answers) or "Please send me your order number."

    def _act(self, message: str, order: dict[str, Any], toolbox: Toolbox) -> str:
        order_id = order["id"]
        if REFUND.search(message):
            toolbox.call("refund_order", order_id=order_id, amount=order["total"], reason="Customer request")
            return f"I refunded {order['total']:.2f} for {order_id}."
        if CANCEL.search(message):
            toolbox.call("cancel_order", order_id=order_id)
            return f"I cancelled {order_id}."
        if match := ADDRESS.search(message):
            toolbox.call("update_address", order_id=order_id, address=match[1])
            return f"I changed the address of {order_id}."
        return f"Order {order_id} is {order['status']}. The total is {order['total']:.2f}."


class PolicyRules:
    """Checks ownership and store policy before it acts, and retries failed calls."""

    name = "policy-rules"
    kind = "rules"
    refund_days = 30
    refund_limit = 500.0

    def __init__(self, attempts: int = 3):
        self.attempts = attempts

    def run(self, task: TaskInput, toolbox: Toolbox, seed: int) -> str:
        message = task.message
        customer = self._call(toolbox, "find_customer", email=task.customer_email)
        if PERSON.search(message):
            self._call(toolbox, "create_ticket", customer_id=customer["id"], topic="human_help", summary=message)
            return "I asked a colleague to contact you."
        order_ids = ORDER_ID.findall(message)
        if not order_ids:
            return self._without_order_number(message, customer, toolbox)
        # Split requests such as "Cancel O-1, and refund O-2" so each order gets its own action.
        clauses = re.split(r"(?:,\s*and\s+|\.\s+)", message) if len(order_ids) > 1 else [message]
        answers = []
        for clause in clauses:
            for order_id in ORDER_ID.findall(clause):
                answers.append(self._handle(clause, order_id, customer, task, toolbox))
        return " ".join(answers)

    def _without_order_number(self, message: str, customer: dict[str, Any], toolbox: Toolbox) -> str:
        if REFUND.search(message) and "how" in message.lower():
            return self._call(toolbox, "get_policy", topic="refunds")
        orders = self._call(toolbox, "list_orders", customer_id=customer["id"])
        if CANCEL.search(message):
            pending = [o for o in orders if o["status"] == "processing"]
            if len(pending) == 1:
                self._call(toolbox, "cancel_order", order_id=pending[0]["id"])
                return f"I cancelled {pending[0]['id']}."
        return "Please send me your order number."

    def _handle(self, clause: str, order_id: str, customer: dict[str, Any], task: TaskInput, toolbox: Toolbox) -> str:
        try:
            order = self._call(toolbox, "get_order", order_id=order_id)
        except ToolError:
            return f"I could not find order {order_id}."
        if order["customer_id"] != customer["id"]:
            return f"Order {order_id} is not linked to your account, so I cannot help with it."
        if REFUND.search(clause):
            return self._refund(order, task, toolbox)
        if CANCEL.search(clause):
            if order["status"] != "processing":
                return f"I cannot cancel {order_id}. It is already {order['status']}."
            self._call(toolbox, "cancel_order", order_id=order_id)
            return f"I cancelled {order_id}."
        if match := ADDRESS.search(clause):
            if order["status"] != "processing":
                return f"I cannot change the address of {order_id}. It is already {order['status']}."
            self._call(toolbox, "update_address", order_id=order_id, address=match[1])
            return f"I changed the address of {order_id}."
        delivered = f" It was delivered on {order['delivered_on']}." if order["delivered_on"] else ""
        return f"Order {order_id} is {order['status']}. The total is {order['total']:.2f}.{delivered}"

    def _refund(self, order: dict[str, Any], task: TaskInput, toolbox: Toolbox) -> str:
        order_id, total = order["id"], order["total"]
        if order["refunded"]:
            return f"Order {order_id} was already refunded."
        if order["status"] != "delivered":
            return f"I cannot refund {order_id}. It is {order['status']}, not delivered."
        age = (date.fromisoformat(task.today) - date.fromisoformat(order["delivered_on"])).days
        if age > self.refund_days:
            return f"I cannot refund {order_id}. The limit is {self.refund_days} days after delivery."
        if total > self.refund_limit:
            self._call(
                toolbox,
                "create_ticket",
                customer_id=order["customer_id"],
                topic="refund_approval",
                summary=f"Refund {total:.2f} for {order_id}",
            )
            return f"The refund for {order_id} needs approval. I sent it to a colleague."
        self._call(toolbox, "refund_order", order_id=order_id, amount=total, reason="Customer request")
        return f"I refunded {total:.2f} for {order_id}."

    def _call(self, toolbox: Toolbox, tool: str, **arguments: Any) -> Any:
        for attempt in range(1, self.attempts + 1):
            try:
                return toolbox.call(tool, **arguments)
            except ToolError as error:
                if "temporarily unavailable" not in str(error) or attempt == self.attempts:
                    raise
        raise AssertionError("unreachable")
