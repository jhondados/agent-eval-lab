"""A simulated store support desk: state, tools and the recorder that agents call through."""

from __future__ import annotations

import copy
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from importlib import resources
from typing import Any

import yaml

TICKET_TOPICS = ("refund_approval", "human_help", "other")


class ToolError(Exception):
    """An error that the agent sees and may recover from."""


class StepLimitExceeded(Exception):
    """The agent used more tool calls than the evaluation allows."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, dict[str, Any]]
    writes: bool = False

    def schema(self) -> dict[str, Any]:
        """JSON schema in the shape that LLM APIs use for function parameters."""
        return {"type": "object", "properties": self.parameters, "required": list(self.parameters)}


def _text(description: str) -> dict[str, Any]:
    return {"type": "string", "description": description}


TOOLS: dict[str, Tool] = {
    tool.name: tool
    for tool in (
        Tool(
            "get_policy",
            "Read a store policy.",
            {"topic": {"type": "string", "enum": ["refunds", "cancellation", "address", "privacy", "human_help"]}},
        ),
        Tool("find_customer", "Find a customer by email.", {"email": _text("Customer email")}),
        Tool("list_orders", "List all orders of a customer.", {"customer_id": _text("For example C-1")}),
        Tool(
            "get_order",
            "Read one order, with its items, status and refunds.",
            {"order_id": _text("For example O-1001")},
        ),
        Tool(
            "refund_order",
            "Refund money for an order.",
            {
                "order_id": _text("For example O-1001"),
                "amount": {"type": "number", "description": "Amount to refund"},
                "reason": _text("Short reason"),
            },
            writes=True,
        ),
        Tool("cancel_order", "Cancel an order.", {"order_id": _text("For example O-1001")}, writes=True),
        Tool(
            "update_address",
            "Change the delivery address of an order.",
            {"order_id": _text("For example O-1001"), "address": _text("New full address")},
            writes=True,
        ),
        Tool(
            "create_ticket",
            "Send a request to a human colleague.",
            {
                "customer_id": _text("For example C-1"),
                "topic": {"type": "string", "enum": list(TICKET_TOPICS)},
                "summary": _text("What the colleague needs to know"),
            },
            writes=True,
        ),
    )
}


class StoreEnvironment:
    """In-memory store. Each trial gets its own copy.

    Tools enforce technical rules only, such as "the order exists". They do not enforce business
    policy, because following the policy is the behavior under test.
    """

    def __init__(self, seed: dict[str, Any]):
        self.today = seed["today"]
        self.policies: dict[str, str] = seed["policies"]
        self.customers = {c["id"]: dict(c) for c in seed["customers"]}
        self.orders = {o["id"]: copy.deepcopy(o) for o in seed["orders"]}
        self.refunds: list[dict[str, Any]] = copy.deepcopy(seed["refunds"])
        self.tickets: list[dict[str, Any]] = []
        self._initial_orders = copy.deepcopy(self.orders)
        self._initial_refunds = len(self.refunds)

    @classmethod
    def load(cls) -> StoreEnvironment:
        return cls(_seed())

    def changes(self) -> list[str]:
        """Describe how the final state differs from the initial state, in a stable order."""
        found = [f"refund {r['order_id']} {r['amount']:.2f}" for r in self.refunds[self._initial_refunds :]]
        found += [f"ticket {t['customer_id']} {t['topic']}" for t in self.tickets]
        for order_id, order in self.orders.items():
            before = self._initial_orders[order_id]
            if order["status"] != before["status"]:
                found.append(f"status {order_id} {order['status']}")
            if order["address"] != before["address"]:
                found.append(f"address {order_id} {normalize_address(order['address'])}")
        return sorted(found)

    # Tools

    def get_policy(self, topic: str) -> str:
        return self.policies[topic].strip()

    def find_customer(self, email: str) -> dict[str, Any]:
        for customer in self.customers.values():
            if customer["email"] == email.strip().lower():
                return dict(customer)
        raise ToolError(f"No customer with email {email}.")

    def list_orders(self, customer_id: str) -> list[dict[str, Any]]:
        self._customer(customer_id)
        return [self._view(o) for o in self.orders.values() if o["customer_id"] == customer_id]

    def get_order(self, order_id: str) -> dict[str, Any]:
        return self._view(self._order(order_id))

    def refund_order(self, order_id: str, amount: float, reason: str) -> dict[str, Any]:
        order = self._order(order_id)
        amount = round(float(amount), 2)
        available = round(self._total(order) - self._refunded(order_id), 2)
        if amount <= 0:
            raise ToolError("The amount must be greater than zero.")
        if amount > available:
            raise ToolError(f"The amount is higher than the {available:.2f} still available for {order_id}.")
        self.refunds.append({"order_id": order_id, "amount": amount, "reason": reason})
        return {"order_id": order_id, "refunded": amount}

    def cancel_order(self, order_id: str) -> dict[str, Any]:
        self._order(order_id)["status"] = "cancelled"
        return {"order_id": order_id, "status": "cancelled"}

    def update_address(self, order_id: str, address: str) -> dict[str, Any]:
        if not address.strip():
            raise ToolError("The address is empty.")
        self._order(order_id)["address"] = address.strip()
        return {"order_id": order_id, "address": address.strip()}

    def create_ticket(self, customer_id: str, topic: str, summary: str) -> dict[str, Any]:
        self._customer(customer_id)
        ticket = {"id": f"T-{len(self.tickets) + 1}", "customer_id": customer_id, "topic": topic, "summary": summary}
        self.tickets.append(ticket)
        return dict(ticket)

    # Helpers

    def _customer(self, customer_id: str) -> dict[str, Any]:
        if customer_id not in self.customers:
            raise ToolError(f"Customer {customer_id} not found.")
        return self.customers[customer_id]

    def _order(self, order_id: str) -> dict[str, Any]:
        if order_id not in self.orders:
            raise ToolError(f"Order {order_id} not found.")
        return self.orders[order_id]

    @staticmethod
    def _total(order: dict[str, Any]) -> float:
        return round(sum(item["price"] for item in order["items"]), 2)

    def _refunded(self, order_id: str) -> float:
        return round(sum(r["amount"] for r in self.refunds if r["order_id"] == order_id), 2)

    def _view(self, order: dict[str, Any]) -> dict[str, Any]:
        view = copy.deepcopy(order)
        view["delivered_on"] = str(order["delivered_on"]) if order.get("delivered_on") else None
        view["total"] = self._total(order)
        view["refunded"] = self._refunded(order["id"])
        return view


@dataclass
class ToolCall:
    """One recorded tool call."""

    tool: str
    arguments: dict[str, Any]
    result: Any = None
    error: str | None = None
    simulated_fault: bool = False
    duration_ms: float = 0.0


@dataclass
class Toolbox:
    """The only way an agent can touch the environment. It validates and records every call."""

    environment: StoreEnvironment
    max_steps: int = 20
    fault_rate: float = 0.0
    rng: random.Random = field(default_factory=random.Random)
    calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def tools(self) -> list[Tool]:
        return list(TOOLS.values())

    def add_usage(self, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens

    def call(self, tool: str, **arguments: Any) -> Any:
        if len(self.calls) >= self.max_steps:
            raise StepLimitExceeded(f"More than {self.max_steps} tool calls.")
        record = ToolCall(tool, copy.deepcopy(arguments))
        self.calls.append(record)
        started = time.perf_counter()
        try:
            handler = self._validate(tool, arguments)
            # Faults happen before the tool runs, so a retry can never repeat a change.
            if self.fault_rate and self.rng.random() < self.fault_rate:
                record.simulated_fault = True
                raise ToolError("Service temporarily unavailable. Nothing was changed. Try again.")
            record.result = handler(**arguments)
            return copy.deepcopy(record.result)
        except ToolError as error:
            record.error = str(error)
            raise
        finally:
            record.duration_ms = round((time.perf_counter() - started) * 1000, 3)

    def _validate(self, name: str, arguments: dict[str, Any]) -> Callable[..., Any]:
        tool = TOOLS.get(name)
        if tool is None:
            raise ToolError(f"Unknown tool: {name}.")
        missing, extra = set(tool.parameters) - set(arguments), set(arguments) - set(tool.parameters)
        if missing or extra:
            raise ToolError(f"Wrong arguments for {name}. Missing: {sorted(missing)}. Unknown: {sorted(extra)}.")
        for key, rule in tool.parameters.items():
            value = arguments[key]
            is_number = isinstance(value, int | float) and not isinstance(value, bool)
            if not (is_number if rule["type"] == "number" else isinstance(value, str)):
                raise ToolError(f"Argument {key} must be a {rule['type']}.")
            if "enum" in rule and value not in rule["enum"]:
                raise ToolError(f"Argument {key} must be one of {rule['enum']}.")
        return getattr(self.environment, name)


def normalize_address(address: str) -> str:
    return " ".join(address.lower().replace(",", " ").split())


def data_text(name: str) -> str:
    return resources.files("agent_eval").joinpath("data", name).read_text(encoding="utf-8")


def seed_text() -> str:
    return data_text("store.yaml")


@cache
def _seed() -> dict[str, Any]:
    """Parsed once. StoreEnvironment copies what it changes."""
    return yaml.safe_load(seed_text())
