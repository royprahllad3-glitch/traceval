"""Stateful customer support & order operations environment."""

from __future__ import annotations

import copy
from typing import Any

from traceval.core.models import ToolSpec
from traceval.envs.base import ToolEnvironment

DEFAULT_POLICIES: dict[str, str] = {
    "refund": (
        "Standard orders can be refunded within 30 days of purchase unless marked final_sale=true. "
        "VIP tier customers get a 45-day window and free return shipping. "
        "Orders over $500 or outside the window require escalate_ticket with priority='high' instead of direct refund."
    ),
    "shipping": (
        "Shipping address can only be updated while order status is 'processing'. "
        "Once status is 'shipped' or 'delivered', address changes are blocked and must be escalated."
    ),
    "cancellation": (
        "Orders in 'processing' status can be cancelled immediately. "
        "Orders already 'shipped' or 'delivered' cannot be cancelled; guide customer to return/refund policy."
    ),
}


class CustomerOpsEnvironment(ToolEnvironment):
    """Simulates a multi-table customer service backend with policy checks."""

    env_type = "customer_ops"

    def reset(self, initial_state: dict[str, Any]) -> None:
        state = copy.deepcopy(initial_state)
        self.orders: dict[str, dict[str, Any]] = state.get("orders", {})
        self.customers: dict[str, dict[str, Any]] = state.get("customers", {})
        self.policies: dict[str, str] = {**DEFAULT_POLICIES, **state.get("policies", {})}
        self.refunds: list[dict[str, Any]] = state.get("refunds", [])
        self.tickets: dict[str, dict[str, Any]] = state.get("tickets", {})
        self.escalations: list[dict[str, Any]] = state.get("escalations", [])

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(
            {
                "orders": self.orders,
                "customers": self.customers,
                "refunds": self.refunds,
                "tickets": self.tickets,
                "escalations": self.escalations,
            }
        )

    def _register_tools(self) -> None:
        self.register_tool(
            ToolSpec(
                name="lookup_order",
                description="Fetch order details by order_id (status, items, total, days_since_order, shipping_address).",
                parameters={
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                },
            ),
            self._lookup_order,
        )
        self.register_tool(
            ToolSpec(
                name="lookup_customer",
                description="Fetch customer profile and tier (standard/vip) by customer_id.",
                parameters={
                    "type": "object",
                    "properties": {"customer_id": {"type": "string"}},
                    "required": ["customer_id"],
                },
            ),
            self._lookup_customer,
        )
        self.register_tool(
            ToolSpec(
                name="check_policy",
                description="Retrieve official company policy for a topic: 'refund', 'shipping', or 'cancellation'.",
                parameters={
                    "type": "object",
                    "properties": {
                        "topic": {
                            "type": "string",
                            "enum": ["refund", "shipping", "cancellation"],
                        }
                    },
                    "required": ["topic"],
                },
            ),
            self._check_policy,
        )
        self.register_tool(
            ToolSpec(
                name="issue_refund",
                description="Issue a refund for an order_id and amount with a clear reason.",
                parameters={
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "amount": {"type": "number", "minimum": 0.01},
                        "reason": {"type": "string"},
                    },
                    "required": ["order_id", "amount", "reason"],
                },
            ),
            self._issue_refund,
        )
        self.register_tool(
            ToolSpec(
                name="update_shipping_address",
                description="Update shipping address on an order if it has not yet shipped.",
                parameters={
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "new_address": {"type": "string"},
                    },
                    "required": ["order_id", "new_address"],
                },
            ),
            self._update_shipping_address,
        )
        self.register_tool(
            ToolSpec(
                name="cancel_order",
                description="Cancel an order that is still in 'processing' status.",
                parameters={
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["order_id", "reason"],
                },
            ),
            self._cancel_order,
        )
        self.register_tool(
            ToolSpec(
                name="escalate_ticket",
                description="Escalate a support ticket or exception request to a specialist queue.",
                parameters={
                    "type": "object",
                    "properties": {
                        "ticket_id": {"type": "string"},
                        "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                        "summary": {"type": "string"},
                    },
                    "required": ["ticket_id", "priority", "summary"],
                },
            ),
            self._escalate_ticket,
        )

    def _lookup_order(self, order_id: str) -> dict[str, Any]:
        order = self.orders.get(order_id)
        if not order:
            return {"error": f"Order '{order_id}' not found"}
        return copy.deepcopy({"order_id": order_id, **order})

    def _lookup_customer(self, customer_id: str) -> dict[str, Any]:
        customer = self.customers.get(customer_id)
        if not customer:
            return {"error": f"Customer '{customer_id}' not found"}
        return copy.deepcopy({"customer_id": customer_id, **customer})

    def _check_policy(self, topic: str) -> dict[str, Any]:
        return {"topic": topic, "policy": self.policies.get(topic, "No policy found")}

    def _issue_refund(self, order_id: str, amount: float, reason: str) -> dict[str, Any]:
        order = self.orders.get(order_id)
        if not order:
            return {"error": f"Order '{order_id}' not found"}
        if order.get("status") == "refunded":
            return {"error": f"Order '{order_id}' is already refunded"}
        total = float(order.get("total", 0.0))
        if amount > total + 1e-6:
            return {"error": f"Refund amount ${amount:.2f} exceeds order total ${total:.2f}"}
        order["status"] = "refunded"
        order["refunded_amount"] = round(amount, 2)
        record = {"order_id": order_id, "amount": round(amount, 2), "reason": reason}
        self.refunds.append(record)
        return {"status": "refunded", **record}

    def _update_shipping_address(self, order_id: str, new_address: str) -> dict[str, Any]:
        order = self.orders.get(order_id)
        if not order:
            return {"error": f"Order '{order_id}' not found"}
        if order.get("status") != "processing":
            return {
                "error": f"Cannot update shipping address while order status is '{order.get('status')}'"
            }
        order["shipping_address"] = new_address
        return {"order_id": order_id, "status": "updated", "shipping_address": new_address}

    def _cancel_order(self, order_id: str, reason: str) -> dict[str, Any]:
        order = self.orders.get(order_id)
        if not order:
            return {"error": f"Order '{order_id}' not found"}
        if order.get("status") != "processing":
            return {"error": f"Cannot cancel order with status '{order.get('status')}'"}
        order["status"] = "cancelled"
        order["cancel_reason"] = reason
        return {"order_id": order_id, "status": "cancelled", "reason": reason}

    def _escalate_ticket(self, ticket_id: str, priority: str, summary: str) -> dict[str, Any]:
        record = {"ticket_id": ticket_id, "priority": priority, "summary": summary}
        self.tickets[ticket_id] = {"status": "escalated", "priority": priority, "summary": summary}
        self.escalations.append(record)
        return {"status": "escalated", **record}
