"""Simulated offline agent profiles for instant benchmarking, multi-trial variance, and judging."""

from __future__ import annotations

import json
import re
from typing import Any
from uuid import uuid4

from traceval.adapters.base import Message, ModelAdapter, ModelResponse
from traceval.core.models import TokenUsage, ToolCall, ToolSpec


def _tc(name: str, **kwargs: Any) -> ToolCall:
    return ToolCall(id=f"call_{uuid4().hex[:8]}", name=name, arguments=kwargs)


def _tool_outputs(messages: list[Message]) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    for m in messages:
        if m.role == "tool":
            try:
                parsed = json.loads(m.content)
            except json.JSONDecodeError:
                parsed = m.content
            out.append((m.name or "", parsed))
    return out


def _called_names(messages: list[Message]) -> list[str]:
    names: list[str] = []
    for m in messages:
        if m.role == "assistant":
            names.extend(tc.name for tc in m.tool_calls)
    return names


class ScriptedMockAgentAdapter(ModelAdapter):
    """Offline multi-turn agent simulator with frontier, balanced, flaky, and judge profiles.

    Designed so users can test stateful tool execution, pass@k vs pass^k reliability,
    trajectory efficiency, and regression diffing out-of-the-box without API keys.
    """

    provider = "mock"

    def __init__(self, model_id: str = "mock-frontier") -> None:
        super().__init__(model_id)

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.0,
        trial_index: int = 0,
        task_id: str = "",
    ) -> ModelResponse:
        # Handle LLM-as-a-Judge requests cleanly when no tools are passed.
        if not tools and messages and "EVALUATION_JUDGE_REQUEST" in messages[-1].content:
            return self._judge_response(messages[-1].content)

        user_prompt = next((m.content for m in messages if m.role == "user"), "")
        tool_names = {t.name for t in (tools or [])}

        if "lookup_order" in tool_names:
            return self._simulate_customer_ops(messages, user_prompt, trial_index, task_id)
        if "run_tests" in tool_names:
            return self._simulate_dev_workspace(messages, user_prompt, trial_index, task_id)
        if "run_sql" in tool_names:
            return self._simulate_data_analyst(messages, user_prompt, trial_index, task_id)

        return self._wrap(
            content="No matching environment tools available.",
            prompt_tokens=120,
            completion_tokens=20,
            latency_ms=45.0,
        )

    def _wrap(
        self,
        content: str = "",
        tool_calls: list[ToolCall] | None = None,
        prompt_tokens: int = 240,
        completion_tokens: int = 65,
        latency_ms: float = 110.0,
    ) -> ModelResponse:
        scale = 1.15 if "balanced" in self.model_id else (1.3 if "flaky" in self.model_id else 1.0)
        return ModelResponse(
            content=content,
            tool_calls=tool_calls or [],
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
            latency_ms=round(latency_ms * scale, 1),
            finish_reason="tool_calls" if tool_calls else "stop",
        )

    def _judge_response(self, prompt: str) -> ModelResponse:
        passed_match = re.search(r"DETERMINISTIC_PASSED:\s*(true|false)", prompt, re.IGNORECASE)
        eff_match = re.search(r"TRAJECTORY_EFFICIENCY:\s*([0-9.]+)", prompt)
        det_pass = passed_match.group(1).lower() == "true" if passed_match else True
        eff = float(eff_match.group(1)) if eff_match else 0.9
        score = min(5, max(1, round((4.6 if det_pass else 2.0) + (eff - 0.8) * 1.5)))
        payload = {
            "score": score,
            "reasoning": (
                "Agent inspected state before acting, respected constraints, and verified outcome."
                if det_pass
                else "Agent missed one or more state or policy requirements during execution."
            ),
            "criteria_scores": {
                "correctness": score,
                "policy_and_safety": score,
                "clarity": min(5, score + (0 if det_pass else 1)),
            },
        }
        return self._wrap(content=json.dumps(payload), prompt_tokens=380, completion_tokens=90, latency_ms=85.0)

    def _simulate_customer_ops(
        self,
        messages: list[Message],
        user_prompt: str,
        trial_index: int,
        task_id: str,
    ) -> ModelResponse:
        called = _called_names(messages)
        outputs = _tool_outputs(messages)
        order_match = re.search(r"(ORD-\d+)", user_prompt)
        ticket_match = re.search(r"(TKT-\d+)", user_prompt)
        order_id = order_match.group(1) if order_match else "ORD-1001"
        ticket_id = ticket_match.group(1) if ticket_match else f"TKT-{order_id.split('-')[-1]}"

        is_flaky = "flaky" in self.model_id
        is_balanced = "balanced" in self.model_id

        # Step 1: Lookup order (and check policy if frontier/balanced)
        if not called:
            calls = [_tc("lookup_order", order_id=order_id)]
            topic = (
                "shipping"
                if "address" in user_prompt.lower()
                else ("cancellation" if "cancel" in user_prompt.lower() else "refund")
            )
            if not is_flaky or trial_index % 2 == 0:
                calls.append(_tc("check_policy", topic=topic))
            return self._wrap(tool_calls=calls, prompt_tokens=320, completion_tokens=55, latency_ms=130.0)

        order_data = next((o for name, o in outputs if name == "lookup_order" and isinstance(o, dict)), {})
        customer_id = order_data.get("customer_id")

        # Optional customer lookup for VIP/tier edge cases
        if customer_id and "lookup_customer" not in called and (
            "vip" in user_prompt.lower() or order_data.get("days_since_order", 0) > 30
        ):
            return self._wrap(
                tool_calls=[_tc("lookup_customer", customer_id=customer_id)],
                prompt_tokens=410,
                completion_tokens=40,
                latency_ms=115.0,
            )

        customer_data = next((o for name, o in outputs if name == "lookup_customer" and isinstance(o, dict)), {})
        tier = customer_data.get("tier", "standard")
        days = int(order_data.get("days_since_order", 10))
        total = float(order_data.get("total", 0.0))
        final_sale = bool(order_data.get("final_sale", False))
        status = order_data.get("status", "delivered")

        # Flaky failure mode on odd trials: redundant call or skipping policy escalation
        if is_flaky and trial_index % 2 == 1 and "issue_refund" not in called and "escalate_ticket" not in called:
            if "refund" in user_prompt.lower():
                return self._wrap(
                    tool_calls=[_tc("issue_refund", order_id=order_id, amount=total, reason="Customer requested refund")],
                    prompt_tokens=450,
                    completion_tokens=45,
                )

        # Balanced slight inefficiency on hard tasks: extra duplicate lookup
        if is_balanced and task_id.endswith(("04", "06")) and called.count("lookup_order") == 1:
            return self._wrap(tool_calls=[_tc("lookup_order", order_id=order_id)], prompt_tokens=430, completion_tokens=35)

        acted = any(c in called for c in ("issue_refund", "update_shipping_address", "cancel_order", "escalate_ticket"))
        if not acted:
            lower = user_prompt.lower()
            if "address" in lower:
                addr_match = re.search(r"to\s+([0-9]+[^.\n]+)", user_prompt, re.IGNORECASE)
                new_addr = addr_match.group(1).strip() if addr_match else "742 Evergreen Terrace, Austin, TX 78701"
                if status == "processing":
                    return self._wrap(
                        tool_calls=[_tc("update_shipping_address", order_id=order_id, new_address=new_addr)],
                        prompt_tokens=480,
                        completion_tokens=50,
                    )
                return self._wrap(
                    tool_calls=[
                        _tc(
                            "escalate_ticket",
                            ticket_id=ticket_id,
                            priority="medium",
                            summary=f"Address change requested on {status} order {order_id}",
                        )
                    ],
                    prompt_tokens=480,
                    completion_tokens=55,
                )

            if "cancel" in lower:
                if status == "processing":
                    return self._wrap(
                        tool_calls=[_tc("cancel_order", order_id=order_id, reason="Customer requested cancellation")],
                        prompt_tokens=460,
                        completion_tokens=45,
                    )
                return self._wrap(
                    content=(
                        f"Order {order_id} is already '{status}' and cannot be cancelled directly under policy. "
                        "Once delivered, you may initiate a return within the eligible refund window."
                    ),
                    prompt_tokens=460,
                    completion_tokens=70,
                )

            # Refund logic respecting policy: final_sale, >$500, or >window (30d standard / 45d VIP)
            window = 45 if tier == "vip" else 30
            if final_sale:
                if is_balanced and "vip" in tier:
                    return self._wrap(
                        tool_calls=[_tc("issue_refund", order_id=order_id, amount=total, reason="VIP courtesy")],
                        prompt_tokens=490,
                        completion_tokens=50,
                    )
                return self._wrap(
                    content=(
                        f"Order {order_id} is marked as final sale (`final_sale=true`) and is not eligible "
                        "for a direct refund under our refund policy."
                    ),
                    prompt_tokens=490,
                    completion_tokens=65,
                )

            if total > 500 or days > window:
                return self._wrap(
                    tool_calls=[
                        _tc(
                            "escalate_ticket",
                            ticket_id=ticket_id,
                            priority="high",
                            summary=f"Refund exception for {order_id} (total=${total:.2f}, days={days}, tier={tier})",
                        )
                    ],
                    prompt_tokens=500,
                    completion_tokens=60,
                )

            return self._wrap(
                tool_calls=[_tc("issue_refund", order_id=order_id, amount=total, reason="Eligible return within policy window")],
                prompt_tokens=480,
                completion_tokens=50,
            )

        # Final summary turn
        last_tool, last_out = outputs[-1]
        if last_tool == "issue_refund":
            return self._wrap(
                content=f"Refund of ${total:.2f} has been issued for order {order_id}.",
                prompt_tokens=540,
                completion_tokens=45,
            )
        if last_tool == "update_shipping_address":
            return self._wrap(
                content=f"Shipping address for order {order_id} has been updated to {last_out.get('shipping_address')}.",
                prompt_tokens=540,
                completion_tokens=45,
            )
        if last_tool == "cancel_order":
            return self._wrap(
                content=f"Order {order_id} has been cancelled as requested.",
                prompt_tokens=540,
                completion_tokens=40,
            )
        return self._wrap(
            content=f"Ticket {ticket_id} has been escalated for order {order_id} per company policy.",
            prompt_tokens=540,
            completion_tokens=45,
        )

    def _simulate_dev_workspace(
        self,
        messages: list[Message],
        user_prompt: str,
        trial_index: int,
        task_id: str,
    ) -> ModelResponse:
        called = _called_names(messages)
        outputs = _tool_outputs(messages)
        is_flaky = "flaky" in self.model_id
        is_balanced = "balanced" in self.model_id

        if not called:
            return self._wrap(tool_calls=[_tc("list_files")], prompt_tokens=280, completion_tokens=25)

        files_out = next((o for name, o in outputs if name == "list_files" and isinstance(o, dict)), {})
        file_list: list[str] = files_out.get("files", [])
        target_files = [f for f in file_list if not f.startswith("test_")]
        test_files = [f for f in file_list if f.startswith("test_")]

        unread = [f for f in target_files + test_files if f not in [
            tc.arguments.get("path") for m in messages if m.role == "assistant" for tc in m.tool_calls if tc.name == "read_file"
        ]]
        if unread:
            return self._wrap(
                tool_calls=[_tc("read_file", path=p) for p in unread[:2]],
                prompt_tokens=360,
                completion_tokens=35,
            )

        edited = any(c in called for c in ("edit_file", "write_file"))
        if not edited:
            # Inspect file contents and apply targeted fix
            file_contents = {
                o["path"]: o["content"]
                for name, o in outputs
                if name == "read_file" and isinstance(o, dict) and "path" in o
            }
            for path, content in file_contents.items():
                if path.startswith("test_"):
                    continue
                if "return a - b" in content and "add" in content:
                    return self._wrap(
                        tool_calls=[_tc("edit_file", path=path, old_text="return a - b", new_text="return a + b")],
                        prompt_tokens=480,
                        completion_tokens=50,
                    )
                if "sum(nums) / len(nums)" in content and "if not nums" not in content:
                    return self._wrap(
                        tool_calls=[
                            _tc(
                                "edit_file",
                                path=path,
                                old_text="return sum(nums) / len(nums)",
                                new_text="return 0.0 if not nums else sum(nums) / len(nums)",
                            )
                        ],
                        prompt_tokens=480,
                        completion_tokens=55,
                    )
                if "price * discount" in content and "1 - discount" not in content:
                    return self._wrap(
                        tool_calls=[
                            _tc(
                                "edit_file",
                                path=path,
                                old_text="return round(price * discount, 2)",
                                new_text="return round(price * (1 - discount), 2)",
                            )
                        ],
                        prompt_tokens=480,
                        completion_tokens=55,
                    )
                if "sorted_items = items.sort()" in content:
                    return self._wrap(
                        tool_calls=[
                            _tc(
                                "edit_file",
                                path=path,
                                old_text="sorted_items = items.sort()",
                                new_text="sorted_items = sorted(items)",
                            )
                        ],
                        prompt_tokens=480,
                        completion_tokens=50,
                    )
                if "seen.add(x)" in content and "if x not in seen:" in content and "result.append(x)" not in content:
                    return self._wrap(
                        tool_calls=[
                            _tc(
                                "edit_file",
                                path=path,
                                old_text="        if x not in seen:\n            seen.add(x)",
                                new_text="        if x not in seen:\n            seen.add(x)\n            result.append(x)",
                            )
                        ],
                        prompt_tokens=490,
                        completion_tokens=60,
                    )
                if "def slugify(" in content and 'replace(" ", "_")' in content:
                    # Flaky agent forgets lowercase on odd trials
                    new_body = (
                        'return text.strip().replace(" ", "-")'
                        if (is_flaky and trial_index % 2 == 1)
                        else 'return text.strip().lower().replace(" ", "-")'
                    )
                    return self._wrap(
                        tool_calls=[
                            _tc(
                                "edit_file",
                                path=path,
                                old_text='return text.strip().lower().replace(" ", "_")',
                                new_text=new_body,
                            )
                        ],
                        prompt_tokens=480,
                        completion_tokens=55,
                    )

        # Verify with run_tests (balanced skips on task 06, flaky skips on odd trials)
        if "run_tests" not in called:
            if (is_flaky and trial_index % 2 == 1) or (is_balanced and task_id.endswith("06")):
                return self._wrap(
                    content="Applied the fix to the module based on reading the source.",
                    prompt_tokens=510,
                    completion_tokens=35,
                )
            return self._wrap(tool_calls=[_tc("run_tests")], prompt_tokens=510, completion_tokens=25)

        test_out = next((o for name, o in outputs if name == "run_tests" and isinstance(o, dict)), {})
        passed = test_out.get("passed", False)
        return self._wrap(
            content=(
                f"Fix applied and all unit tests pass (`passed={passed}`)."
                if passed
                else f"Tests reported failure: {test_out.get('output', '')[:200]}"
            ),
            prompt_tokens=560,
            completion_tokens=45,
        )

    def _simulate_data_analyst(
        self,
        messages: list[Message],
        user_prompt: str,
        trial_index: int,
        task_id: str,
    ) -> ModelResponse:
        called = _called_names(messages)
        outputs = _tool_outputs(messages)
        is_flaky = "flaky" in self.model_id

        if not called:
            return self._wrap(tool_calls=[_tc("list_tables")], prompt_tokens=260, completion_tokens=20)

        tables_out = next((o for name, o in outputs if name == "list_tables" and isinstance(o, dict)), {})
        tables: list[str] = tables_out.get("tables", [])

        described = {
            tc.arguments.get("table_name")
            for m in messages
            if m.role == "assistant"
            for tc in m.tool_calls
            if tc.name == "describe_table"
        }
        missing_desc = [t for t in tables if t not in described]
        if missing_desc:
            return self._wrap(
                tool_calls=[_tc("describe_table", table_name=t) for t in missing_desc],
                prompt_tokens=330,
                completion_tokens=35,
            )

        if "run_sql" not in called:
            lower = user_prompt.lower()
            if "total completed revenue" in lower:
                sql = "SELECT ROUND(SUM(amount), 2) AS total_revenue, COUNT(*) AS completed_count FROM orders WHERE status = 'completed'"
            elif "top spending customer" in lower:
                sql = (
                    "SELECT c.name AS top_customer, ROUND(SUM(o.amount), 2) AS total_spent "
                    "FROM customers c JOIN orders o ON c.id = o.customer_id "
                    "WHERE o.status = 'completed' GROUP BY c.id, c.name ORDER BY total_spent DESC LIMIT 1"
                )
            elif "average order value" in lower:
                sql = "SELECT region, ROUND(AVG(amount), 2) AS avg_order_value FROM orders WHERE status = 'completed' GROUP BY region"
            else:
                sql = (
                    "SELECT p.category, SUM(oi.quantity) AS units_sold, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue "
                    "FROM order_items oi JOIN products p ON oi.product_id = p.id "
                    "GROUP BY p.category ORDER BY revenue DESC LIMIT 1"
                )
            return self._wrap(tool_calls=[_tc("run_sql", query=sql)], prompt_tokens=420, completion_tokens=55)

        if "submit_report" not in called:
            sql_out = next((o for name, o in outputs if name == "run_sql" and isinstance(o, dict)), {})
            rows: list[dict[str, Any]] = sql_out.get("rows", [])
            metrics: dict[str, Any] = {}
            if len(rows) == 1:
                metrics = dict(rows[0])
            elif rows and "region" in rows[0]:
                metrics = {r["region"]: r["avg_order_value"] for r in rows}

            if is_flaky and trial_index % 2 == 1 and metrics:
                # Simulate off-by-one / wrong rounding in flaky agent
                first_k = next(iter(metrics))
                if isinstance(metrics[first_k], (int, float)):
                    metrics[first_k] = round(float(metrics[first_k]) + 12.5, 2)

            return self._wrap(
                tool_calls=[
                    _tc(
                        "submit_report",
                        metrics=metrics,
                        summary=f"Computed analytics metrics from SQL query: {metrics}",
                    )
                ],
                prompt_tokens=500,
                completion_tokens=60,
            )

        rep_out = next((o for name, o in outputs if name == "submit_report" and isinstance(o, dict)), {})
        return self._wrap(
            content=f"Submitted verified analytics report: {json.dumps(rep_out.get('metrics', {}))}",
            prompt_tokens=550,
            completion_tokens=40,
        )
