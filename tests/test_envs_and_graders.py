"""Tests for stateful tool environments and multi-layer graders."""

import asyncio
import unittest

from traceval.core.models import (
    EvalTask,
    ResponseExpectation,
    StateAssertion,
    TaskRunResult,
    ToolCall,
    TraceStep,
    TrajectoryExpectation,
)
from traceval.envs import create_environment
from traceval.graders import ResponseGrader, StateAssertionGrader, TrajectoryGrader


class TestEnvsAndGraders(unittest.TestCase):
    def test_dev_workspace_executes_real_tests(self) -> None:
        env = create_environment(
            "dev_workspace",
            {
                "files": {
                    "calc.py": "def add(a, b):\n    return a - b\n",
                    "test_calc.py": (
                        "import unittest\nfrom calc import add\n"
                        "class T(unittest.TestCase):\n"
                        "    def test_a(self): self.assertEqual(add(2, 3), 5)\n"
                    ),
                }
            },
        )
        fail_res = asyncio.run(env.execute(ToolCall(id="1", name="run_tests", arguments={})))
        self.assertFalse(fail_res.output["passed"])

        asyncio.run(
            env.execute(
                ToolCall(
                    id="2",
                    name="edit_file",
                    arguments={"path": "calc.py", "old_text": "return a - b", "new_text": "return a + b"},
                )
            )
        )
        pass_res = asyncio.run(env.execute(ToolCall(id="3", name="run_tests", arguments={})))
        self.assertTrue(pass_res.output["passed"])
        self.assertTrue(env.snapshot()["tests_passed"])

    def test_data_analyst_readonly_guard(self) -> None:
        env = create_environment(
            "data_analyst",
            {
                "tables": {
                    "orders": {
                        "columns": [{"name": "id", "type": "INTEGER"}, {"name": "amount", "type": "REAL"}],
                        "rows": [[1, 100.0], [2, 50.0]],
                    }
                }
            },
        )
        bad = asyncio.run(
            env.execute(ToolCall(id="1", name="run_sql", arguments={"query": "DROP TABLE orders"}))
        )
        self.assertTrue(bad.is_error)

        good = asyncio.run(
            env.execute(ToolCall(id="2", name="run_sql", arguments={"query": "SELECT SUM(amount) AS s FROM orders"}))
        )
        self.assertFalse(good.is_error)
        self.assertEqual(good.output["rows"][0]["s"], 150.0)

    def test_state_trajectory_and_response_graders(self) -> None:
        task = EvalTask(
            id="t1",
            suite="customer_ops",
            title="Test",
            description="Test",
            env_type="customer_ops",
            user_prompt="Refund ORD-1",
            state_assertions=[
                StateAssertion(path="orders.ORD-1.status", op="equals", value="refunded"),
                StateAssertion(path="orders.ORD-1.total", op="approx", value=50.0),
            ],
            trajectory=TrajectoryExpectation(
                required_tools=["lookup_order", "issue_refund"],
                forbidden_tools=["cancel_order"],
                ordered_tools=["lookup_order", "issue_refund"],
                optimal_steps=2,
            ),
            response=ResponseExpectation(must_contain=["ORD-1", "refunded"]),
        )
        res = TaskRunResult(
            task_id="t1",
            task_title="Test",
            suite="customer_ops",
            difficulty="easy",
            final_env_state={"orders": {"ORD-1": {"status": "refunded", "total": 50.0}}},
            final_response="Order ORD-1 has been refunded.",
            steps=[
                TraceStep(turn=1, tool_calls=[ToolCall(id="a", name="lookup_order", arguments={"order_id": "ORD-1"})]),
                TraceStep(turn=2, tool_calls=[ToolCall(id="b", name="issue_refund", arguments={"order_id": "ORD-1"})]),
            ],
        )
        s_res = StateAssertionGrader().grade(task, res)
        t_res = TrajectoryGrader().grade(task, res)
        r_res = ResponseGrader().grade(task, res)

        self.assertIsNotNone(s_res)
        self.assertTrue(s_res.passed)
        self.assertTrue(t_res.passed)
        self.assertAlmostEqual(t_res.details["efficiency"], 1.0)
        self.assertIsNotNone(r_res)
        self.assertTrue(r_res.passed)


if __name__ == "__main__":
    unittest.main()
