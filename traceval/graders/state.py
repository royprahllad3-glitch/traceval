"""State assertion grader verifying post-execution environment snapshots."""

from __future__ import annotations

from typing import Any

from traceval.core.models import EvalTask, GraderResult, StateAssertion, TaskRunResult

_MISSING = object()


def resolve_path(data: Any, path: str) -> Any:
    """Resolve dot-separated path across dicts and integer-indexed lists."""
    cur = data
    for part in path.split("."):
        if isinstance(cur, dict):
            if part in cur:
                cur = cur[part]
            else:
                return _MISSING
        elif isinstance(cur, list):
            try:
                idx = int(part)
                cur = cur[idx]
            except (ValueError, IndexError):
                return _MISSING
        else:
            return _MISSING
    return cur


def _eval_assertion(state: dict[str, Any], assertion: StateAssertion) -> tuple[bool, str]:
    actual = resolve_path(state, assertion.path)
    op = assertion.op
    expected = assertion.value

    if op == "exists":
        ok = actual is not _MISSING and actual is not None
        return ok, f"{assertion.path} exists={ok}"
    if op == "not_exists":
        ok = actual is _MISSING or actual is None
        return ok, f"{assertion.path} not_exists={ok}"
    if actual is _MISSING:
        return False, f"{assertion.path} missing in final state"

    if op == "equals":
        ok = actual == expected
        return ok, f"{assertion.path}: expected {expected!r}, got {actual!r}"
    if op == "not_equals":
        ok = actual != expected
        return ok, f"{assertion.path}: expected != {expected!r}, got {actual!r}"
    if op == "contains":
        ok = expected in actual if isinstance(actual, (str, list, dict)) else False
        return ok, f"{assertion.path}: contains {expected!r} -> {ok}"
    if op == "not_contains":
        ok = expected not in actual if isinstance(actual, (str, list, dict)) else True
        return ok, f"{assertion.path}: not_contains {expected!r} -> {ok}"
    if op == "subset":
        ok = isinstance(actual, dict) and isinstance(expected, dict) and all(
            actual.get(k) == v for k, v in expected.items()
        )
        return ok, f"{assertion.path}: subset {expected!r} -> {ok}"
    if op == "approx":
        try:
            ok = abs(float(actual) - float(expected)) <= assertion.tolerance
            return ok, f"{assertion.path}: expected ~{expected}, got {actual}"
        except (TypeError, ValueError):
            return False, f"{assertion.path}: non-numeric value {actual!r}"
    if op == "gt":
        try:
            ok = float(actual) > float(expected)
            return ok, f"{assertion.path}: {actual} > {expected} -> {ok}"
        except (TypeError, ValueError):
            return False, f"{assertion.path}: non-numeric value {actual!r}"
    if op == "lt":
        try:
            ok = float(actual) < float(expected)
            return ok, f"{assertion.path}: {actual} < {expected} -> {ok}"
        except (TypeError, ValueError):
            return False, f"{assertion.path}: non-numeric value {actual!r}"
    if op == "len_equals":
        try:
            ok = len(actual) == int(expected)
            return ok, f"{assertion.path}: len={len(actual)}, expected {expected}"
        except TypeError:
            return False, f"{assertion.path}: object has no length"

    return False, f"Unsupported assertion op '{op}'"


class StateAssertionGrader:
    """Grades final environment state against declarative StateAssertions."""

    name = "state_assertions"
    grader_type = "state"

    def grade(self, task: EvalTask, result: TaskRunResult) -> GraderResult | None:
        if not task.state_assertions:
            return None

        checks: list[dict[str, Any]] = []
        passed_count = 0
        for assertion in task.state_assertions:
            ok, msg = _eval_assertion(result.final_env_state, assertion)
            if ok:
                passed_count += 1
            checks.append(
                {
                    "path": assertion.path,
                    "op": assertion.op,
                    "passed": ok,
                    "message": msg,
                    "description": assertion.description,
                }
            )

        total = len(task.state_assertions)
        score = round(passed_count / total, 4)
        all_ok = passed_count == total
        failed_msgs = [c["message"] for c in checks if not c["passed"]]
        reason = (
            f"All {total} state assertions passed."
            if all_ok
            else f"{passed_count}/{total} passed. Failures: {'; '.join(failed_msgs)}"
        )
        return GraderResult(
            grader_name=self.name,
            grader_type="state",
            score=score,
            passed=all_ok,
            weight=0.50,
            reason=reason,
            details={"checks": checks},
        )
