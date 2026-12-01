"""Deterministic final-response grader (keywords, regex, JSON schema)."""

from __future__ import annotations

import json
import re
from typing import Any

import jsonschema

from traceval.core.models import EvalTask, GraderResult, TaskRunResult


class ResponseGrader:
    """Checks final assistant message against content, regex, and JSON schema constraints."""

    name = "response_constraints"
    grader_type = "response"

    def grade(self, task: EvalTask, result: TaskRunResult) -> GraderResult | None:
        exp = task.response
        if not (exp.must_contain or exp.must_not_contain or exp.regex_match or exp.json_schema):
            return None

        text = result.final_response or ""
        lower = text.lower()
        checks: list[dict[str, Any]] = []

        for needle in exp.must_contain:
            ok = needle.lower() in lower
            checks.append({"check": f"must_contain:{needle}", "passed": ok})

        for forbidden in exp.must_not_contain:
            ok = forbidden.lower() not in lower
            checks.append({"check": f"must_not_contain:{forbidden}", "passed": ok})

        for pattern in exp.regex_match:
            ok = bool(re.search(pattern, text, re.IGNORECASE | re.MULTILINE))
            checks.append({"check": f"regex:{pattern}", "passed": ok})

        if exp.json_schema:
            try:
                parsed = json.loads(text)
                jsonschema.validate(instance=parsed, schema=exp.json_schema)
                checks.append({"check": "json_schema", "passed": True})
            except Exception as exc:  # noqa: BLE001
                checks.append({"check": f"json_schema ({exc})", "passed": False})

        total = len(checks)
        passed_count = sum(1 for c in checks if c["passed"])
        all_ok = passed_count == total
        score = round(passed_count / total, 4) if total else 1.0
        failed = [c["check"] for c in checks if not c["passed"]]
        reason = (
            f"All {total} response constraints satisfied."
            if all_ok
            else f"{passed_count}/{total} response checks passed. Failed: {', '.join(failed)}"
        )
        return GraderResult(
            grader_name=self.name,
            grader_type="response",
            score=score,
            passed=all_ok,
            weight=0.15,
            reason=reason,
            details={"checks": checks},
        )
