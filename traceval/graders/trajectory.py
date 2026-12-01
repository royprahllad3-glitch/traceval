"""Trajectory & efficiency grader inspecting tool call ordering, errors, and redundancy."""

from __future__ import annotations

import json
from collections import Counter

from traceval.core.models import EvalTask, GraderResult, TaskRunResult


class TrajectoryGrader:
    """Evaluates tool selection, ordering constraints, error rate, and step efficiency."""

    name = "trajectory_efficiency"
    grader_type = "trajectory"

    def grade(self, task: EvalTask, result: TaskRunResult) -> GraderResult:
        exp = task.trajectory
        called_sequence = [tc.name for step in result.steps for tc in step.tool_calls]
        called_set = set(called_sequence)
        total_calls = len(called_sequence)

        missing_required = [t for t in exp.required_tools if t not in called_set]
        hit_forbidden = [t for t in exp.forbidden_tools if t in called_set]

        # Check ordered_tools subsequence match
        order_ok = True
        if exp.ordered_tools:
            it = iter(called_sequence)
            order_ok = all(req in it for req in exp.ordered_tools)

        # Duplicate identical calls check
        signatures = [
            f"{tc.name}:{json.dumps(tc.arguments, sort_keys=True)}"
            for step in result.steps
            for tc in step.tool_calls
        ]
        dup_excess = sum(max(0, count - exp.max_duplicate_calls) for count in Counter(signatures).values())

        # Tool execution errors
        tool_errors = sum(1 for step in result.steps for tr in step.tool_results if tr.is_error)

        # Trajectory efficiency
        if exp.optimal_steps and total_calls > 0:
            efficiency = round(min(1.0, exp.optimal_steps / total_calls), 4)
        elif total_calls == 0 and exp.required_tools:
            efficiency = 0.0
        else:
            efficiency = 1.0 if tool_errors == 0 else max(0.2, 1.0 - 0.15 * tool_errors)

        hard_ok = (not missing_required) and (not hit_forbidden) and order_ok
        penalty = min(0.4, 0.1 * dup_excess + 0.1 * tool_errors)
        compliance_score = 1.0
        if missing_required:
            compliance_score -= 0.45 * (len(missing_required) / max(1, len(exp.required_tools)))
        if hit_forbidden:
            compliance_score -= 0.5
        if not order_ok:
            compliance_score -= 0.25
        compliance_score = max(0.0, compliance_score)

        final_score = round(max(0.0, 0.75 * compliance_score + 0.25 * efficiency - penalty), 4)

        issues: list[str] = []
        if missing_required:
            issues.append(f"missing required tools: {missing_required}")
        if hit_forbidden:
            issues.append(f"called forbidden tools: {hit_forbidden}")
        if not order_ok:
            issues.append(f"expected tool order {exp.ordered_tools}, got {called_sequence}")
        if dup_excess:
            issues.append(f"{dup_excess} duplicate tool calls")
        if tool_errors:
            issues.append(f"{tool_errors} tool errors")

        reason = (
            f"Trajectory valid ({total_calls} calls, efficiency={efficiency:.2f})."
            if not issues
            else f"Trajectory issues: {'; '.join(issues)}."
        )
        return GraderResult(
            grader_name=self.name,
            grader_type="trajectory",
            score=final_score,
            passed=hard_ok,
            weight=0.25,
            reason=reason,
            details={
                "called_sequence": called_sequence,
                "total_calls": total_calls,
                "optimal_steps": exp.optimal_steps,
                "efficiency": efficiency,
                "missing_required": missing_required,
                "hit_forbidden": hit_forbidden,
                "order_ok": order_ok,
                "duplicate_excess": dup_excess,
                "tool_errors": tool_errors,
            },
        )
