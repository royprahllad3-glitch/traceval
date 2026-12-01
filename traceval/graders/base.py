"""Composite grader orchestrating state, trajectory, response, and LLM-judge checks."""

from __future__ import annotations

from traceval.adapters.base import ModelAdapter
from traceval.core.models import EvalTask, GraderResult, TaskRunResult
from traceval.graders.llm_judge import LLMJudgeGrader
from traceval.graders.response import ResponseGrader
from traceval.graders.state import StateAssertionGrader
from traceval.graders.trajectory import TrajectoryGrader

_STATE_GRADER = StateAssertionGrader()
_TRAJ_GRADER = TrajectoryGrader()
_RESP_GRADER = ResponseGrader()
_JUDGE_GRADER = LLMJudgeGrader()


async def grade_task_result(
    task: EvalTask,
    result: TaskRunResult,
    judge_adapter: ModelAdapter | None = None,
) -> tuple[list[GraderResult], float, bool, float]:
    """Run all applicable graders and return (results, composite_score, passed, efficiency)."""
    graders: list[GraderResult] = []

    state_res = _STATE_GRADER.grade(task, result)
    if state_res is not None:
        graders.append(state_res)

    traj_res = _TRAJ_GRADER.grade(task, result)
    graders.append(traj_res)
    efficiency = float(traj_res.details.get("efficiency", 1.0))

    resp_res = _RESP_GRADER.grade(task, result)
    if resp_res is not None:
        graders.append(resp_res)

    deterministic_passed = all(g.passed for g in graders)

    judge_res = await _JUDGE_GRADER.grade(
        task=task,
        result=result,
        judge_adapter=judge_adapter,
        deterministic_passed=deterministic_passed,
        trajectory_efficiency=efficiency,
    )
    if judge_res is not None:
        graders.append(judge_res)

    total_weight = sum(g.weight for g in graders)
    composite_score = (
        round(sum(g.score * g.weight for g in graders) / total_weight, 4)
        if total_weight > 0
        else 0.0
    )
    overall_passed = (
        result.status == "completed"
        and deterministic_passed
        and (judge_res.passed if judge_res is not None else True)
    )
    return graders, composite_score, overall_passed, efficiency


__all__ = [
    "LLMJudgeGrader",
    "ResponseGrader",
    "StateAssertionGrader",
    "TrajectoryGrader",
    "grade_task_result",
]
