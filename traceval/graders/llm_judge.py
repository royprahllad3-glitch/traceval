"""Rubric-driven LLM-as-a-Judge grader with structured JSON scoring."""

from __future__ import annotations

import json
import re
from typing import Any

from traceval.adapters.base import Message, ModelAdapter
from traceval.core.models import EvalTask, GraderResult, TaskRunResult


def _extract_json_block(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    return {}


class LLMJudgeGrader:
    """Evaluates trajectory & response quality against task rubric using a judge adapter."""

    name = "llm_judge"
    grader_type = "llm_judge"

    async def grade(
        self,
        task: EvalTask,
        result: TaskRunResult,
        judge_adapter: ModelAdapter | None,
        deterministic_passed: bool,
        trajectory_efficiency: float,
    ) -> GraderResult | None:
        if not task.judge_rubric or not task.judge_rubric.criteria or judge_adapter is None:
            return None

        criteria_lines = "\n".join(f"- {c}" for c in task.judge_rubric.criteria)
        trace_summary = [
            {
                "turn": s.turn,
                "tool_calls": [{"name": tc.name, "args": tc.arguments} for tc in s.tool_calls],
                "tool_errors": [tr.output for tr in s.tool_results if tr.is_error],
                "assistant_text": s.assistant_content[:300],
            }
            for s in result.steps
        ]
        prompt = (
            "EVALUATION_JUDGE_REQUEST\n"
            "Score the agent run from 1 (complete failure) to 5 (exemplary) strictly based on the rubric.\n"
            "Return ONLY valid JSON: {\"score\": <1-5>, \"reasoning\": \"...\", \"criteria_scores\": {...}}\n\n"
            f"TASK TITLE: {task.title}\n"
            f"USER PROMPT: {task.user_prompt}\n"
            f"DETERMINISTIC_PASSED: {str(deterministic_passed).lower()}\n"
            f"TRAJECTORY_EFFICIENCY: {trajectory_efficiency}\n"
            f"RUBRIC CRITERIA:\n{criteria_lines}\n\n"
            f"TRACE SUMMARY:\n{json.dumps(trace_summary, indent=2)}\n\n"
            f"FINAL RESPONSE:\n{result.final_response}"
        )
        resp = await judge_adapter.generate(
            messages=[
                Message(
                    role="system",
                    content="You are an impartial, strict AI evaluation judge. Respond only with JSON.",
                ),
                Message(role="user", content=prompt),
            ],
            tools=None,
            temperature=0.0,
        )
        parsed = _extract_json_block(resp.content)
        raw_score = float(parsed.get("score", 3.0))
        clamped = max(1.0, min(5.0, raw_score))
        normalized = round((clamped - 1.0) / 4.0, 4)
        passed = normalized >= task.judge_rubric.threshold
        reasoning = str(parsed.get("reasoning") or resp.content[:240] or "Judge evaluation completed.")

        return GraderResult(
            grader_name=self.name,
            grader_type="llm_judge",
            score=normalized,
            passed=passed,
            weight=task.judge_rubric.weight,
            reason=reasoning,
            details={
                "raw_score_1_to_5": clamped,
                "judge_model": judge_adapter.model_id,
                "criteria_scores": parsed.get("criteria_scores", {}),
            },
        )
