"""Core data models for tasks, traces, graders, and evaluation runs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str = "") -> str:
    short = uuid4().hex[:10]
    return f"{prefix}_{short}" if prefix else short


class ToolSpec(BaseModel):
    """JSON-schema definition of a tool exposed to the evaluated agent."""

    name: str
    description: str
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}, "required": []}
    )


class ToolCall(BaseModel):
    """A single tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str | None = None


class ToolResult(BaseModel):
    """Result returned by the environment for a ToolCall."""

    call_id: str
    name: str
    output: Any
    is_error: bool = False
    latency_ms: float = 0.0


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class TraceStep(BaseModel):
    """One agent turn: model generation followed by zero or more tool executions."""

    turn: int
    assistant_content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    finish_reason: str = "stop"


class StateAssertion(BaseModel):
    """Declarative assertion checked against the environment's final state."""

    path: str  # Dot-separated path into env state, e.g. "orders.ORD-1001.status"
    op: Literal[
        "equals",
        "not_equals",
        "contains",
        "not_contains",
        "subset",
        "approx",
        "gt",
        "lt",
        "exists",
        "not_exists",
        "len_equals",
    ] = "equals"
    value: Any = None
    tolerance: float = 1e-4
    description: str = ""


class TrajectoryExpectation(BaseModel):
    """Constraints and efficiency targets on the tool-call trajectory."""

    required_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    ordered_tools: list[str] = Field(default_factory=list)
    optimal_steps: int | None = None
    max_duplicate_calls: int = 1


class ResponseExpectation(BaseModel):
    """Deterministic checks on the agent's final natural-language answer."""

    must_contain: list[str] = Field(default_factory=list)
    must_not_contain: list[str] = Field(default_factory=list)
    regex_match: list[str] = Field(default_factory=list)
    json_schema: dict[str, Any] | None = None


class JudgeRubric(BaseModel):
    """Rubric configuration for optional LLM-as-a-Judge grading."""

    criteria: list[str] = Field(default_factory=list)
    weight: float = 0.25
    threshold: float = 0.7


class EvalTask(BaseModel):
    """Complete specification of a single agent evaluation task."""

    id: str
    suite: str
    title: str
    description: str
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    tags: list[str] = Field(default_factory=list)
    env_type: Literal["customer_ops", "dev_workspace", "data_analyst"]
    initial_state: dict[str, Any] = Field(default_factory=dict)
    system_prompt: str = (
        "You are a precise autonomous agent. Use the available tools to inspect state, "
        "follow policies, verify your changes, and give a concise, accurate final answer."
    )
    user_prompt: str
    max_turns: int = 10
    state_assertions: list[StateAssertion] = Field(default_factory=list)
    trajectory: TrajectoryExpectation = Field(default_factory=TrajectoryExpectation)
    response: ResponseExpectation = Field(default_factory=ResponseExpectation)
    judge_rubric: JudgeRubric | None = None


class GraderResult(BaseModel):
    """Output of a single grader on a TaskRunResult."""

    grader_name: str
    grader_type: Literal["state", "trajectory", "response", "llm_judge"]
    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    weight: float = 1.0
    reason: str
    details: dict[str, Any] = Field(default_factory=dict)


class TaskRunResult(BaseModel):
    """Result for one trial of one EvalTask."""

    id: str = Field(default_factory=lambda: new_id("tr"))
    task_id: str
    task_title: str
    suite: str
    difficulty: str
    trial_index: int = 0
    status: Literal["completed", "max_turns", "timeout", "error"] = "completed"
    error_message: str | None = None
    steps: list[TraceStep] = Field(default_factory=list)
    final_response: str = ""
    initial_env_state: dict[str, Any] = Field(default_factory=dict)
    final_env_state: dict[str, Any] = Field(default_factory=dict)
    grader_results: list[GraderResult] = Field(default_factory=list)
    composite_score: float = 0.0
    passed: bool = False
    turns_used: int = 0
    tool_call_count: int = 0
    trajectory_efficiency: float = 1.0
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_cost_usd: float = 0.0
    latency_ms: float = 0.0


class TaskAggregate(BaseModel):
    """Aggregated multi-trial metrics for a single task inside a run."""

    task_id: str
    task_title: str
    difficulty: str
    trials: int
    passes: int
    pass_rate: float
    pass_at_k: float
    pass_pow_k: float
    avg_score: float
    avg_turns: float
    avg_efficiency: float
    avg_latency_ms: float
    total_cost_usd: float


class EvalRunSummary(BaseModel):
    """Top-level metadata and aggregate metrics for an evaluation run."""

    run_id: str = Field(default_factory=lambda: new_id("run"))
    suite: str
    model_id: str
    provider: str
    judge_model_id: str | None = None
    trials_per_task: int = 1
    concurrency: int = 4
    created_at: str = Field(default_factory=utc_now_iso)
    duration_ms: float = 0.0
    total_tasks: int = 0
    total_trials: int = 0
    passed_trials: int = 0
    pass_at_1: float = 0.0
    pass_at_k: float = 0.0
    pass_pow_k: float = 0.0
    avg_score: float = 0.0
    score_ci_low: float = 0.0
    score_ci_high: float = 0.0
    avg_turns: float = 0.0
    avg_efficiency: float = 0.0
    avg_latency_ms: float = 0.0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    notes: str = ""
    task_aggregates: list[TaskAggregate] = Field(default_factory=list)
    results: list[TaskRunResult] = Field(default_factory=list)


class TaskDiffItem(BaseModel):
    """Comparison of a single task between baseline and candidate runs."""

    task_id: str
    task_title: str
    baseline_pass_rate: float
    candidate_pass_rate: float
    baseline_score: float
    candidate_score: float
    score_delta: float
    pass_rate_delta: float
    status: Literal["regression", "improvement", "unchanged_pass", "unchanged_fail"]


class RunDiffReport(BaseModel):
    """Regression & improvement report comparing two EvalRunSummary records."""

    baseline_run_id: str
    candidate_run_id: str
    baseline_model: str
    candidate_model: str
    suite: str
    pass_at_1_delta: float
    pass_pow_k_delta: float
    avg_score_delta: float
    avg_latency_ms_delta: float
    cost_delta_usd: float
    regressions: list[TaskDiffItem] = Field(default_factory=list)
    improvements: list[TaskDiffItem] = Field(default_factory=list)
    unchanged: list[TaskDiffItem] = Field(default_factory=list)
