"""Async bounded-concurrency evaluation runner with multi-trial execution."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Callable

from traceval.adapters.base import Message, ModelAdapter
from traceval.core.metrics import aggregate_run
from traceval.core.models import EvalRunSummary, EvalTask, TaskRunResult, TraceStep
from traceval.core.pricing import estimate_cost_usd
from traceval.envs import create_environment
from traceval.graders import grade_task_result

ProgressCallback = Callable[[TaskRunResult, int, int], None]


class AsyncEvalRunner:
    """Executes an evaluation suite across tasks and trials with isolated environments."""

    def __init__(
        self,
        adapter: ModelAdapter,
        judge_adapter: ModelAdapter | None = None,
        trials_per_task: int = 1,
        concurrency: int = 4,
        temperature: float = 0.0,
        task_timeout_s: float = 90.0,
    ) -> None:
        self.adapter = adapter
        self.judge_adapter = judge_adapter
        self.trials_per_task = max(1, trials_per_task)
        self.concurrency = max(1, concurrency)
        self.temperature = temperature
        self.task_timeout_s = task_timeout_s

    async def _run_single_trial(self, task: EvalTask, trial_index: int) -> TaskRunResult:
        t0 = time.perf_counter()
        env = create_environment(task.env_type, task.initial_state)
        initial_snapshot = env.snapshot()
        tools = env.tools()

        messages: list[Message] = [
            Message(role="system", content=task.system_prompt),
            Message(role="user", content=task.user_prompt),
        ]
        steps: list[TraceStep] = []
        final_response = ""
        status: str = "completed"
        error_message: str | None = None

        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_cost = 0.0
        tool_call_count = 0

        try:
            for turn in range(1, task.max_turns + 1):
                resp = await asyncio.wait_for(
                    self.adapter.generate(
                        messages=messages,
                        tools=tools,
                        temperature=self.temperature,
                        trial_index=trial_index,
                        task_id=task.id,
                    ),
                    timeout=self.task_timeout_s,
                )
                step_cost = estimate_cost_usd(self.adapter.model_id, resp.usage)
                total_prompt_tokens += resp.usage.prompt_tokens
                total_completion_tokens += resp.usage.completion_tokens
                total_cost += step_cost

                assistant_msg = Message(
                    role="assistant",
                    content=resp.content,
                    tool_calls=resp.tool_calls,
                )
                messages.append(assistant_msg)

                tool_results = []
                if resp.tool_calls:
                    for tc in resp.tool_calls:
                        tool_call_count += 1
                        tr = await env.execute(tc)
                        tool_results.append(tr)
                        serialized = (
                            tr.output if isinstance(tr.output, str) else json.dumps(tr.output)
                        )
                        messages.append(
                            Message(
                                role="tool",
                                content=serialized,
                                tool_call_id=tc.id,
                                name=tc.name,
                            )
                        )

                steps.append(
                    TraceStep(
                        turn=turn,
                        assistant_content=resp.content,
                        tool_calls=resp.tool_calls,
                        tool_results=tool_results,
                        usage=resp.usage,
                        latency_ms=resp.latency_ms,
                        cost_usd=step_cost,
                        finish_reason=resp.finish_reason,
                    )
                )

                if not resp.tool_calls:
                    final_response = resp.content
                    break
            else:
                status = "max_turns"
                final_response = steps[-1].assistant_content if steps else ""
        except asyncio.TimeoutError:
            status = "timeout"
            error_message = f"Timed out after {self.task_timeout_s}s"
        except Exception as exc:  # noqa: BLE001
            status = "error"
            error_message = str(exc)

        final_snapshot = env.snapshot()
        total_latency = round((time.perf_counter() - t0) * 1000, 1)

        result = TaskRunResult(
            task_id=task.id,
            task_title=task.title,
            suite=task.suite,
            difficulty=task.difficulty,
            trial_index=trial_index,
            status=status,  # type: ignore[arg-type]
            error_message=error_message,
            steps=steps,
            final_response=final_response,
            initial_env_state=initial_snapshot,
            final_env_state=final_snapshot,
            turns_used=len(steps),
            tool_call_count=tool_call_count,
            total_tokens=total_prompt_tokens + total_completion_tokens,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            total_cost_usd=round(total_cost, 6),
            latency_ms=total_latency,
        )

        graders, composite, passed, efficiency = await grade_task_result(
            task=task,
            result=result,
            judge_adapter=self.judge_adapter,
        )
        result.grader_results = graders
        result.composite_score = composite
        result.passed = passed
        result.trajectory_efficiency = efficiency
        return result

    async def run_suite(
        self,
        suite_name: str,
        tasks: list[EvalTask],
        notes: str = "",
        on_progress: ProgressCallback | None = None,
    ) -> EvalRunSummary:
        """Execute all tasks x trials concurrently and return an aggregated EvalRunSummary."""
        t0 = time.perf_counter()
        sem = asyncio.Semaphore(self.concurrency)
        work_items = [
            (task, trial_idx)
            for task in tasks
            for trial_idx in range(self.trials_per_task)
        ]
        total = len(work_items)
        completed_count = 0
        results: list[TaskRunResult] = []

        async def _worker(task: EvalTask, trial_idx: int) -> TaskRunResult:
            async with sem:
                return await self._run_single_trial(task, trial_idx)

        coros = [_worker(task, idx) for task, idx in work_items]
        for fut in asyncio.as_completed(coros):
            res = await fut
            results.append(res)
            completed_count += 1
            if on_progress:
                on_progress(res, completed_count, total)

        # Deterministic sort order by task_id then trial_index
        task_order = {t.id: i for i, t in enumerate(tasks)}
        results.sort(key=lambda r: (task_order.get(r.task_id, 9999), r.trial_index))

        summary = EvalRunSummary(
            suite=suite_name,
            model_id=self.adapter.model_id,
            provider=self.adapter.provider,
            judge_model_id=self.judge_adapter.model_id if self.judge_adapter else None,
            trials_per_task=self.trials_per_task,
            concurrency=self.concurrency,
            duration_ms=round((time.perf_counter() - t0) * 1000, 1),
            notes=notes,
        )
        return aggregate_run(summary, results)
