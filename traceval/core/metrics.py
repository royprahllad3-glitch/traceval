"""Statistical evaluation metrics: pass@k, pass^k, bootstrap CIs, and aggregation."""

from __future__ import annotations

import math
import random
from collections import defaultdict

from traceval.core.models import EvalRunSummary, TaskAggregate, TaskRunResult


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass@k: probability at least 1 of k samples passes."""
    if n <= 0 or k <= 0:
        return 0.0
    if c <= 0:
        return 0.0
    effective_k = min(k, n)
    if n - c < effective_k:
        return 1.0
    return 1.0 - (math.comb(n - c, effective_k) / math.comb(n, effective_k))


def pass_pow_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass^k: probability all k independent trials pass."""
    if n <= 0 or k <= 0:
        return 0.0
    effective_k = min(k, n)
    if c < effective_k:
        return 0.0
    return math.comb(c, effective_k) / math.comb(n, effective_k)


def bootstrap_ci(
    values: list[float],
    n_boot: int = 500,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute percentile bootstrap confidence interval for the mean."""
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (round(values[0], 4), round(values[0], 4))

    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    low_idx = max(0, int(alpha * n_boot))
    high_idx = min(n_boot - 1, int((1.0 - alpha) * n_boot))
    return (round(means[low_idx], 4), round(means[high_idx], 4))


def aggregate_run(
    summary: EvalRunSummary,
    results: list[TaskRunResult],
) -> EvalRunSummary:
    """Compute per-task and run-level aggregate statistics from trial results."""
    by_task: dict[str, list[TaskRunResult]] = defaultdict(list)
    for res in results:
        by_task[res.task_id].append(res)

    k = max(1, summary.trials_per_task)
    task_aggs: list[TaskAggregate] = []

    for task_id, trials in by_task.items():
        n = len(trials)
        c = sum(1 for t in trials if t.passed)
        task_aggs.append(
            TaskAggregate(
                task_id=task_id,
                task_title=trials[0].task_title,
                difficulty=trials[0].difficulty,
                trials=n,
                passes=c,
                pass_rate=round(c / n, 4),
                pass_at_k=round(pass_at_k(n, c, k), 4),
                pass_pow_k=round(pass_pow_k(n, c, k), 4),
                avg_score=round(sum(t.composite_score for t in trials) / n, 4),
                avg_turns=round(sum(t.turns_used for t in trials) / n, 2),
                avg_efficiency=round(sum(t.trajectory_efficiency for t in trials) / n, 4),
                avg_latency_ms=round(sum(t.latency_ms for t in trials) / n, 1),
                total_cost_usd=round(sum(t.total_cost_usd for t in trials), 6),
            )
        )

    total_trials = len(results)
    passed_trials = sum(1 for r in results if r.passed)
    scores = [r.composite_score for r in results]
    ci_low, ci_high = bootstrap_ci(scores)

    summary.total_tasks = len(task_aggs)
    summary.total_trials = total_trials
    summary.passed_trials = passed_trials
    summary.pass_at_1 = round(passed_trials / total_trials, 4) if total_trials else 0.0
    summary.pass_at_k = (
        round(sum(a.pass_at_k for a in task_aggs) / len(task_aggs), 4) if task_aggs else 0.0
    )
    summary.pass_pow_k = (
        round(sum(a.pass_pow_k for a in task_aggs) / len(task_aggs), 4) if task_aggs else 0.0
    )
    summary.avg_score = round(sum(scores) / total_trials, 4) if total_trials else 0.0
    summary.score_ci_low = ci_low
    summary.score_ci_high = ci_high
    summary.avg_turns = (
        round(sum(r.turns_used for r in results) / total_trials, 2) if total_trials else 0.0
    )
    summary.avg_efficiency = (
        round(sum(r.trajectory_efficiency for r in results) / total_trials, 4)
        if total_trials
        else 0.0
    )
    summary.avg_latency_ms = (
        round(sum(r.latency_ms for r in results) / total_trials, 1) if total_trials else 0.0
    )
    summary.total_tokens = sum(r.total_tokens for r in results)
    summary.total_cost_usd = round(sum(r.total_cost_usd for r in results), 6)
    summary.task_aggregates = task_aggs
    summary.results = results
    return summary
