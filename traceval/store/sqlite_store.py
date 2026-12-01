"""SQLite persistence store for evaluation runs, traces, and regression diffs."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
from pathlib import Path
from typing import Iterator

from traceval.core.models import EvalRunSummary, RunDiffReport, TaskDiffItem


class RunStore:
    """Persists EvalRunSummary records and computes run-to-run regression diffs."""

    def __init__(self, db_path: str | Path = ".traceval/evals.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_runs (
                    run_id TEXT PRIMARY KEY,
                    suite TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    trials_per_task INTEGER NOT NULL,
                    total_tasks INTEGER NOT NULL,
                    total_trials INTEGER NOT NULL,
                    pass_at_1 REAL NOT NULL,
                    pass_at_k REAL NOT NULL,
                    pass_pow_k REAL NOT NULL,
                    avg_score REAL NOT NULL,
                    avg_efficiency REAL NOT NULL,
                    avg_latency_ms REAL NOT NULL,
                    total_cost_usd REAL NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )

    def save_run(self, summary: EvalRunSummary) -> str:
        """Persist a full EvalRunSummary (including traces) into SQLite."""
        payload = summary.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO eval_runs (
                    run_id, suite, model_id, provider, created_at,
                    trials_per_task, total_tasks, total_trials,
                    pass_at_1, pass_at_k, pass_pow_k, avg_score,
                    avg_efficiency, avg_latency_ms, total_cost_usd, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    summary.run_id,
                    summary.suite,
                    summary.model_id,
                    summary.provider,
                    summary.created_at,
                    summary.trials_per_task,
                    summary.total_tasks,
                    summary.total_trials,
                    summary.pass_at_1,
                    summary.pass_at_k,
                    summary.pass_pow_k,
                    summary.avg_score,
                    summary.avg_efficiency,
                    summary.avg_latency_ms,
                    summary.total_cost_usd,
                    payload,
                ),
            )
            conn.commit()
        return summary.run_id

    def list_runs(self, limit: int = 50, suite: str | None = None) -> list[dict]:
        """Return lightweight run metadata ordered newest first."""
        query = (
            "SELECT run_id, suite, model_id, provider, created_at, trials_per_task, "
            "total_tasks, total_trials, pass_at_1, pass_at_k, pass_pow_k, avg_score, "
            "avg_efficiency, avg_latency_ms, total_cost_usd FROM eval_runs"
        )
        params: list[object] = []
        if suite:
            query += " WHERE suite = ?"
            params.append(suite)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_run(self, run_id: str) -> EvalRunSummary | None:
        """Load full EvalRunSummary including step traces and grader results."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM eval_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if not row:
                return None
            return EvalRunSummary.model_validate(json.loads(row["payload_json"]))

    def delete_run(self, run_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM eval_runs WHERE run_id = ?", (run_id,))
            conn.commit()
            return cur.rowcount > 0

    def diff_runs(
        self,
        baseline_run_id: str,
        candidate_run_id: str,
        score_threshold: float = 0.05,
    ) -> RunDiffReport:
        """Compare baseline and candidate runs to detect regressions and improvements."""
        base = self.get_run(baseline_run_id)
        cand = self.get_run(candidate_run_id)
        if not base:
            raise KeyError(f"Baseline run '{baseline_run_id}' not found")
        if not cand:
            raise KeyError(f"Candidate run '{candidate_run_id}' not found")

        base_map = {a.task_id: a for a in base.task_aggregates}
        cand_map = {a.task_id: a for a in cand.task_aggregates}
        common_ids = [tid for tid in cand_map if tid in base_map]

        regressions: list[TaskDiffItem] = []
        improvements: list[TaskDiffItem] = []
        unchanged: list[TaskDiffItem] = []

        for tid in common_ids:
            b = base_map[tid]
            c = cand_map[tid]
            score_delta = round(c.avg_score - b.avg_score, 4)
            pass_delta = round(c.pass_rate - b.pass_rate, 4)

            if pass_delta < -1e-6 or score_delta <= -score_threshold:
                status = "regression"
            elif pass_delta > 1e-6 or score_delta >= score_threshold:
                status = "improvement"
            elif c.pass_rate >= 0.5:
                status = "unchanged_pass"
            else:
                status = "unchanged_fail"

            item = TaskDiffItem(
                task_id=tid,
                task_title=c.task_title,
                baseline_pass_rate=b.pass_rate,
                candidate_pass_rate=c.pass_rate,
                baseline_score=b.avg_score,
                candidate_score=c.avg_score,
                score_delta=score_delta,
                pass_rate_delta=pass_delta,
                status=status,  # type: ignore[arg-type]
            )
            if status == "regression":
                regressions.append(item)
            elif status == "improvement":
                improvements.append(item)
            else:
                unchanged.append(item)

        return RunDiffReport(
            baseline_run_id=base.run_id,
            candidate_run_id=cand.run_id,
            baseline_model=base.model_id,
            candidate_model=cand.model_id,
            suite=cand.suite,
            pass_at_1_delta=round(cand.pass_at_1 - base.pass_at_1, 4),
            pass_pow_k_delta=round(cand.pass_pow_k - base.pass_pow_k, 4),
            avg_score_delta=round(cand.avg_score - base.avg_score, 4),
            avg_latency_ms_delta=round(cand.avg_latency_ms - base.avg_latency_ms, 1),
            cost_delta_usd=round(cand.total_cost_usd - base.total_cost_usd, 6),
            regressions=regressions,
            improvements=improvements,
            unchanged=unchanged,
        )
