"""FastAPI REST API and static dashboard server for Traceval."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from traceval.adapters import ScriptedMockAgentAdapter, create_adapter
from traceval.runner import AsyncEvalRunner
from traceval.store import RunStore
from traceval.suites import discover_suites, load_suite

STATIC_DIR = Path(__file__).resolve().parent / "static"


class LaunchRunRequest(BaseModel):
    suite: str = "all"
    provider: str = "mock"
    model_id: str = "mock-frontier"
    trials_per_task: int = Field(default=3, ge=1, le=10)
    concurrency: int = Field(default=6, ge=1, le=20)
    use_judge: bool = True
    notes: str = ""


def create_app(
    db_path: str | Path = ".traceval/evals.db",
    seed_demo: bool = True,
) -> FastAPI:
    """Create configured FastAPI application for the Traceval dashboard."""
    store = RunStore(db_path=db_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if seed_demo and not store.list_runs(limit=1):
            _, tasks = load_suite("all")
            judge = ScriptedMockAgentAdapter("mock-judge")
            for model_id, note in [
                ("mock-flaky", "Baseline noisy policy-skipping agent"),
                ("mock-balanced", "Mid-tier agent with occasional redundant steps"),
                ("mock-frontier", "Frontier agent with full verification"),
            ]:
                runner = AsyncEvalRunner(
                    adapter=ScriptedMockAgentAdapter(model_id),
                    judge_adapter=judge,
                    trials_per_task=3,
                    concurrency=8,
                )
                summary = await runner.run_suite(suite_name="all", tasks=tasks, notes=note)
                store.save_run(summary)
        yield

    app = FastAPI(title="Traceval Dashboard API", version="0.1.0", lifespan=lifespan)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/suites")
    def list_suites() -> list[dict]:
        found = discover_suites()
        out = []
        total_all = 0
        for name in found:
            _, tasks = load_suite(name)
            total_all += len(tasks)
            out.append(
                {
                    "name": name,
                    "task_count": len(tasks),
                    "tasks": [
                        {
                            "id": t.id,
                            "title": t.title,
                            "difficulty": t.difficulty,
                            "env_type": t.env_type,
                            "tags": t.tags,
                        }
                        for t in tasks
                    ],
                }
            )
        return [{"name": "all", "task_count": total_all, "tasks": []}, *out]

    @app.get("/api/runs")
    def list_runs(limit: int = Query(50, ge=1, le=200), suite: Optional[str] = None) -> list[dict]:
        return store.list_runs(limit=limit, suite=suite)

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict:
        run = store.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        return run.model_dump()

    @app.delete("/api/runs/{run_id}")
    def delete_run(run_id: str) -> dict[str, bool]:
        deleted = store.delete_run(run_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        return {"deleted": True}

    @app.get("/api/diff")
    def diff_runs(baseline: str = Query(...), candidate: str = Query(...)) -> dict:
        try:
            report = store.diff_runs(baseline, candidate)
            return report.model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/runs")
    async def launch_run(req: LaunchRunRequest) -> dict:
        try:
            suite_name, tasks = load_suite(req.suite)
            adapter = create_adapter(provider=req.provider, model_id=req.model_id)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        judge = ScriptedMockAgentAdapter("mock-judge") if req.use_judge else None
        runner = AsyncEvalRunner(
            adapter=adapter,
            judge_adapter=judge,
            trials_per_task=req.trials_per_task,
            concurrency=req.concurrency,
        )
        summary = await runner.run_suite(suite_name=suite_name, tasks=tasks, notes=req.notes)
        store.save_run(summary)
        return summary.model_dump()

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(STATIC_DIR / "index.html")

    return app
