"""Typer + Rich CLI for Traceval."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from traceval.adapters import ScriptedMockAgentAdapter, create_adapter
from traceval.runner import AsyncEvalRunner
from traceval.store import RunStore
from traceval.suites import discover_suites, load_suite

app = typer.Typer(
    name="traceval",
    help="Traceval: Agent & Tool-Use Evaluation Harness.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def suites() -> None:
    """List available built-in benchmark suites."""
    found = discover_suites()
    table = Table(title="Available Eval Suites")
    table.add_column("Suite", style="cyan", no_wrap=True)
    table.add_column("Tasks", justify="right")
    table.add_column("Path", style="dim")

    for name, path in found.items():
        _, tasks = load_suite(name)
        table.add_row(name, str(len(tasks)), str(path))
    console.print(table)


@app.command()
def run(
    suite: str = typer.Option("all", "--suite", "-s", help="Suite name ('all', 'customer_ops', etc.) or YAML path"),
    provider: str = typer.Option("mock", "--provider", "-p", help="mock | openai | anthropic | gemini | ollama | replay"),
    model: str = typer.Option("mock-frontier", "--model", "-m", help="Model ID (e.g. mock-frontier, gpt-4o-mini, gemini-2.5-flash)"),
    trials: int = typer.Option(3, "--trials", "-k", help="Number of trials per task (computes pass@k and pass^k)"),
    concurrency: int = typer.Option(6, "--concurrency", "-c", help="Max concurrent task trials"),
    judge: Optional[str] = typer.Option("mock-judge", "--judge", help="Judge model ('mock-judge' or 'none')"),
    record: Optional[Path] = typer.Option(None, "--record", help="Record LLM calls to replay cassette JSON"),
    replay: Optional[Path] = typer.Option(None, "--replay", help="Replay LLM calls from cassette JSON"),
    db_path: Path = typer.Option(Path(".traceval/evals.db"), "--db", help="SQLite store path"),
    compare_to: Optional[str] = typer.Option(None, "--compare-to", help="Baseline run_id to diff against"),
    fail_on_regression: bool = typer.Option(False, "--fail-on-regression", help="Exit 1 if regressions found"),
) -> None:
    """Run an agent evaluation suite and persist traces to SQLite."""
    suite_name, tasks = load_suite(suite)
    adapter = create_adapter(
        provider=provider,
        model_id=model,
        record_cassette=record,
        replay_cassette=replay,
    )
    judge_adapter = (
        None if (judge is None or judge.lower() == "none") else ScriptedMockAgentAdapter(judge)
    )
    runner = AsyncEvalRunner(
        adapter=adapter,
        judge_adapter=judge_adapter,
        trials_per_task=trials,
        concurrency=concurrency,
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        p_task = progress.add_task(
            f"Running {suite_name} ({len(tasks)} tasks x {trials} trials) on {model}...",
            total=len(tasks) * trials,
        )

        def _on_prog(_res, done: int, total: int) -> None:
            progress.update(p_task, completed=done, description=f"Completed {done}/{total} trials")

        summary = asyncio.run(runner.run_suite(suite_name=suite_name, tasks=tasks, on_progress=_on_prog))

    store = RunStore(db_path=db_path)
    store.save_run(summary)

    tbl = Table(title=f"Run {summary.run_id} — {summary.suite} ({summary.model_id})")
    tbl.add_column("Task ID", style="cyan")
    tbl.add_column("Title")
    tbl.add_column("Pass Rate", justify="right")
    tbl.add_column(f"pass@{trials}", justify="right")
    tbl.add_column(f"pass^{trials}", justify="right")
    tbl.add_column("Avg Score", justify="right")
    tbl.add_column("Efficiency", justify="right")

    for agg in summary.task_aggregates:
        color = "green" if agg.pass_rate == 1.0 else ("yellow" if agg.pass_rate > 0 else "red")
        tbl.add_row(
            agg.task_id,
            agg.task_title,
            f"[{color}]{agg.pass_rate * 100:.0f}% ({agg.passes}/{agg.trials})[/{color}]",
            f"{agg.pass_at_k * 100:.1f}%",
            f"{agg.pass_pow_k * 100:.1f}%",
            f"{agg.avg_score:.3f}",
            f"{agg.avg_efficiency * 100:.0f}%",
        )
    console.print(tbl)
    console.print(
        f"[bold]Summary:[/bold] pass@1={summary.pass_at_1*100:.1f}% | "
        f"pass@{trials}={summary.pass_at_k*100:.1f}% | "
        f"pass^{trials}={summary.pass_pow_k*100:.1f}% | "
        f"avg_score={summary.avg_score:.3f} (95% CI [{summary.score_ci_low:.3f}, {summary.score_ci_high:.3f}]) | "
        f"cost=${summary.total_cost_usd:.4f}"
    )

    if compare_to:
        report = store.diff_runs(compare_to, summary.run_id)
        _print_diff(report)
        if fail_on_regression and report.regressions:
            raise typer.Exit(code=1)


@app.command()
def runs(
    limit: int = typer.Option(20, "--limit", "-n"),
    db_path: Path = typer.Option(Path(".traceval/evals.db"), "--db"),
) -> None:
    """List saved evaluation runs."""
    store = RunStore(db_path=db_path)
    items = store.list_runs(limit=limit)
    tbl = Table(title="Saved Evaluation Runs")
    tbl.add_column("Run ID", style="cyan")
    tbl.add_column("Suite")
    tbl.add_column("Model")
    tbl.add_column("pass@1", justify="right")
    tbl.add_column("pass^k", justify="right")
    tbl.add_column("Avg Score", justify="right")
    tbl.add_column("Cost", justify="right")
    for r in items:
        tbl.add_row(
            r["run_id"],
            r["suite"],
            r["model_id"],
            f"{r['pass_at_1']*100:.1f}%",
            f"{r['pass_pow_k']*100:.1f}%",
            f"{r['avg_score']:.3f}",
            f"${r['total_cost_usd']:.4f}",
        )
    console.print(tbl)


@app.command()
def diff(
    baseline_id: str = typer.Argument(..., help="Baseline run_id"),
    candidate_id: str = typer.Argument(..., help="Candidate run_id"),
    db_path: Path = typer.Option(Path(".traceval/evals.db"), "--db"),
    fail_on_regression: bool = typer.Option(False, "--fail-on-regression"),
) -> None:
    """Compare two runs and report regressions/improvements."""
    store = RunStore(db_path=db_path)
    report = store.diff_runs(baseline_id, candidate_id)
    _print_diff(report)
    if fail_on_regression and report.regressions:
        raise typer.Exit(code=1)


def _print_diff(report) -> None:
    console.print(
        f"\n[bold]Diff {report.baseline_run_id} ({report.baseline_model}) -> "
        f"{report.candidate_run_id} ({report.candidate_model})[/bold]"
    )
    console.print(
        f"Δ pass@1: {report.pass_at_1_delta:+.3f} | Δ pass^k: {report.pass_pow_k_delta:+.3f} | "
        f"Δ score: {report.avg_score_delta:+.3f} | Δ latency: {report.avg_latency_ms_delta:+.1f}ms"
    )
    if report.regressions:
        console.print(f"[red]Regressions ({len(report.regressions)}):[/red]")
        for item in report.regressions:
            console.print(f"  - {item.task_id} ({item.task_title}): {item.baseline_score:.3f} -> {item.candidate_score:.3f}")
    if report.improvements:
        console.print(f"[green]Improvements ({len(report.improvements)}):[/green]")
        for item in report.improvements:
            console.print(f"  + {item.task_id} ({item.task_title}): {item.baseline_score:.3f} -> {item.candidate_score:.3f}")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8420, "--port"),
    db_path: Path = typer.Option(Path(".traceval/evals.db"), "--db"),
    seed_demo: bool = typer.Option(True, "--seed-demo/--no-seed-demo", help="Seed sample runs if DB is empty"),
) -> None:
    """Launch the Traceval local Web Dashboard & API server."""
    import uvicorn

    from traceval.server.app import create_app

    fastapi_app = create_app(db_path=db_path, seed_demo=seed_demo)
    console.print(f"[bold green]Traceval Dashboard[/bold green] -> http://{host}:{port}")
    uvicorn.run(fastapi_app, host=host, port=port)
