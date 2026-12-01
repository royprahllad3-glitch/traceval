"""YAML suite loader and built-in suite discovery."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from traceval.core.models import EvalTask

BUILTIN_SUITES_DIR = Path(__file__).resolve().parent.parent.parent / "suites"


def discover_suites(suites_dir: Path | None = None) -> dict[str, Path]:
    """Return mapping of suite_name -> YAML file path."""
    root = suites_dir or BUILTIN_SUITES_DIR
    if not root.exists():
        return {}
    return {p.stem: p for p in sorted(root.glob("*.yaml"))}


def load_suite(suite_or_path: str, suites_dir: Path | None = None) -> tuple[str, list[EvalTask]]:
    """Load tasks for a named built-in suite, 'all', or a YAML file path."""
    registry = discover_suites(suites_dir)

    if suite_or_path == "all":
        all_tasks: list[EvalTask] = []
        for name, path in registry.items():
            _, tasks = _load_yaml_file(path, default_suite=name)
            all_tasks.extend(tasks)
        return "all", all_tasks

    if suite_or_path in registry:
        return _load_yaml_file(registry[suite_or_path], default_suite=suite_or_path)

    candidate = Path(suite_or_path)
    if candidate.exists() and candidate.is_file():
        return _load_yaml_file(candidate, default_suite=candidate.stem)

    available = ", ".join(["all", *registry.keys()])
    raise FileNotFoundError(
        f"Suite '{suite_or_path}' not found. Available built-in suites: {available}"
    )


def _load_yaml_file(path: Path, default_suite: str) -> tuple[str, list[EvalTask]]:
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        suite_name = str(raw.get("suite") or default_suite)
        items = raw.get("tasks", [])
    elif isinstance(raw, list):
        suite_name = default_suite
        items = raw
    else:
        raise ValueError(f"Invalid suite YAML format in {path}")

    tasks = [EvalTask.model_validate({"suite": suite_name, **item}) for item in items]
    return suite_name, tasks
