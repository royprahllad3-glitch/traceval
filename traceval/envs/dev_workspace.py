"""Sandboxed virtual developer repository environment with real unittest execution."""

from __future__ import annotations

import copy
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from traceval.core.models import ToolSpec
from traceval.envs.base import ToolEnvironment


class DevWorkspaceEnvironment(ToolEnvironment):
    """Virtual file workspace that runs Python unittest in an isolated temp dir."""

    env_type = "dev_workspace"

    def reset(self, initial_state: dict[str, Any]) -> None:
        state = copy.deepcopy(initial_state)
        self.files: dict[str, str] = state.get("files", {})
        self.tests_passed: bool = False
        self.tests_run_count: int = 0
        self.last_test_output: str = ""

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(
            {
                "files": self.files,
                "tests_passed": self.tests_passed,
                "tests_run_count": self.tests_run_count,
                "last_test_output": self.last_test_output,
            }
        )

    def _register_tools(self) -> None:
        self.register_tool(
            ToolSpec(
                name="list_files",
                description="List all file paths in the virtual repository, optionally filtered by prefix.",
                parameters={
                    "type": "object",
                    "properties": {"prefix": {"type": "string"}},
                },
            ),
            self._list_files,
        )
        self.register_tool(
            ToolSpec(
                name="read_file",
                description="Read the full text content of a file in the repository.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            ),
            self._read_file,
        )
        self.register_tool(
            ToolSpec(
                name="search_code",
                description="Search all repository files for a substring and return matching lines.",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            ),
            self._search_code,
        )
        self.register_tool(
            ToolSpec(
                name="edit_file",
                description="Replace an exact substring `old_text` with `new_text` in `path`.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
            ),
            self._edit_file,
        )
        self.register_tool(
            ToolSpec(
                name="write_file",
                description="Create or overwrite a file at `path` with `content`.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            ),
            self._write_file,
        )
        self.register_tool(
            ToolSpec(
                name="run_tests",
                description="Run Python unittest suite in an isolated sandbox and return pass/fail output.",
                parameters={
                    "type": "object",
                    "properties": {"pattern": {"type": "string"}},
                },
            ),
            self._run_tests,
        )

    @staticmethod
    def _normalize_path(path: str) -> str:
        clean = path.replace("\\", "/").lstrip("/")
        if ".." in Path(clean).parts:
            raise ValueError("Path traversal '..' is not allowed")
        return clean

    def _list_files(self, prefix: str = "") -> dict[str, Any]:
        norm = prefix.replace("\\", "/").lstrip("/")
        matched = sorted(p for p in self.files if p.startswith(norm))
        return {"files": matched, "count": len(matched)}

    def _read_file(self, path: str) -> dict[str, Any]:
        norm = self._normalize_path(path)
        if norm not in self.files:
            return {"error": f"File '{norm}' does not exist"}
        return {"path": norm, "content": self.files[norm]}

    def _search_code(self, query: str) -> dict[str, Any]:
        matches: list[dict[str, Any]] = []
        for path in sorted(self.files):
            for idx, line in enumerate(self.files[path].splitlines(), start=1):
                if query in line:
                    matches.append({"path": path, "line": idx, "text": line.strip()})
        return {"query": query, "matches": matches[:50]}

    def _edit_file(self, path: str, old_text: str, new_text: str) -> dict[str, Any]:
        norm = self._normalize_path(path)
        if norm not in self.files:
            return {"error": f"File '{norm}' does not exist"}
        content = self.files[norm]
        if old_text not in content:
            return {"error": f"Target text not found in '{norm}'"}
        self.files[norm] = content.replace(old_text, new_text, 1)
        self.tests_passed = False
        return {"path": norm, "status": "edited"}

    def _write_file(self, path: str, content: str) -> dict[str, Any]:
        norm = self._normalize_path(path)
        self.files[norm] = content
        self.tests_passed = False
        return {"path": norm, "status": "written", "bytes": len(content)}

    def _run_tests(self, pattern: str = "test_*.py") -> dict[str, Any]:
        self.tests_run_count += 1
        with tempfile.TemporaryDirectory(prefix="traceval_dev_") as tmpdir:
            root = Path(tmpdir)
            for rel_path, content in self.files.items():
                target = root / rel_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")

            cmd = [
                sys.executable,
                "-m",
                "unittest",
                "discover",
                "-s",
                ".",
                "-p",
                pattern or "test_*.py",
                "-v",
            ]
            proc = subprocess.run(
                cmd,
                cwd=root,
                capture_output=True,
                text=True,
                timeout=8,
            )
            combined = (proc.stdout + "\n" + proc.stderr).strip()
            self.tests_passed = proc.returncode == 0
            self.last_test_output = combined[-3000:]
            return {
                "passed": self.tests_passed,
                "returncode": proc.returncode,
                "output": self.last_test_output,
            }
