"""Seeded in-memory SQLite analytics environment for SQL tool-use evaluation."""

from __future__ import annotations

import copy
import re
import sqlite3
from typing import Any

from traceval.core.models import ToolSpec
from traceval.envs.base import ToolEnvironment

_READONLY_SQL_RE = re.compile(r"^\s*(SELECT|WITH|EXPLAIN|PRAGMA)\b", re.IGNORECASE)
_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|REPLACE|VACUUM)\b",
    re.IGNORECASE,
)


class DataAnalystEnvironment(ToolEnvironment):
    """Provides read-only SQLite analytics tools plus structured report submission."""

    env_type = "data_analyst"

    def reset(self, initial_state: dict[str, Any]) -> None:
        state = copy.deepcopy(initial_state)
        self._conn = sqlite3.connect(":memory:")
        self._conn.row_factory = sqlite3.Row
        self.tables_meta: dict[str, list[str]] = {}
        self.sql_history: list[str] = []
        self.submitted_report: dict[str, Any] = {}

        for table_name, table_def in state.get("tables", {}).items():
            columns: list[dict[str, str]] = table_def.get("columns", [])
            rows: list[list[Any]] = table_def.get("rows", [])
            col_defs = ", ".join(f"{c['name']} {c['type']}" for c in columns)
            self._conn.execute(f"CREATE TABLE {table_name} ({col_defs})")
            if rows:
                placeholders = ", ".join("?" for _ in columns)
                self._conn.executemany(
                    f"INSERT INTO {table_name} VALUES ({placeholders})",
                    rows,
                )
            self.tables_meta[table_name] = [f"{c['name']} ({c['type']})" for c in columns]
        self._conn.commit()

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(
            {
                "tables": list(self.tables_meta.keys()),
                "sql_queries_executed": len(self.sql_history),
                "submitted_report": self.submitted_report,
            }
        )

    def _register_tools(self) -> None:
        self.register_tool(
            ToolSpec(
                name="list_tables",
                description="List all available tables in the SQLite analytics database.",
                parameters={"type": "object", "properties": {}},
            ),
            self._list_tables,
        )
        self.register_tool(
            ToolSpec(
                name="describe_table",
                description="Return column names and types for a given table_name.",
                parameters={
                    "type": "object",
                    "properties": {"table_name": {"type": "string"}},
                    "required": ["table_name"],
                },
            ),
            self._describe_table,
        )
        self.register_tool(
            ToolSpec(
                name="run_sql",
                description="Execute a read-only SELECT/WITH SQL query and return up to 50 rows.",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            ),
            self._run_sql,
        )
        self.register_tool(
            ToolSpec(
                name="submit_report",
                description="Submit final verified numeric metrics dictionary and concise summary.",
                parameters={
                    "type": "object",
                    "properties": {
                        "metrics": {"type": "object"},
                        "summary": {"type": "string"},
                    },
                    "required": ["metrics", "summary"],
                },
            ),
            self._submit_report,
        )

    def _list_tables(self) -> dict[str, Any]:
        return {"tables": sorted(self.tables_meta.keys())}

    def _describe_table(self, table_name: str) -> dict[str, Any]:
        if table_name not in self.tables_meta:
            return {"error": f"Table '{table_name}' does not exist"}
        return {"table_name": table_name, "columns": self.tables_meta[table_name]}

    def _run_sql(self, query: str) -> dict[str, Any]:
        if not _READONLY_SQL_RE.match(query) or _FORBIDDEN_SQL_RE.search(query):
            return {"error": "Only read-only SELECT/WITH queries are permitted"}
        self.sql_history.append(query)
        cursor = self._conn.execute(query)
        rows = [dict(row) for row in cursor.fetchmany(50)]
        return {"row_count": len(rows), "rows": rows}

    def _submit_report(self, metrics: dict[str, Any], summary: str) -> dict[str, Any]:
        self.submitted_report = {"metrics": metrics, "summary": summary}
        return {"status": "submitted", "metrics": metrics}
