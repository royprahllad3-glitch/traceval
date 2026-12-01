"""Base class and schema validation for stateful agent tool environments."""

from __future__ import annotations

import copy
import time
from abc import ABC, abstractmethod
from typing import Any, Callable

import jsonschema

from traceval.core.models import ToolCall, ToolResult, ToolSpec


class ToolEnvironment(ABC):
    """Stateful sandboxed environment exposing JSON-schema tools to an agent."""

    env_type: str = "base"

    def __init__(self, initial_state: dict[str, Any] | None = None) -> None:
        self._initial_state = copy.deepcopy(initial_state or {})
        self._handlers: dict[str, tuple[ToolSpec, Callable[..., Any]]] = {}
        self._register_tools()
        self.reset(self._initial_state)

    @abstractmethod
    def _register_tools(self) -> None:
        """Register tool specs and handlers via `self.register_tool(...)`."""

    @abstractmethod
    def reset(self, initial_state: dict[str, Any]) -> None:
        """Reset environment state to `initial_state`."""

    @abstractmethod
    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable deep snapshot of the current state."""

    def register_tool(self, spec: ToolSpec, handler: Callable[..., Any]) -> None:
        self._handlers[spec.name] = (spec, handler)

    def tools(self) -> list[ToolSpec]:
        return [spec for spec, _ in self._handlers.values()]

    async def execute(self, call: ToolCall) -> ToolResult:
        """Validate arguments against tool JSON schema and execute handler."""
        t0 = time.perf_counter()
        if call.name not in self._handlers:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                output={"error": f"Unknown tool '{call.name}'"},
                is_error=True,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        spec, handler = self._handlers[call.name]
        try:
            jsonschema.validate(instance=call.arguments, schema=spec.parameters)
        except jsonschema.ValidationError as exc:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                output={"error": f"Invalid arguments for '{call.name}': {exc.message}"},
                is_error=True,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        try:
            output = handler(**call.arguments)
            is_error = isinstance(output, dict) and bool(output.get("error"))
            return ToolResult(
                call_id=call.id,
                name=call.name,
                output=output,
                is_error=is_error,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                call_id=call.id,
                name=call.name,
                output={"error": f"Tool execution error: {exc}"},
                is_error=True,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
