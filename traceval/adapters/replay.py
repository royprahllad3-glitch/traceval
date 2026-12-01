"""Deterministic cassette record/replay wrappers for zero-cost reproducible evals."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

from traceval.adapters.base import Message, ModelAdapter, ModelResponse
from traceval.core.models import ToolSpec


def _request_fingerprint(
    model_id: str,
    messages: list[Message],
    tools: list[ToolSpec] | None,
    trial_index: int,
    task_id: str,
) -> str:
    if task_id:
        turn_index = sum(1 for m in messages if m.role == "assistant")
        tool_seq = [tc.name for m in messages if m.role == "assistant" for tc in m.tool_calls]
        payload: dict[str, Any] = {
            "model_id": model_id,
            "task_id": task_id,
            "trial_index": trial_index,
            "turn_index": turn_index,
            "tool_seq": tool_seq,
        }
    else:
        payload = {
            "model_id": model_id,
            "trial_index": trial_index,
            "messages": [m.model_dump() for m in messages],
            "tools": [t.model_dump() for t in (tools or [])],
        }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


class CassetteRecorderAdapter(ModelAdapter):
    """Wraps any ModelAdapter and records request->response mappings to JSON."""

    def __init__(self, inner: ModelAdapter, cassette_path: str | Path) -> None:
        super().__init__(inner.model_id)
        self.provider = f"record:{inner.provider}"
        self.inner = inner
        self.cassette_path = Path(cassette_path)
        self.cassette_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()
        self._entries: dict[str, dict[str, Any]] = {}
        if self.cassette_path.exists():
            self._entries = json.loads(self.cassette_path.read_text(encoding="utf-8"))

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.0,
        trial_index: int = 0,
        task_id: str = "",
    ) -> ModelResponse:
        key = _request_fingerprint(self.model_id, messages, tools, trial_index, task_id)
        resp = await self.inner.generate(
            messages=messages,
            tools=tools,
            temperature=temperature,
            trial_index=trial_index,
            task_id=task_id,
        )
        async with self._lock:
            self._entries[key] = resp.model_dump()
            self.cassette_path.write_text(json.dumps(self._entries, indent=2), encoding="utf-8")
        return resp


class CassetteReplayAdapter(ModelAdapter):
    """Replays previously recorded ModelResponses deterministically offline."""

    provider = "replay"

    def __init__(self, cassette_path: str | Path, model_id: str | None = None) -> None:
        self.cassette_path = Path(cassette_path)
        if not self.cassette_path.exists():
            raise FileNotFoundError(f"Replay cassette not found: {self.cassette_path}")
        self._entries: dict[str, dict[str, Any]] = json.loads(
            self.cassette_path.read_text(encoding="utf-8")
        )
        super().__init__(model_id or self.cassette_path.stem)

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.0,
        trial_index: int = 0,
        task_id: str = "",
    ) -> ModelResponse:
        key = _request_fingerprint(self.model_id, messages, tools, trial_index, task_id)
        if key not in self._entries:
            raise KeyError(
                f"No cassette entry for task={task_id} trial={trial_index} fingerprint={key}"
            )
        return ModelResponse.model_validate(self._entries[key])
