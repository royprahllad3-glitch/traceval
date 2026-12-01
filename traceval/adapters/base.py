"""Provider-agnostic model adapter protocol and message types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field

from traceval.core.models import TokenUsage, ToolCall, ToolSpec


class Message(BaseModel):
    """Unified chat message across OpenAI, Anthropic, Gemini, Ollama, and mock adapters."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class ModelResponse(BaseModel):
    """Unified generation output from any ModelAdapter."""

    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    finish_reason: str = "stop"


class ModelAdapter(ABC):
    """Abstract async LLM adapter supporting multi-turn tool calling."""

    provider: str = "base"

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id

    @abstractmethod
    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.0,
        trial_index: int = 0,
        task_id: str = "",
    ) -> ModelResponse:
        """Generate the next assistant turn (text and/or tool calls)."""
