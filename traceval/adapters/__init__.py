"""Model adapter factory and exports."""

from __future__ import annotations

from pathlib import Path

from traceval.adapters.base import Message, ModelAdapter, ModelResponse
from traceval.adapters.mock_agents import ScriptedMockAgentAdapter
from traceval.adapters.providers import (
    AdapterConfigError,
    AnthropicAdapter,
    GeminiAdapter,
    OllamaAdapter,
    OpenAIAdapter,
)
from traceval.adapters.replay import CassetteRecorderAdapter, CassetteReplayAdapter


def create_adapter(
    provider: str,
    model_id: str,
    record_cassette: str | Path | None = None,
    replay_cassette: str | Path | None = None,
    base_url: str | None = None,
) -> ModelAdapter:
    """Instantiate a ModelAdapter by provider name, with optional record/replay wrapping."""
    if replay_cassette or provider == "replay":
        if not replay_cassette:
            raise ValueError("replay_cassette path is required when provider='replay'")
        return CassetteReplayAdapter(cassette_path=replay_cassette, model_id=model_id)

    norm = provider.lower().strip()
    if norm == "mock":
        adapter: ModelAdapter = ScriptedMockAgentAdapter(model_id=model_id)
    elif norm == "openai":
        adapter = OpenAIAdapter(model_id=model_id, base_url=base_url)
    elif norm == "anthropic":
        adapter = AnthropicAdapter(model_id=model_id)
    elif norm == "gemini":
        adapter = GeminiAdapter(model_id=model_id)
    elif norm == "ollama":
        adapter = OllamaAdapter(model_id=model_id, base_url=base_url)
    else:
        raise ValueError(f"Unsupported provider '{provider}'")

    if record_cassette:
        return CassetteRecorderAdapter(inner=adapter, cassette_path=record_cassette)
    return adapter


__all__ = [
    "AdapterConfigError",
    "AnthropicAdapter",
    "CassetteRecorderAdapter",
    "CassetteReplayAdapter",
    "GeminiAdapter",
    "Message",
    "ModelAdapter",
    "ModelResponse",
    "OllamaAdapter",
    "OpenAIAdapter",
    "ScriptedMockAgentAdapter",
    "create_adapter",
]
