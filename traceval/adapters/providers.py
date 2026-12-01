"""Cloud and local LLM adapters via async httpx (OpenAI, Anthropic, Gemini, Ollama)."""

from __future__ import annotations

import json
import os
import time
from typing import Any
from uuid import uuid4

import httpx

from traceval.adapters.base import Message, ModelAdapter, ModelResponse
from traceval.core.models import TokenUsage, ToolCall, ToolSpec


class AdapterConfigError(RuntimeError):
    """Raised when a provider adapter lacks required credentials or configuration."""


def _parse_json_args(raw: str | dict[str, Any] | None) -> tuple[dict[str, Any], str | None]:
    if raw is None:
        return {}, None
    if isinstance(raw, dict):
        return raw, json.dumps(raw)
    try:
        parsed = json.loads(raw)
        return (parsed if isinstance(parsed, dict) else {"value": parsed}), raw
    except json.JSONDecodeError:
        return {}, raw


class OpenAIAdapter(ModelAdapter):
    """Adapter for OpenAI Chat Completions and OpenAI-compatible endpoints (vLLM, OpenRouter)."""

    provider = "openai"

    def __init__(
        self,
        model_id: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        super().__init__(model_id)
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout_s = timeout_s

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.0,
        trial_index: int = 0,
        task_id: str = "",
    ) -> ModelResponse:
        if not self.api_key:
            raise AdapterConfigError("OPENAI_API_KEY is not set.")

        payload_msgs: list[dict[str, Any]] = []
        for m in messages:
            entry: dict[str, Any] = {"role": m.role, "content": m.content}
            if m.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in m.tool_calls
                ]
            if m.role == "tool" and m.tool_call_id:
                entry["tool_call_id"] = m.tool_call_id
            payload_msgs.append(entry)

        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": payload_msgs,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]

        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        choice = data["choices"][0]
        msg = choice["message"]
        parsed_calls: list[ToolCall] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            args, raw_args = _parse_json_args(fn.get("arguments"))
            parsed_calls.append(
                ToolCall(
                    id=tc.get("id") or f"call_{uuid4().hex[:8]}",
                    name=fn.get("name", ""),
                    arguments=args,
                    raw_arguments=raw_args,
                )
            )
        u = data.get("usage", {})
        usage = TokenUsage(
            prompt_tokens=int(u.get("prompt_tokens", 0)),
            completion_tokens=int(u.get("completion_tokens", 0)),
            total_tokens=int(u.get("total_tokens", 0)),
        )
        return ModelResponse(
            content=msg.get("content") or "",
            tool_calls=parsed_calls,
            usage=usage,
            latency_ms=latency_ms,
            finish_reason=choice.get("finish_reason") or "stop",
        )


class AnthropicAdapter(ModelAdapter):
    """Adapter for Anthropic Messages API with tool_use blocks."""

    provider = "anthropic"

    def __init__(
        self,
        model_id: str = "claude-3-5-sonnet-latest",
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com",
        timeout_s: float = 60.0,
    ) -> None:
        super().__init__(model_id)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.0,
        trial_index: int = 0,
        task_id: str = "",
    ) -> ModelResponse:
        if not self.api_key:
            raise AdapterConfigError("ANTHROPIC_API_KEY is not set.")

        system_parts: list[str] = []
        anth_msgs: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "system":
                system_parts.append(m.content)
            elif m.role == "user":
                anth_msgs.append({"role": "user", "content": m.content})
            elif m.role == "assistant":
                blocks: list[dict[str, Any]] = []
                if m.content:
                    blocks.append({"type": "text", "text": m.content})
                for tc in m.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                anth_msgs.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
            elif m.role == "tool":
                tool_block = {
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id or "",
                    "content": m.content,
                }
                if anth_msgs and anth_msgs[-1]["role"] == "user" and isinstance(anth_msgs[-1]["content"], list):
                    anth_msgs[-1]["content"].append(tool_block)
                else:
                    anth_msgs.append({"role": "user", "content": [tool_block]})

        payload: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": 2048,
            "temperature": temperature,
            "messages": anth_msgs,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if tools:
            payload["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in tools
            ]

        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(
                f"{self.base_url}/v1/messages",
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in data.get("content", []):
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                calls.append(
                    ToolCall(
                        id=block.get("id") or f"call_{uuid4().hex[:8]}",
                        name=block.get("name", ""),
                        arguments=block.get("input") or {},
                    )
                )
        u = data.get("usage", {})
        in_tok = int(u.get("input_tokens", 0))
        out_tok = int(u.get("output_tokens", 0))
        return ModelResponse(
            content="\n".join(text_parts),
            tool_calls=calls,
            usage=TokenUsage(
                prompt_tokens=in_tok,
                completion_tokens=out_tok,
                total_tokens=in_tok + out_tok,
            ),
            latency_ms=latency_ms,
            finish_reason=data.get("stop_reason") or "stop",
        )


class GeminiAdapter(ModelAdapter):
    """Adapter for Google Gemini REST generateContent API with function calling."""

    provider = "gemini"

    def __init__(
        self,
        model_id: str = "gemini-2.5-flash",
        api_key: str | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        super().__init__(model_id)
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.timeout_s = timeout_s

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.0,
        trial_index: int = 0,
        task_id: str = "",
    ) -> ModelResponse:
        if not self.api_key:
            raise AdapterConfigError("GEMINI_API_KEY is not set.")

        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "system":
                system_parts.append(m.content)
            elif m.role == "user":
                contents.append({"role": "user", "parts": [{"text": m.content}]})
            elif m.role == "assistant":
                parts: list[dict[str, Any]] = []
                if m.content:
                    parts.append({"text": m.content})
                for tc in m.tool_calls:
                    parts.append({"functionCall": {"name": tc.name, "args": tc.arguments}})
                contents.append({"role": "model", "parts": parts or [{"text": ""}]})
            elif m.role == "tool":
                try:
                    resp_obj = json.loads(m.content)
                    if not isinstance(resp_obj, dict):
                        resp_obj = {"result": resp_obj}
                except json.JSONDecodeError:
                    resp_obj = {"result": m.content}
                part = {
                    "functionResponse": {
                        "name": m.name or "tool",
                        "response": resp_obj,
                    }
                }
                if contents and contents[-1]["role"] == "user":
                    contents[-1]["parts"].append(part)
                else:
                    contents.append({"role": "user", "parts": [part]})

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": temperature},
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        }
                        for t in tools
                    ]
                }
            ]

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_id}:generateContent?key={self.api_key}"
        )
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        cand = data.get("candidates", [{}])[0]
        parts = cand.get("content", {}).get("parts", [])
        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for part in parts:
            if "text" in part:
                text_parts.append(part["text"])
            elif "functionCall" in part:
                fc = part["functionCall"]
                calls.append(
                    ToolCall(
                        id=f"call_{uuid4().hex[:8]}",
                        name=fc.get("name", ""),
                        arguments=fc.get("args") or {},
                    )
                )
        u = data.get("usageMetadata", {})
        in_tok = int(u.get("promptTokenCount", 0))
        out_tok = int(u.get("candidatesTokenCount", 0))
        return ModelResponse(
            content="\n".join(text_parts),
            tool_calls=calls,
            usage=TokenUsage(
                prompt_tokens=in_tok,
                completion_tokens=out_tok,
                total_tokens=int(u.get("totalTokenCount", in_tok + out_tok)),
            ),
            latency_ms=latency_ms,
            finish_reason=cand.get("finishReason") or "stop",
        )


class OllamaAdapter(ModelAdapter):
    """Adapter for local Ollama `/api/chat` endpoint with tool calling."""

    provider = "ollama"

    def __init__(
        self,
        model_id: str = "llama3.1:8b",
        base_url: str | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        super().__init__(model_id)
        self.base_url = (base_url or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.timeout_s = timeout_s

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.0,
        trial_index: int = 0,
        task_id: str = "",
    ) -> ModelResponse:
        ollama_msgs: list[dict[str, Any]] = []
        for m in messages:
            entry: dict[str, Any] = {"role": m.role, "content": m.content}
            if m.tool_calls:
                entry["tool_calls"] = [
                    {"function": {"name": tc.name, "arguments": tc.arguments}}
                    for tc in m.tool_calls
                ]
            ollama_msgs.append(entry)

        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": ollama_msgs,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]

        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        msg = data.get("message", {})
        calls: list[ToolCall] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            args, raw_args = _parse_json_args(fn.get("arguments"))
            calls.append(
                ToolCall(
                    id=f"call_{uuid4().hex[:8]}",
                    name=fn.get("name", ""),
                    arguments=args,
                    raw_arguments=raw_args,
                )
            )
        in_tok = int(data.get("prompt_eval_count", 0))
        out_tok = int(data.get("eval_count", 0))
        return ModelResponse(
            content=msg.get("content") or "",
            tool_calls=calls,
            usage=TokenUsage(
                prompt_tokens=in_tok,
                completion_tokens=out_tok,
                total_tokens=in_tok + out_tok,
            ),
            latency_ms=latency_ms,
            finish_reason="stop",
        )
