"""LLM client wrapper with official Sentry SDK 3.x gen_ai.chat span instrumentation.

Supports:
1. provider="openai": live OpenAI-compatible chat completions (OpenAI, Groq, Gemini
   OpenAI-compat, OpenRouter, Ollama). The endpoint comes from OPENAI_BASE_URL or
   LLM_BASE_URL (default https://api.openai.com/v1) and the key from OPENAI_API_KEY or
   LLM_API_KEY. A key is required unless the base URL points at localhost (e.g. Ollama).
   The agent executes the tool calls the model returns (see agent._audit_live).
2. provider="local": deterministic offline engine ($0, no network) used by the scripted
   regression harness. It emits the placeholder turn it is given, counts exact tiktoken
   tokens over the real serialized prompts/tool payloads, and (unless --no-latency)
   sleeps a SIMULATED, token-proportional delay. It is not a model and decides nothing.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any

import httpx
import sentry_sdk
import tiktoken

AGENT_NAME = "ClauseGuard"

_TOKENIZERS: dict[str, Any] = {}
_CHAR_FALLBACK = "chars/4"


def _load_tokenizer(model: str) -> Any:
    """Resolve a tiktoken encoding without ever crashing on unknown models or a missing cache.

    Order: the model's own encoding -> cl100k_base -> o200k_base -> a chars/4 estimate.
    Unknown model names (e.g. "llama-3.3-70b-versatile") and offline machines without a
    cached BPE file therefore still tokenize instead of raising.
    """
    try:
        return tiktoken.encoding_for_model(model)
    except Exception:
        pass
    for name in ("cl100k_base", "o200k_base"):
        try:
            return tiktoken.get_encoding(name)
        except Exception:
            continue
    return _CHAR_FALLBACK


def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """Count BPE tokens with tiktoken, falling back gracefully (see _load_tokenizer)."""
    enc = _TOKENIZERS.get(model)
    if enc is None:
        enc = _load_tokenizer(model)
        _TOKENIZERS[model] = enc
    if enc is _CHAR_FALLBACK:
        return max(1, (len(text) + 3) // 4) if text else 0
    return len(enc.encode(text))


_LOCAL_HOSTS = ("localhost", "127.0.0.1", "0.0.0.0", "::1", "[::1]", "host.docker.internal")


def _is_local_base_url(url: str) -> bool:
    from urllib.parse import urlparse

    host = (urlparse(url).hostname or "").lower()
    return host in _LOCAL_HOSTS or host.endswith(".localhost")


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[dict[str, Any]]
    input_tokens: int
    output_tokens: int
    model: str
    response_id: str
    finish_reason: str
    reasoning: str | None = None


class ClauseGuardLLM:
    """Instrumented LLM client emitting Sentry 3.x gen_ai.chat spans."""

    def __init__(
        self,
        *,
        provider: str = "local",
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        simulate_latency: bool = True,
    ) -> None:
        if provider not in ("local", "openai"):
            raise ValueError(f"Unsupported provider {provider!r}; use 'local' or 'openai'.")
        self.provider = provider
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY")
        self.base_url = (
            base_url
            or os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("LLM_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.simulate_latency = simulate_latency
        if self.is_live and not self.api_key and not _is_local_base_url(self.base_url):
            raise ValueError(
                f"provider={provider!r} needs an API key: set OPENAI_API_KEY (or LLM_API_KEY), "
                "or point OPENAI_BASE_URL / LLM_BASE_URL at a local server such as "
                "http://localhost:11434/v1 (Ollama). Use --provider local for the offline harness."
            )

    @property
    def is_live(self) -> bool:
        """True when a real OpenAI-compatible model is called and drives the agent loop."""
        return self.provider != "local"

    def chat(
        self,
        *,
        system_instructions: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        local_decision: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Execute one LLM turn wrapped in a Sentry 3.x gen_ai.chat span."""
        provider_name = "openai" if self.is_live else "local-simulated"
        otel_input = self._to_otel_messages(messages)

        with sentry_sdk.start_span(
            name=f"chat {self.model}",
            attributes={
                "sentry.op": "gen_ai.chat",
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": provider_name,
                "gen_ai.request.model": self.model,
                "gen_ai.agent.name": AGENT_NAME,
                "gen_ai.pipeline.name": "invoice-compliance-audit",
                "gen_ai.system_instructions": system_instructions,
                "gen_ai.tool.definitions": json.dumps(tools),
                "gen_ai.input.messages": json.dumps(otel_input),
                "gen_ai.request.temperature": 0.0,
            },
        ) as span:
            if self.is_live:
                resp = self._call_openai_compatible(system_instructions, messages, tools)
            else:
                resp = self._call_local_engine(system_instructions, messages, tools, local_decision)

            output_parts: list[dict[str, Any]] = []
            if resp.reasoning:
                output_parts.append({"type": "reasoning", "content": resp.reasoning})
            if resp.content:
                output_parts.append({"type": "text", "content": resp.content})
            for tc in resp.tool_calls:
                output_parts.append({
                    "type": "tool_call",
                    "id": tc["id"],
                    "name": tc["name"],
                    "arguments": json.dumps(tc["arguments"]),
                })

            span.set_attribute("gen_ai.response.model", resp.model)
            span.set_attribute("gen_ai.response.id", resp.response_id)
            span.set_attribute("gen_ai.response.finish_reasons", json.dumps([resp.finish_reason]))
            span.set_attribute(
                "gen_ai.output.messages",
                json.dumps([{"role": "assistant", "parts": output_parts}]),
            )
            span.set_attribute("gen_ai.usage.input_tokens", resp.input_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", resp.output_tokens)
            span.set_attribute("gen_ai.usage.total_tokens", resp.input_tokens + resp.output_tokens)
            return resp

    def _call_openai_compatible(
        self,
        system_instructions: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        openai_messages: list[dict[str, Any]] = [{"role": "system", "content": system_instructions}]
        for m in messages:
            role = m["role"]
            if role == "tool":
                openai_messages.append({
                    "role": "tool",
                    "tool_call_id": m.get("tool_call_id", "call_unknown"),
                    "content": str(m.get("content", "")),
                })
            elif role == "assistant" and m.get("tool_calls"):
                openai_messages.append({
                    "role": "assistant",
                    "content": m.get("content") or None,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {"name": tc["name"], "arguments": json.dumps(tc.get("arguments", {}))},
                        }
                        for tc in m["tool_calls"]
                    ],
                })
            else:
                openai_messages.append({"role": role, "content": str(m.get("content", ""))})

        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                },
            }
            for t in tools
        ]

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": openai_messages,
            "temperature": 0.0,
        }
        if openai_tools:
            payload["tools"] = openai_tools

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        with httpx.Client(timeout=45.0) as client:
            r = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            r.raise_for_status()
            data = r.json()

        choice = data["choices"][0]
        msg = choice["message"]
        tool_calls: list[dict[str, Any]] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            raw_args = fn.get("arguments", "{}")
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except Exception:
                parsed_args = {}
            tool_calls.append({
                "id": tc.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                "name": fn.get("name", ""),
                "arguments": parsed_args,
            })

        usage = data.get("usage") or {}
        content = msg.get("content") or ""
        input_tokens = int(usage.get("prompt_tokens") or 0) or count_tokens(json.dumps(openai_messages), self.model)
        output_tokens = int(usage.get("completion_tokens") or 0) or count_tokens(
            content + json.dumps(tool_calls), self.model
        )
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=data.get("model", self.model),
            response_id=data.get("id", f"chatcmpl-{uuid.uuid4().hex[:10]}"),
            finish_reason=choice.get("finish_reason", "stop"),
        )

    def _call_local_engine(
        self,
        system_instructions: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        local_decision: dict[str, Any] | None,
    ) -> LLMResponse:
        """Deterministic offline LLM turn with exact tiktoken accounting over real payloads."""
        serialized_input = (
            system_instructions
            + "\n"
            + json.dumps(tools)
            + "\n"
            + "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        )
        input_tokens = count_tokens(serialized_input, self.model)

        decision = local_decision or {}
        content = decision.get("content", "")
        reasoning = decision.get("reasoning")
        tool_calls = decision.get("tool_calls", [])
        finish_reason = "tool_calls" if tool_calls else "stop"

        serialized_output = (reasoning or "") + "\n" + content + "\n" + json.dumps(tool_calls)
        output_tokens = max(12, count_tokens(serialized_output, self.model))

        if self.simulate_latency:
            # SIMULATED latency (offline harness only; disable with --no-latency):
            # token-proportional, 35 ms + 0.008 ms/input token + 0.12 ms/output token, capped at 450 ms.
            delay_s = min(0.45, 0.035 + (input_tokens * 0.000008) + (output_tokens * 0.00012))
            time.sleep(delay_s)

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=self.model,
            response_id=f"chatcmpl-local-{uuid.uuid4().hex[:10]}",
            finish_reason=finish_reason,
            reasoning=reasoning,
        )

    @staticmethod
    def _to_otel_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert chat history to Sentry/OTEL {role, parts} format for Conversations."""
        otel: list[dict[str, Any]] = []
        for m in messages:
            role = m.get("role", "user")
            content = str(m.get("content", ""))
            if len(content) > 60000:
                content = content[:60000] + "... [truncated for span transport]"
            if role == "tool":
                otel.append({
                    "role": "tool",
                    "parts": [{
                        "type": "tool_call_response",
                        "id": m.get("tool_call_id", "call_unknown"),
                        "name": m.get("name", "tool"),
                        "result": content,
                    }],
                })
            else:
                parts: list[dict[str, Any]] = []
                if content:
                    parts.append({"type": "text", "content": content})
                for tc in m.get("tool_calls") or []:
                    parts.append({
                        "type": "tool_call",
                        "id": tc.get("id", "call_unknown"),
                        "name": tc.get("name", ""),
                        "arguments": json.dumps(tc.get("arguments", {})),
                    })
                if not parts:
                    parts.append({"type": "text", "content": ""})
                otel.append({"role": role, "parts": parts})
        return otel
