"""Official Sentry SDK 3.x Agent Tracing setup, offline envelope capture, and span analytics."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sentry_sdk
import sentry_sdk.ai
from sentry_sdk.integrations.stdlib import StdlibIntegration
from sentry_sdk.transport import Transport

# Reference gpt-4o-mini list pricing ($/1M tokens) for transparent cost estimation
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "gemini-2.5-flash": (0.15, 0.60),
}


PUBLIC_SERVER_NAME = "clauseguard-host"


class LocalCaptureTransport(Transport):
    """Real Sentry SDK Transport subclass that captures outgoing Sentry 3.x envelopes locally."""

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        super().__init__(options)
        self.envelopes: list[dict[str, Any]] = []

    def capture_envelope(self, envelope: Any) -> None:
        items: list[dict[str, Any]] = []
        for item in envelope.items:
            raw = item.get_bytes()
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                payload = raw.decode("utf-8", errors="replace")
            items.append({
                "type": item.type,
                "headers": dict(item.headers),
                "payload": payload,
            })
        self.envelopes.append({
            "captured_at": time.time(),
            "headers": dict(envelope.headers),
            "items": items,
        })

    def drain_spans(self) -> list[dict[str, Any]]:
        """Extract all Sentry 3.x span objects from captured envelopes."""
        spans: list[dict[str, Any]] = []
        for env in self.envelopes:
            for item in env["items"]:
                if item["type"] == "span" and isinstance(item["payload"], dict):
                    spans.extend(item["payload"].get("items", []))
        return spans

    def clear(self) -> None:
        self.envelopes.clear()


class TeeCaptureTransport(LocalCaptureTransport):
    """Live-mode transport: forwards every envelope to Sentry and keeps a local copy for the demo UI."""

    def __init__(self, upstream: Transport, options: dict[str, Any] | None = None) -> None:
        super().__init__(options)
        self.upstream = upstream

    def capture_envelope(self, envelope: Any) -> None:
        super().capture_envelope(envelope)
        self.upstream.capture_envelope(envelope)

    def flush(self, timeout: float, callback: Any = None) -> None:
        self.upstream.flush(timeout, callback)

    def kill(self) -> None:
        self.upstream.kill()


_CAPTURE_TRANSPORT: LocalCaptureTransport | None = None
_SENTRY_INITIALIZED = False
_SENTRY_MODE = "offline"


def init_sentry(
    *,
    dsn: str | None = None,
    environment: str = "development",
    release: str = "clauseguard@0.1.0",
    force_reinit: bool = False,
) -> tuple[str, LocalCaptureTransport | None]:
    """Initialize official Sentry SDK 3.x for AI Agent Tracing.

    If SENTRY_DSN is provided (param or env var), sends real traces directly to Sentry.
    Otherwise uses LocalCaptureTransport to capture exact Sentry 3.x envelopes locally.
    """
    global _CAPTURE_TRANSPORT, _SENTRY_INITIALIZED, _SENTRY_MODE

    if _SENTRY_INITIALIZED and not force_reinit:
        return _SENTRY_MODE, _CAPTURE_TRANSPORT

    resolved_dsn = dsn or os.environ.get("SENTRY_DSN", "").strip()
    if resolved_dsn:
        _SENTRY_MODE = "live"
        sentry_sdk.init(
            dsn=resolved_dsn,
            traces_sample_rate=1.0,
            # Don't trace the SDK's own envelope POSTs to the ingest endpoint (http.client spans).
            disabled_integrations=[StdlibIntegration()],
            environment=environment,
            release=release,
            # Never report the machine's real hostname.
            server_name=PUBLIC_SERVER_NAME,
            data_collection={
                "gen_ai": {"inputs": True, "outputs": True},
            },
        )
        # Keep a local copy of the streamed spans so the demo UI can render the
        # waterfall while the same envelopes are still sent to Sentry.
        client = sentry_sdk.get_client()
        upstream = client.transport
        if upstream is not None:
            _CAPTURE_TRANSPORT = TeeCaptureTransport(upstream)
            client.transport = _CAPTURE_TRANSPORT
        else:
            _CAPTURE_TRANSPORT = LocalCaptureTransport()
    else:
        _CAPTURE_TRANSPORT = LocalCaptureTransport()
        _SENTRY_MODE = "offline_capture"
        sentry_sdk.init(
            dsn="https://local-capture@offline.ingest.sentry.io/0",
            traces_sample_rate=1.0,
            # Don't trace the SDK's own envelope POSTs to the ingest endpoint (http.client spans).
            disabled_integrations=[StdlibIntegration()],
            environment=environment,
            release=release,
            # Never report the machine's real hostname.
            server_name=PUBLIC_SERVER_NAME,
            transport=_CAPTURE_TRANSPORT,
            data_collection={
                "gen_ai": {"inputs": True, "outputs": True},
            },
        )

    _SENTRY_INITIALIZED = True
    return _SENTRY_MODE, _CAPTURE_TRANSPORT


def get_capture_transport() -> LocalCaptureTransport | None:
    return _CAPTURE_TRANSPORT


def _attr_val(attrs: dict[str, Any], key: str, default: Any = None) -> Any:
    entry = attrs.get(key)
    if isinstance(entry, dict) and "value" in entry:
        return entry["value"]
    return entry if entry is not None else default


@dataclass
class TraceSummary:
    """Measured telemetry summary extracted directly from Sentry 3.x span envelopes."""

    mode: str
    invoice_id: str
    conversation_id: str
    total_spans: int = 0
    agent_spans: int = 0
    llm_spans: int = 0
    tool_spans: int = 0
    error_spans: int = 0
    tool_error_spans: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    total_duration_ms: float = 0.0
    llm_duration_ms: float = 0.0
    tool_duration_ms: float = 0.0
    model: str = "gpt-4o-mini"
    spans: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "invoice_id": self.invoice_id,
            "conversation_id": self.conversation_id,
            "total_spans": self.total_spans,
            "agent_spans": self.agent_spans,
            "llm_spans": self.llm_spans,
            "tool_spans": self.tool_spans,
            "error_spans": self.error_spans,
            "tool_error_spans": self.tool_error_spans,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "total_duration_ms": round(self.total_duration_ms, 2),
            "llm_duration_ms": round(self.llm_duration_ms, 2),
            "tool_duration_ms": round(self.tool_duration_ms, 2),
            "model": self.model,
            "spans": self.spans,
        }


def summarize_spans(
    spans: list[dict[str, Any]],
    *,
    mode: str,
    invoice_id: str,
    conversation_id: str,
    model: str = "gpt-4o-mini",
) -> TraceSummary:
    """Compute exact latency, span counts, errors, token usage, and cost from Sentry spans."""
    summary = TraceSummary(
        mode=mode,
        invoice_id=invoice_id,
        conversation_id=conversation_id,
        model=model,
    )
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.15, 0.60))

    sorted_spans = sorted(spans, key=lambda s: s.get("start_timestamp", 0.0))
    summary.total_spans = len(sorted_spans)

    for sp in sorted_spans:
        attrs = sp.get("attributes", {})
        op = _attr_val(attrs, "sentry.op", "")
        status = sp.get("status", "ok")
        start_ts = float(sp.get("start_timestamp", 0.0))
        end_ts = float(sp.get("end_timestamp", start_ts))
        dur_ms = max(0.0, (end_ts - start_ts) * 1000.0)

        is_err = status == "error" or bool(_attr_val(attrs, "error.type"))
        if is_err:
            summary.error_spans += 1

        if op == "gen_ai.invoke_agent":
            summary.agent_spans += 1
            summary.total_duration_ms += dur_ms
        elif op == "gen_ai.chat":
            summary.llm_spans += 1
            summary.llm_duration_ms += dur_ms
            in_tok = int(_attr_val(attrs, "gen_ai.usage.input_tokens", 0) or 0)
            out_tok = int(_attr_val(attrs, "gen_ai.usage.output_tokens", 0) or 0)
            summary.input_tokens += in_tok
            summary.output_tokens += out_tok
            summary.total_tokens += in_tok + out_tok
        elif op == "gen_ai.execute_tool":
            summary.tool_spans += 1
            summary.tool_duration_ms += dur_ms
            if is_err:
                summary.tool_error_spans += 1

        summary.spans.append({
            "span_id": sp.get("span_id", ""),
            "parent_span_id": sp.get("parent_span_id", ""),
            "trace_id": sp.get("trace_id", ""),
            "name": sp.get("name", ""),
            "op": op,
            "status": status,
            "error_type": _attr_val(attrs, "error.type"),
            "duration_ms": round(dur_ms, 2),
            "conversation_id": _attr_val(attrs, "gen_ai.conversation.id"),
            "input_tokens": _attr_val(attrs, "gen_ai.usage.input_tokens"),
            "output_tokens": _attr_val(attrs, "gen_ai.usage.output_tokens"),
            "tool_name": _attr_val(attrs, "gen_ai.tool.name"),
            "tool_result_bytes": len(str(_attr_val(attrs, "gen_ai.tool.call.result", "") or "")),
            "start_timestamp": start_ts,
            "end_timestamp": end_ts,
        })

    summary.estimated_cost_usd = (
        (summary.input_tokens / 1_000_000.0) * in_rate
        + (summary.output_tokens / 1_000_000.0) * out_rate
    )
    return summary


def _scrub_targets() -> list[tuple[str, str]]:
    """Absolute local paths and the hostname that must never land in saved trace files."""
    import socket

    targets: list[tuple[str, str]] = []
    project_root = str(Path(__file__).resolve().parents[2])
    for path, repl in (
        (project_root, "<project>"),
        (str(Path.cwd().resolve()), "<project>"),
        (str(Path(sys.prefix).resolve()), "<venv>"),
        (str(Path.home()), "<home>"),
    ):
        if path and path not in ("/", ".") and (path, repl) not in targets:
            targets.append((path, repl))
    try:
        host = socket.gethostname()
    except Exception:
        host = ""
    if host:
        targets.append((host, PUBLIC_SERVER_NAME))
    # Longest first so nested paths are replaced before their parents.
    return sorted(targets, key=lambda t: len(t[0]), reverse=True)


def scrub_local_details(value: Any, targets: list[tuple[str, str]] | None = None) -> Any:
    """Recursively replace absolute local paths and the hostname in a JSON-like structure."""
    targets = _scrub_targets() if targets is None else targets
    if isinstance(value, str):
        for needle, repl in targets:
            if needle in value:
                value = value.replace(needle, repl)
        return value
    if isinstance(value, list):
        return [scrub_local_details(v, targets) for v in value]
    if isinstance(value, dict):
        return {scrub_local_details(k, targets): scrub_local_details(v, targets) for k, v in value.items()}
    return value


def save_envelopes(envelopes: list[dict[str, Any]], output_path: Path) -> Path:
    """Write captured envelopes locally (traces/ is gitignored) with local paths/hostname scrubbed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(scrub_local_details(envelopes), indent=2), encoding="utf-8")
    return output_path
