"""Tests for the live tool-calling loop, provider config, tokenizer fallback, XSS escaping,
RESULTS.md disclosure, and trace scrubbing."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import sentry_sdk
from fastapi.testclient import TestClient

import clauseguard.llm as llm_mod
from clauseguard.agent import ClauseGuardAgent
from clauseguard.cli import run_benchmark, write_results_markdown
from clauseguard.llm import ClauseGuardLLM, count_tokens
from clauseguard.tracing import init_sentry, save_envelopes
from clauseguard.web import DEMO_HTML, app

ENV_KEYS = ("OPENAI_API_KEY", "LLM_API_KEY", "OPENAI_BASE_URL", "LLM_BASE_URL")


@pytest.fixture(autouse=True)
def offline_sentry(monkeypatch):
    for k in ENV_KEYS + ("SENTRY_DSN",):
        monkeypatch.delenv(k, raising=False)
    mode, transport = init_sentry(environment="test", force_reinit=True)
    assert mode == "offline_capture"
    transport.clear()
    yield transport
    transport.clear()


# ---------------------------------------------------------------------------
# Mock OpenAI-compatible server
# ---------------------------------------------------------------------------
class MockModel:
    """Replays a fixed list of assistant messages and records every request."""

    def __init__(self, script: list[dict[str, Any]]):
        self.script = script
        self.requests: list[dict[str, Any]] = []
        self.paths: list[str] = []
        self.auth: list[str | None] = []

    def next_message(self) -> dict[str, Any]:
        i = len(self.requests) - 1
        if i >= len(self.script):
            return {"role": "assistant", "content": "done"}
        return self.script[i]


def _tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


@pytest.fixture
def mock_server():
    servers: list[ThreadingHTTPServer] = []

    def start(model: MockModel) -> str:
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                model.requests.append(body)
                model.paths.append(self.path)
                model.auth.append(self.headers.get("Authorization"))
                msg = model.next_message()
                payload = {
                    "id": f"chatcmpl-mock-{len(model.requests)}",
                    "model": body.get("model", "mock"),
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop",
                        "message": msg,
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                }
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):  # silence
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}/v1"

    yield start
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def _run_live(monkeypatch, mock_server, script, invoice_id, mode="fixed"):
    model = MockModel(script)
    monkeypatch.setenv("OPENAI_BASE_URL", mock_server(model))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    agent = ClauseGuardAgent(mode=mode, provider="openai", model="mock-model", simulate_latency=False)
    res = agent.audit_invoice(invoice_id, include_dispute_followup=True)
    sentry_sdk.flush(timeout=5.0)
    return model, res


def _tool_span_names(transport) -> list[str]:
    spans = transport.drain_spans()
    return [
        s["attributes"]["gen_ai.tool.name"]["value"]
        for s in spans
        if s.get("attributes", {}).get("sentry.op", {}).get("value") == "gen_ai.execute_tool"
    ]


# (a) live loop obeys the model ------------------------------------------------
def test_live_loop_executes_model_tool_calls_and_verdict(monkeypatch, mock_server, offline_sentry):
    # The clean invoice is expected to be APPROVE; the mock model REJECTs it anyway.
    script = [
        {"role": "assistant", "content": None,
         "tool_calls": [_tool_call("call_a1", "fetch_invoice_bundle", {"invoice_id": "INV-2026-0915"})]},
        {"role": "assistant", "content": None,
         "tool_calls": [_tool_call("call_a2", "file_audit_verdict", {
             "invoice_id": "INV-2026-0915", "verdict": "REJECT", "overcharge_usd": 123.45,
             "findings": ["mock model finding"]})]},
        {"role": "assistant", "content": "Verdict: REJECT (mock model decision)."},
        {"role": "assistant", "content": "MOCK DISPUTE MEMO"},
    ]
    model, res = _run_live(monkeypatch, mock_server, script, "INV-2026-0915")

    assert res.agent_loop == "live"
    assert res.executed_tools == ["fetch_invoice_bundle", "file_audit_verdict"]
    assert _tool_span_names(offline_sentry) == ["fetch_invoice_bundle", "file_audit_verdict"]
    assert res.verdict == "REJECT"
    assert res.overcharge_usd == pytest.approx(123.45)
    assert res.verdict_correct is False  # the model was wrong, and the agent reports what the model decided
    assert res.final_response == "Verdict: REJECT (mock model decision)."
    assert res.dispute_memo == "MOCK DISPUTE MEMO"  # Turn 2 text comes from the model
    assert res.findings == [{"detail": "mock model finding"}]

    # 4 model calls: 3 in Turn 1, 1 in Turn 2 (no tools offered in Turn 2).
    assert len(model.requests) == 4
    first = model.requests[0]
    assert {t["function"]["name"] for t in first["tools"]} == {
        "fetch_invoice_bundle", "lookup_contract_terms", "query_payment_ledger",
        "calculate_line_discrepancy", "file_audit_verdict",
    }
    assert "tools" not in model.requests[3]
    # The real tool result was sent back to the model with the matching tool_call_id.
    second_msgs = model.requests[1]["messages"]
    assistant = [m for m in second_msgs if m["role"] == "assistant"][-1]
    assert assistant["tool_calls"][0]["id"] == "call_a1"
    tool_msg = [m for m in second_msgs if m["role"] == "tool"][-1]
    assert tool_msg["tool_call_id"] == "call_a1"
    assert json.loads(tool_msg["content"])["invoice_id"] == "INV-2026-0915"
    assert set(model.auth) == {"Bearer test-key"}


def test_changing_mock_model_changes_tools_and_verdict(monkeypatch, mock_server, offline_sentry):
    # Same invoice as the scripted harness's headline case, but now the model drives everything.
    approve_script = [
        {"role": "assistant", "content": "",
         "tool_calls": [_tool_call("c1", "fetch_invoice_bundle", {"invoice_id": "INV-2026-0841"})]},
        {"role": "assistant", "content": "",
         "tool_calls": [_tool_call("c2", "lookup_contract_terms", {"vendor_ref": "apex-cloud"})]},
        {"role": "assistant", "content": "",
         "tool_calls": [_tool_call("c3", "file_audit_verdict",
                                   {"invoice_id": "INV-2026-0841", "verdict": "APPROVE", "overcharge_usd": 0})]},
        {"role": "assistant", "content": "Verdict: APPROVE."},
    ]
    model_a, res_a = _run_live(monkeypatch, mock_server, approve_script, "INV-2026-0841")
    tools_a = _tool_span_names(offline_sentry)
    offline_sentry.clear()

    reject_script = [
        {"role": "assistant", "content": "",
         "tool_calls": [_tool_call("d1", "fetch_invoice_bundle", {"invoice_id": "INV-2026-0841"})]},
        {"role": "assistant", "content": "",
         "tool_calls": [_tool_call("d2", "lookup_contract_terms", {"vendor_ref": "apex-cloud"}),
                        _tool_call("d3", "query_payment_ledger", {"vendor_id": "apex-cloud"})]},
        {"role": "assistant", "content": "",
         "tool_calls": [_tool_call("d4", "calculate_line_discrepancy", {})]},
        {"role": "assistant", "content": "",
         "tool_calls": [_tool_call("d5", "file_audit_verdict",
                                   {"invoice_id": "INV-2026-0841", "verdict": "REJECT", "overcharge_usd": 3450.0})]},
        {"role": "assistant", "content": "Verdict: REJECT, $3,450.00 overcharge."},
        {"role": "assistant", "content": "Dispute memo from the model."},
    ]
    model_b, res_b = _run_live(monkeypatch, mock_server, reject_script, "INV-2026-0841")
    tools_b = _tool_span_names(offline_sentry)

    assert res_a.executed_tools == ["fetch_invoice_bundle", "lookup_contract_terms", "file_audit_verdict"]
    assert res_b.executed_tools == [
        "fetch_invoice_bundle", "lookup_contract_terms", "query_payment_ledger",
        "calculate_line_discrepancy", "file_audit_verdict",
    ]
    assert tools_a == res_a.executed_tools and tools_b == res_b.executed_tools
    assert (res_a.verdict, res_a.verdict_correct, res_a.dispute_memo) == ("APPROVE", False, None)
    assert (res_b.verdict, res_b.verdict_correct) == ("REJECT", True)
    assert res_b.dispute_memo == "Dispute memo from the model."
    # Parallel tool calls in one turn are both executed and both answered.
    turn4_tools = [m for m in model_b.requests[3]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in turn4_tools] == ["d1", "d2", "d3", "d4"]
    # The discrepancy tool really ran on the fetched data and its result reached the model.
    assert json.loads(turn4_tools[-1]["content"])["discrepancy_usd"] == pytest.approx(3450.0)


def test_live_loop_is_bounded_by_max_steps(monkeypatch, mock_server):
    loop_forever = [{"role": "assistant", "content": "",
                     "tool_calls": [_tool_call(f"x{i}", "fetch_invoice_bundle", {"invoice_id": "INV-2026-0915"})]}
                    for i in range(50)]
    model = MockModel(loop_forever)
    monkeypatch.setenv("OPENAI_BASE_URL", mock_server(model))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    agent = ClauseGuardAgent(mode="fixed", provider="openai", model="m", simulate_latency=False, max_steps=3)
    res = agent.audit_invoice("INV-2026-0915")
    assert len(model.requests) == 3
    assert res.verdict == "NO_VERDICT"
    assert "max_steps=3" in res.final_response


def test_local_provider_stays_scripted_and_deterministic():
    a = ClauseGuardAgent(mode="fixed", provider="local", simulate_latency=False).audit_invoice("INV-2026-0841")
    b = ClauseGuardAgent(mode="fixed", provider="local", simulate_latency=False).audit_invoice("INV-2026-0841")
    assert a.agent_loop == "scripted"
    assert (a.verdict, a.overcharge_usd, a.executed_tools) == (b.verdict, b.overcharge_usd, b.executed_tools)


# (b) OPENAI_BASE_URL honored -------------------------------------------------
def test_openai_base_url_is_honored(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example-openai-compatible.test/v1/")
    assert ClauseGuardLLM(provider="openai").base_url == "https://example-openai-compatible.test/v1"
    monkeypatch.setenv("LLM_BASE_URL", "https://other.test/v1")
    assert ClauseGuardLLM(provider="openai").base_url == "https://example-openai-compatible.test/v1"
    monkeypatch.delenv("OPENAI_BASE_URL")
    assert ClauseGuardLLM(provider="openai").base_url == "https://other.test/v1"
    monkeypatch.delenv("LLM_BASE_URL")
    assert ClauseGuardLLM(provider="openai").base_url == "https://api.openai.com/v1"


# (c) keyless live provider fails loudly ---------------------------------------
def test_keyless_openai_provider_fails_loudly():
    with pytest.raises(ValueError, match="API key"):
        ClauseGuardLLM(provider="openai")
    with pytest.raises(ValueError, match="API key"):
        ClauseGuardAgent(provider="openai")
    with pytest.raises(ValueError, match="Unsupported provider"):
        ClauseGuardLLM(provider="anthropic-typo")


def test_keyless_local_server_is_allowed(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    llm = ClauseGuardLLM(provider="openai")
    assert llm.is_live and llm.api_key is None


def test_cli_keyless_openai_exits_with_clear_error(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    proc = subprocess.run(
        [sys.executable, "-m", "clauseguard.cli", "--provider", "openai", "--mode", "fixed",
         "--traces-dir", str(tmp_path / "t"), "--no-latency"],
        capture_output=True, text=True, env=env, cwd=tmp_path, timeout=60,
    )
    assert proc.returncode == 2
    assert "needs an API key" in proc.stderr
    assert not (tmp_path / "t").exists()


def test_web_keyless_openai_returns_400():
    r = TestClient(app).post("/api/audit", json={"invoice_id": "INV-2026-0841", "provider": "openai"})
    assert r.status_code == 400
    assert "API key" in r.json()["detail"]


# (d) unknown model tokenizes offline ------------------------------------------
def test_unknown_model_tokenizes_without_crashing():
    n = count_tokens("Audit vendor invoice INV-2026-0841 now.", "llama-3.3-70b-versatile")
    assert n > 0


def test_tokenizer_falls_back_to_char_estimate_when_no_bpe_available(monkeypatch):
    def boom(*_a, **_k):
        raise OSError("no network / no cached BPE file")

    monkeypatch.setattr(llm_mod.tiktoken, "encoding_for_model", boom)
    monkeypatch.setattr(llm_mod.tiktoken, "get_encoding", boom)
    monkeypatch.setattr(llm_mod, "_TOKENIZERS", {})
    assert count_tokens("x" * 40, "llama-3.3-70b-versatile") == 10
    res = ClauseGuardAgent(mode="fixed", provider="local", model="llama-3.3-70b-versatile",
                           simulate_latency=False).audit_invoice("INV-2026-0841")
    assert res.verdict == "REJECT"


# (e) HTML escaping in web.py --------------------------------------------------
XSS = "<img src=x onerror=alert(1)>"


def test_web_rejects_html_in_model_name():
    r = TestClient(app).post("/api/audit", json={"invoice_id": "INV-2026-0841", "model": XSS})
    assert r.status_code == 422


def test_web_html_has_no_unescaped_dynamic_inserts():
    js = DEMO_HTML[DEMO_HTML.index("function renderPanel"):]
    for field_expr in ("s.name", "a.conversation_id", "meta", "transcript"):
        assert f"escapeHtml({field_expr})" in js
    assert "+ a.final_response +" not in js and "+ s.name +" not in js


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_render_panel_escapes_every_dynamic_value(tmp_path):
    script = DEMO_HTML[DEMO_HTML.index("<script>") + len("<script>"):DEMO_HTML.index("</" + "script>")]
    data = {
        "sentry_mode": XSS,
        "audit": {
            "verdict": XSS, "verdict_correct": False, "expected_verdict": XSS,
            "conversation_id": XSS, "overcharge_usd": XSS, "final_response": XSS, "dispute_memo": XSS,
        },
        "telemetry": {
            "total_tokens": 1, "total_duration_ms": 2, "tool_error_spans": XSS, "total_spans": XSS,
            "llm_spans": XSS, "tool_spans": XSS,
            "spans": [
                {"name": f"chat {XSS}", "op": "gen_ai.chat", "status": "ok", "duration_ms": 5, "input_tokens": 0,
                 "error_type": XSS},
                {"name": XSS, "op": "gen_ai.execute_tool", "status": "error", "duration_ms": XSS},
            ],
        },
    }
    harness = (
        "const els = {};\n"
        "globalThis.document = { getElementById: id => (els[id] ||= { innerHTML: '', textContent: '', className: '' }) };\n"
        + script
        + "\nrenderPanel('fixed', " + json.dumps(data) + ");\n"
        + "renderPanel('buggy', { detail: " + json.dumps(XSS) + " });\n"
        + "process.stdout.write(JSON.stringify(els));\n"
    )
    f = tmp_path / "render.js"
    f.write_text(harness)
    out = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=30, check=True).stdout
    els = json.loads(out)
    html = els["out-fixed"]["innerHTML"] + els["out-buggy"]["innerHTML"]
    assert "<img" not in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html
    assert "onerror=alert(1)>" not in html
    # Badges use textContent (never parsed as HTML).
    assert XSS in els["badge-fixed"]["textContent"]


# (f) RESULTS.md disclosure ----------------------------------------------------
def test_results_markdown_discloses_simulated_latency(tmp_path):
    report = run_benchmark(traces_dir=tmp_path / "traces", simulate_latency=False)
    out = tmp_path / "RESULTS.md"
    write_results_markdown(report, out)
    md = out.read_text()
    head = md[: md.index("## Aggregate")]
    for phrase in ("simulated", "token-proportional", "fixed 8-42 ms", "--no-latency", "sample run",
                   "tiktoken", "scripted", "llm.py", "tools.py"):
        assert phrase in head, phrase
    assert "Measured" not in md
    assert "Total Agent Latency (ms, simulated sample run)" in md
    assert "_Table note: latency rows are simulated" in md
    assert "Simulated Latency (ms)" in md


# trace hygiene ------------------------------------------------------------------
def test_saved_traces_scrub_local_paths_and_hostname(tmp_path):
    root = str(Path(__file__).resolve().parents[1])
    host = socket.gethostname()
    env = [{"frames": [{"abs_path": f"{root}/src/clauseguard/tools.py"}], "server_name": host,
            "args": [f"{Path.cwd()}/x.py"]}]
    path = save_envelopes(env, tmp_path / "t.json")
    text = path.read_text()
    assert root not in text and str(Path.cwd()) not in text
    assert host not in text
    assert "<project>/src/clauseguard/tools.py" in text
