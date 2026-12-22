"""Lightweight FastAPI interactive demo UI for ClauseGuard & Sentry Agent Tracing."""

from __future__ import annotations

from typing import Any

import sentry_sdk
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from clauseguard.agent import ClauseGuardAgent
from clauseguard.data import INVOICES
from clauseguard.tracing import init_sentry, summarize_spans

app = FastAPI(
    title="ClauseGuard — Sentry Agent Tracing Demo",
    version="0.1.0",
)


class AuditRequest(BaseModel):
    invoice_id: str = "INV-2026-0841"
    mode: str = "fixed"
    provider: str = "local"
    # Model ids are plain identifiers (e.g. gpt-4o-mini, llama-3.3-70b-versatile, qwen2.5:7b).
    # Anything else (HTML, quotes, spaces) is rejected; the UI also escapes every value it renders.
    model: str = Field(default="gpt-4o-mini", min_length=1, max_length=100, pattern=r"^[A-Za-z0-9._:/@+-]+$")
    include_dispute_followup: bool = True


@app.get("/api/invoices")
def list_invoices() -> dict[str, Any]:
    return {
        "invoices": [
            {
                "invoice_id": inv["invoice_id"],
                "vendor": inv["vendor_display_name"],
                "total_billed_usd": inv["total_billed_usd"],
                "expected_verdict": inv["expected_verdict"],
                "expected_overcharge_usd": inv["expected_overcharge_usd"],
            }
            for inv in INVOICES.values()
        ]
    }


@app.post("/api/audit")
def run_audit(req: AuditRequest) -> dict[str, Any]:
    if req.invoice_id not in INVOICES:
        raise HTTPException(status_code=404, detail=f"Unknown invoice_id: {req.invoice_id}")
    if req.mode not in ("buggy", "fixed"):
        raise HTTPException(status_code=400, detail="mode must be 'buggy' or 'fixed'")
    if req.provider not in ("local", "openai"):
        raise HTTPException(status_code=400, detail="provider must be 'local' or 'openai'")

    try:
        agent = ClauseGuardAgent(
            mode=req.mode,
            provider=req.provider,
            model=req.model,
            simulate_latency=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    sentry_mode, transport = init_sentry(environment="demo-ui")
    if transport is not None:
        transport.clear()

    audit = agent.audit_invoice(
        req.invoice_id,
        include_dispute_followup=req.include_dispute_followup,
    )
    sentry_sdk.flush(timeout=5.0)

    spans = transport.drain_spans() if transport is not None else []
    telemetry = summarize_spans(
        spans,
        mode=req.mode,
        invoice_id=req.invoice_id,
        conversation_id=audit.conversation_id,
        model=req.model,
    )
    return {
        "sentry_mode": sentry_mode,
        "audit": audit.to_dict(),
        "telemetry": telemetry.to_dict(),
    }


DEMO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ClauseGuard — Sentry Agent Tracing Demo</title>
  <style>
    :root { --bg: #0f1117; --card: #171a23; --border: #262b38; --text: #e6e8f0; --muted: #939bb0; --accent: #7c5cff; --green: #22c55e; --red: #ef4444; --amber: #f59e0b; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); padding: 24px; }
    .wrap { max-width: 1120px; margin: 0 auto; }
    h1 { margin: 0 0 6px; font-size: 26px; }
    .sub { color: var(--muted); margin: 0 0 20px; }
    .controls { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; background: var(--card); border: 1px solid var(--border); padding: 14px 16px; border-radius: 10px; margin-bottom: 20px; }
    select, button { background: #1f2430; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 9px 14px; font-size: 14px; cursor: pointer; }
    button.primary { background: var(--accent); border-color: var(--accent); font-weight: 600; }
    button.danger { background: #3b1d24; border-color: #6b2634; color: #fca5a5; }
    button.success { background: #173524; border-color: #245c3c; color: #86efac; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr)); gap: 18px; }
    .panel { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
    .panel h2 { position: static; margin: -16px -16px 12px; padding: 16px 16px 12px; font-size: 17px; display: flex; justify-content: space-between; align-items: center; gap: 10px; background: var(--card); border-radius: 10px 10px 0 0; }
    .panel h2 .badge { white-space: nowrap; }
    .badge { font-size: 12px; padding: 3px 9px; border-radius: 999px; font-weight: 600; }
    .badge.ok { background: #143624; color: var(--green); }
    .badge.err { background: #3c171b; color: var(--red); }
    .metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 14px; }
    .m { background: #11141c; border: 1px solid var(--border); border-radius: 8px; padding: 10px; }
    .m .k { font-size: 11px; color: var(--muted); text-transform: uppercase; }
    .m .v { font-size: 17px; font-weight: 700; margin-top: 4px; }
    .waterfall { display: flex; flex-direction: column; gap: 6px; max-height: 360px; overflow-y: auto; }
    .span { display: grid; grid-template-columns: minmax(150px, 195px) minmax(40px, 1fr) minmax(132px, max-content); gap: 8px; align-items: center; font-size: 12px; background: #11141c; padding: 6px 8px; border-radius: 6px; border-left: 3px solid var(--accent); }
    .span.err { border-left-color: var(--red); background: #231418; }
    .span.tool { border-left-color: var(--amber); }
    .span.agent { border-left-color: var(--green); }
    .span > div:first-child { overflow-wrap: anywhere; }
    .span-meta { text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
    .span-meta .sub-meta { color: #939bb0; }
    .runinfo .sentry-status { white-space: nowrap; }
    .runinfo { font-size: 12px; color: var(--muted); margin-bottom: 8px; line-height: 1.6; }
    .sentry-pill { display: inline-block; padding: 1px 8px; border-radius: 999px; font-weight: 600; font-size: 11px; }
    .sentry-pill.live { background: #143624; color: var(--green); }
    .sentry-pill.offline { background: #2a2416; color: var(--amber); }
    .bar-bg { background: #1d2230; height: 10px; border-radius: 999px; overflow: hidden; }
    .bar { height: 100%; background: var(--accent); }
    .span.err .bar { background: var(--red); }
    .span.tool .bar { background: var(--amber); }
    .span.agent .bar { background: var(--green); }
    pre { background: #11141c; border: 1px solid var(--border); padding: 10px; border-radius: 8px; white-space: pre-wrap; font-size: 12px; color: #cbd5e1; margin-top: 12px; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>ClauseGuard — Sentry Agent Tracing Explorer</h1>
    <p class="sub">Vendor Invoice &amp; MSA Compliance Audit Agent &middot; Official <code>sentry-sdk 3.x</code> (<code>gen_ai.invoke_agent</code>, <code>gen_ai.chat</code>, <code>gen_ai.execute_tool</code>, Conversations)</p>
    <div class="controls">
      <label>Invoice:
        <select id="invoice">
          <option value="INV-2026-0841">INV-2026-0841 — Apex Cloud Systems ($3,450 overcharge)</option>
          <option value="INV-2026-0892">INV-2026-0892 — Meridian Freight ($2,270 dup + surcharge)</option>
          <option value="INV-2026-0915">INV-2026-0915 — Northstar Security (Clean / Approve)</option>
        </select>
      </label>
      <button class="primary" onclick="compareBoth()">Run Side-by-Side (Buggy vs Fixed)</button>
      <button class="danger" onclick="runOne('buggy')">Run Buggy Only</button>
      <button class="success" onclick="runOne('fixed')">Run Fixed Only</button>
    </div>
    <div class="grid">
      <div class="panel" id="panel-buggy"><h2>Buggy Agent (v1) <span class="badge err" id="badge-buggy">Idle</span></h2><div id="out-buggy">Click a run button above to inspect live Sentry spans.</div></div>
      <div class="panel" id="panel-fixed"><h2>Fixed Agent (v2) <span class="badge ok" id="badge-fixed">Idle</span></h2><div id="out-fixed">Click a run button above to inspect live Sentry spans.</div></div>
    </div>
  </div>
  <script>
    async function runOne(mode) {
      const invoice_id = document.getElementById('invoice').value;
      const out = document.getElementById('out-' + mode);
      const badge = document.getElementById('badge-' + mode);
      badge.textContent = 'Running...';
      out.innerHTML = '<p style="color:#939bb0">Executing agent and capturing Sentry 3.x spans...</p>';
      const res = await fetch('/api/audit', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ invoice_id, mode, include_dispute_followup: true })
      });
      const data = await res.json();
      renderPanel(mode, data);
    }
    async function compareBoth() {
      // Clear both panels first so a previous invoice's result never sits beside a new run.
      for (const m of ['buggy', 'fixed']) {
        document.getElementById('out-' + m).innerHTML = '<p style="color:#939bb0">Executing agent and capturing Sentry 3.x spans...</p>';
        const bd = document.getElementById('badge-' + m);
        bd.className = 'badge ' + (m === 'buggy' ? 'err' : 'ok');
        bd.textContent = 'Running...';
      }
      await runOne('buggy');
      await runOne('fixed');
    }
    // Escape EVERY dynamic value before it touches innerHTML (span names carry the model id,
    // tool results and model text are untrusted).
    function escapeHtml(v) {
      return String(v === null || v === undefined ? '' : v).replace(/[&<>"'\x60]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;', '\x60': '&#96;' }[c]));
    }
    function num(v, digits) {
      const n = Number(v);
      if (!Number.isFinite(n)) return '0';
      return digits === undefined ? n.toLocaleString() : n.toFixed(digits);
    }
    function sentryLabel(mode) {
      // Only ever shows a fixed status word; the DSN itself is never sent to the browser.
      return mode === 'live'
        ? 'Sentry: <span class="sentry-pill live">live</span>'
        : 'Sentry: <span class="sentry-pill offline">offline capture</span>';
    }
    function renderPanel(mode, data) {
      const badge = document.getElementById('badge-' + mode);
      const out = document.getElementById('out-' + mode);
      if (!data || !data.audit || !data.telemetry) {
        badge.className = 'badge err';
        badge.textContent = 'Error';
        const detail = data && data.detail !== undefined ? (typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)) : 'Request failed';
        out.innerHTML = '<pre>' + escapeHtml(detail) + '</pre>';
        return;
      }
      const a = data.audit, t = data.telemetry;
      badge.className = 'badge ' + (a.verdict_correct ? 'ok' : 'err');
      badge.textContent = a.verdict + (a.verdict_correct ? ' (CORRECT)' : ' (WRONG — expected ' + a.expected_verdict + ')');
      const spans = Array.isArray(t.spans) ? t.spans : [];
      const maxDur = Math.max(1, ...spans.map(s => Number(s.duration_ms) || 0));
      const wf = spans.map(s => {
        const cls = s.status === 'error' ? 'err' : (s.op === 'gen_ai.execute_tool' ? 'tool' : (s.op === 'gen_ai.invoke_agent' ? 'agent' : ''));
        const pct = Math.max(4, Math.round(((Number(s.duration_ms) || 0) / maxDur) * 100));
        const meta = s.input_tokens ? (num(s.input_tokens) + ' in') : (s.error_type || (s.tool_result_bytes ? s.tool_result_bytes + 'B' : ''));
        return '<div class="span ' + cls + '"><div title="' + escapeHtml(s.name) + '">' + escapeHtml(s.name) + '</div><div class="bar-bg"><div class="bar" style="width:' + pct + '%"></div></div><div class="span-meta">' + num(s.duration_ms, 0) + 'ms' + (meta ? '<br><span class="sub-meta">' + escapeHtml(meta) + '</span>' : '') + '</div></div>';
      }).join('');
      const transcript = String(a.final_response || '') + (a.dispute_memo ? '\\n\\n--- Turn 2 (Same Conversation) ---\\n' + a.dispute_memo : '');
      out.innerHTML =
        '<div class="metrics">' +
          '<div class="m"><div class="k">Total Tokens</div><div class="v">' + num(t.total_tokens) + '</div></div>' +
          '<div class="m"><div class="k">Latency</div><div class="v">' + num(t.total_duration_ms, 0) + ' ms</div></div>' +
          '<div class="m"><div class="k">Tool Errors</div><div class="v">' + num(t.tool_error_spans) + '</div></div>' +
          '<div class="m"><div class="k">Overcharge</div><div class="v">$' + num(a.overcharge_usd) + '</div></div>' +
        '</div>' +
        '<div class="runinfo">Conversation ID: <code>' + escapeHtml(a.conversation_id) + '</code> &middot; Spans: ' + num(t.total_spans) + ' (' + num(t.llm_spans) + ' chat, ' + num(t.tool_spans) + ' tool) &middot; <span class="sentry-status">' + sentryLabel(data.sentry_mode) + '</span></div>' +
        '<div class="waterfall">' + wf + '</div>' +
        '<pre>' + escapeHtml(transcript) + '</pre>';
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return DEMO_HTML
