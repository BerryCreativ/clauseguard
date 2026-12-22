"""Unit & integration tests for ClauseGuard and Sentry SDK 3.x Agent Tracing."""

from __future__ import annotations

import pytest
import sentry_sdk
from fastapi.testclient import TestClient

from clauseguard.agent import ClauseGuardAgent
from clauseguard.data import INVOICES
from clauseguard.tools import (
    SchemaValidationError,
    VendorNotFoundError,
    calculate_line_discrepancy,
    normalize_unit,
    parse_currency_amount,
    query_payment_ledger,
)
from clauseguard.tracing import init_sentry, summarize_spans
from clauseguard.web import app


@pytest.fixture(autouse=True)
def setup_offline_sentry():
    mode, transport = init_sentry(environment="test", force_reinit=True)
    assert mode == "offline_capture"
    assert transport is not None
    transport.clear()
    yield transport
    transport.clear()


def test_currency_and_unit_normalizers():
    assert parse_currency_amount("$1,250.00") == 1250.0
    assert parse_currency_amount(210) == 210.0
    assert normalize_unit("hrs") == "hours"
    assert normalize_unit("HR") == "hours"
    with pytest.raises(SchemaValidationError):
        parse_currency_amount("N/A")
    with pytest.raises(SchemaValidationError):
        normalize_unit("widgets")


def test_bug1_unnormalized_vendor_raises_ledger_error(setup_offline_sentry):
    with pytest.raises(VendorNotFoundError):
        query_payment_ledger("Apex Cloud Systems Inc.", mode="buggy", simulate_latency=False)
    sentry_sdk.flush(timeout=5.0)
    spans = setup_offline_sentry.drain_spans()
    tool_spans = [s for s in spans if s.get("attributes", {}).get("sentry.op", {}).get("value") == "gen_ai.execute_tool"]
    assert len(tool_spans) == 1
    assert tool_spans[0]["status"] == "error"
    assert tool_spans[0]["attributes"]["error.type"]["value"] == "VendorNotFoundError"


def test_bug3_silent_fallback_vs_fixed_calculation():
    inv = INVOICES["INV-2026-0841"]
    rates = {
        "cloud_consulting": {"unit": "hours", "max_rate_usd": 185.0},
        "managed_k8s": {"unit": "month", "max_rate_usd": 2400.0},
    }
    buggy = calculate_line_discrepancy(inv["line_items"], rates, [], False, mode="buggy", simulate_latency=False)
    assert buggy["discrepancy_usd"] == 0.0
    assert buggy["note"] == "fallback_zero_on_parse_error"

    fixed = calculate_line_discrepancy(inv["line_items"], rates, [], False, mode="fixed", simulate_latency=False)
    assert fixed["discrepancy_usd"] == 3450.0
    assert len(fixed["findings"]) == 2


def test_buggy_vs_fixed_end_to_end_traces(setup_offline_sentry):
    buggy_agent = ClauseGuardAgent(mode="buggy", provider="local", simulate_latency=False)
    buggy_res = buggy_agent.audit_invoice("INV-2026-0841", include_dispute_followup=True)
    sentry_sdk.flush(timeout=5.0)
    buggy_summary = summarize_spans(
        setup_offline_sentry.drain_spans(),
        mode="buggy",
        invoice_id="INV-2026-0841",
        conversation_id=buggy_res.conversation_id,
    )

    assert buggy_res.verdict == "APPROVE"  # Bug 3 causes false approval!
    assert buggy_res.verdict_correct is False
    assert buggy_res.ledger_retries == 5
    assert buggy_summary.tool_error_spans == 5

    setup_offline_sentry.clear()

    fixed_agent = ClauseGuardAgent(mode="fixed", provider="local", simulate_latency=False)
    fixed_res = fixed_agent.audit_invoice("INV-2026-0841", include_dispute_followup=True)
    sentry_sdk.flush(timeout=5.0)
    fixed_spans = setup_offline_sentry.drain_spans()
    fixed_summary = summarize_spans(
        fixed_spans,
        mode="fixed",
        invoice_id="INV-2026-0841",
        conversation_id=fixed_res.conversation_id,
    )

    assert fixed_res.verdict == "REJECT"
    assert fixed_res.overcharge_usd == 3450.0
    assert fixed_res.verdict_correct is True
    assert fixed_res.dispute_memo is not None
    assert fixed_summary.tool_error_spans == 0
    assert fixed_summary.agent_spans == 2  # Turn 1 + Turn 2 grouped in same Conversation!
    assert fixed_summary.input_tokens < buggy_summary.input_tokens * 0.25

    # Verify every span carries the same gen_ai.conversation.id
    conv_ids = {s["conversation_id"] for s in fixed_summary.spans}
    assert conv_ids == {fixed_res.conversation_id}


@pytest.mark.parametrize("invoice_id", list(INVOICES.keys()))
def test_fixed_agent_passes_all_benchmark_invoices(invoice_id):
    agent = ClauseGuardAgent(mode="fixed", provider="local", simulate_latency=False)
    res = agent.audit_invoice(invoice_id, include_dispute_followup=True)
    assert res.verdict_correct is True
    assert res.ledger_retries == 0


def test_web_demo_api():
    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 200
    assert "ClauseGuard" in r.text

    r_inv = client.get("/api/invoices")
    assert r_inv.status_code == 200
    assert len(r_inv.json()["invoices"]) == 3

    r_audit = client.post("/api/audit", json={"invoice_id": "INV-2026-0892", "mode": "fixed"})
    assert r_audit.status_code == 200
    body = r_audit.json()
    assert body["audit"]["verdict"] == "REJECT"
    assert body["audit"]["overcharge_usd"] == 2270.0
    assert body["telemetry"]["tool_error_spans"] == 0
