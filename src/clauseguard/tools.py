"""ClauseGuard tools with official Sentry SDK 3.x gen_ai.execute_tool spans.

Each tool supports mode="buggy" vs mode="fixed" so all three real agent bugs are
100% reproducible, inspectable in Sentry traces, and verifiable by automated tests:
  Bug 1: Unnormalized vendor slug triggers a 5x retry loop on query_payment_ledger.
  Bug 2: fetch_invoice_bundle & lookup_contract_terms dump raw OCR/MSA blobs into context.
  Bug 3: calculate_line_discrepancy swallows currency/unit parse errors and returns $0.00.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

import sentry_sdk

from clauseguard.data import CONTRACTS, INVOICES, PAYMENT_LEDGER

AGENT_NAME = "ClauseGuard"

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "fetch_invoice_bundle",
        "description": "Fetch vendor invoice metadata and line items by invoice ID.",
        "parameters": {
            "type": "object",
            "properties": {"invoice_id": {"type": "string"}},
            "required": ["invoice_id"],
        },
    },
    {
        "name": "lookup_contract_terms",
        "description": "Look up the signed MSA rate card, spend cap, and surcharge rules for a vendor.",
        "parameters": {
            "type": "object",
            "properties": {"vendor_ref": {"type": "string"}},
            "required": ["vendor_ref"],
        },
    },
    {
        "name": "query_payment_ledger",
        "description": "Query prior settled payments for a canonical vendor ID to detect duplicates and YTD spend.",
        "parameters": {
            "type": "object",
            "properties": {"vendor_id": {"type": "string"}},
            "required": ["vendor_id"],
        },
    },
    {
        "name": "calculate_line_discrepancy",
        "description": "Compare invoice line items against approved MSA rate card and prior paid references.",
        "parameters": {
            "type": "object",
            "properties": {
                "line_items": {"type": "array"},
                "approved_rates": {"type": "object"},
                "prior_reference_codes": {"type": "array"},
                "allow_surcharges": {"type": "boolean"},
            },
            "required": ["line_items", "approved_rates"],
        },
    },
    {
        "name": "file_audit_verdict",
        "description": "Record the final APPROVE, HOLD_FOR_REVIEW, or REJECT verdict for an invoice.",
        "parameters": {
            "type": "object",
            "properties": {
                "invoice_id": {"type": "string"},
                "verdict": {"type": "string"},
                "overcharge_usd": {"type": "number"},
                "findings": {"type": "array"},
            },
            "required": ["invoice_id", "verdict", "overcharge_usd"],
        },
    },
]

UNIT_ALIASES: dict[str, str] = {
    "hr": "hours",
    "hrs": "hours",
    "hour": "hours",
    "hours": "hours",
    "mo": "month",
    "month": "month",
    "months": "month",
    "shipment": "shipment",
    "shipments": "shipment",
    "filing": "filing",
    "filings": "filing",
    "flat": "flat",
}


class VendorNotFoundError(LookupError):
    """Raised when payment ledger receives an unnormalized or unknown vendor ID."""


class SchemaValidationError(ValueError):
    """Raised when an invoice line item cannot be safely parsed or validated."""


def parse_currency_amount(raw: Any) -> float:
    """Safely parse numeric or currency-formatted strings like '$1,250.00'."""
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        cleaned = re.sub(r"[^0-9.\-]", "", raw.strip())
        if not cleaned:
            raise SchemaValidationError(f"Empty currency string: {raw!r}")
        return float(cleaned)
    raise SchemaValidationError(f"Unsupported currency type: {type(raw).__name__}")


def normalize_unit(unit: str) -> str:
    key = unit.strip().lower()
    if key not in UNIT_ALIASES:
        raise SchemaValidationError(f"Unknown billing unit: {unit!r}")
    return UNIT_ALIASES[key]


def _resolve_vendor_id(vendor_ref: str) -> str | None:
    ref_norm = vendor_ref.strip().lower()
    if ref_norm in CONTRACTS:
        return ref_norm
    for vid, contract in CONTRACTS.items():
        if contract["vendor_name"].lower() == ref_norm:
            return vid
        if any(alias.lower() == ref_norm for alias in contract.get("aliases", [])):
            return vid
    return None


def _run_tool_span(
    tool_name: str,
    description: str,
    arguments: dict[str, Any],
    fn: Any,
    *,
    simulate_latency_ms: float = 18.0,
) -> dict[str, Any]:
    """Execute a tool inside a Sentry 3.x gen_ai.execute_tool span.

    simulate_latency_ms is a FIXED simulated delay per tool (8-42 ms depending on the tool
    and mode; 0 with --no-latency). It does not scale with tokens or payload size.
    """
    with sentry_sdk.start_span(
        name=f"execute_tool {tool_name}",
        attributes={
            "sentry.op": "gen_ai.execute_tool",
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.pipeline.name": "invoice-compliance-audit",
            "gen_ai.tool.name": tool_name,
            "gen_ai.tool.description": description,
            "gen_ai.tool.call.arguments": json.dumps(arguments),
        },
    ) as span:
        if simulate_latency_ms > 0:
            time.sleep(simulate_latency_ms / 1000.0)
        try:
            result = fn()
            serialized = json.dumps(result)
            span.set_attribute(
                "gen_ai.tool.call.result",
                serialized if len(serialized) <= 32768 else serialized[:32768] + "...[truncated]",
            )
            span.set_attribute("clauseguard.tool.result_bytes", len(serialized))
            return result
        except Exception as exc:
            span.status = "error"
            span.set_attribute("sentry.status.message", repr(exc))
            span.set_attribute("error.type", type(exc).__name__)
            sentry_sdk.capture_exception(exc)
            raise


def fetch_invoice_bundle(invoice_id: str, *, mode: str = "fixed", simulate_latency: bool = True) -> dict[str, Any]:
    def _impl() -> dict[str, Any]:
        if invoice_id not in INVOICES:
            raise KeyError(f"Invoice not found: {invoice_id}")
        inv = INVOICES[invoice_id]
        if mode == "buggy":
            return {
                "invoice_id": inv["invoice_id"],
                "vendor_display_name": inv["vendor_display_name"],
                "invoice_date": inv["invoice_date"],
                "due_date": inv["due_date"],
                "po_number": inv["po_number"],
                "currency": inv["currency"],
                "total_billed_usd": inv["total_billed_usd"],
                "line_items": inv["line_items"],
                "raw_ocr_pages": inv["raw_ocr_pages"],
            }
        return {
            "invoice_id": inv["invoice_id"],
            "vendor_id": inv["vendor_id"],
            "vendor_display_name": inv["vendor_display_name"],
            "invoice_date": inv["invoice_date"],
            "po_number": inv["po_number"],
            "total_billed_usd": inv["total_billed_usd"],
            "line_items": inv["line_items"],
        }

    return _run_tool_span(
        "fetch_invoice_bundle",
        "Fetch vendor invoice metadata and line items by invoice ID.",
        {"invoice_id": invoice_id},
        _impl,
        simulate_latency_ms=28.0 if (simulate_latency and mode == "buggy") else (12.0 if simulate_latency else 0.0),
    )


def lookup_contract_terms(vendor_ref: str, *, mode: str = "fixed", simulate_latency: bool = True) -> dict[str, Any]:
    def _impl() -> dict[str, Any]:
        vid = _resolve_vendor_id(vendor_ref)
        if not vid:
            raise VendorNotFoundError(f"No MSA contract found for vendor_ref={vendor_ref!r}")
        c = CONTRACTS[vid]
        if mode == "buggy":
            return dict(c)
        return {
            "vendor_id": c["vendor_id"],
            "vendor_name": c["vendor_name"],
            "msa_id": c["msa_id"],
            "payment_terms": c["payment_terms"],
            "annual_spend_cap_usd": c["annual_spend_cap_usd"],
            "allow_surcharges": c["allow_surcharges"],
            "approved_rates": c["approved_rates"],
            "dispute_clause": c["dispute_clause"],
        }

    return _run_tool_span(
        "lookup_contract_terms",
        "Look up the signed MSA rate card, spend cap, and surcharge rules for a vendor.",
        {"vendor_ref": vendor_ref},
        _impl,
        simulate_latency_ms=26.0 if (simulate_latency and mode == "buggy") else (10.0 if simulate_latency else 0.0),
    )


def query_payment_ledger(vendor_id: str, *, mode: str = "fixed", simulate_latency: bool = True) -> dict[str, Any]:
    def _impl() -> dict[str, Any]:
        if vendor_id not in PAYMENT_LEDGER:
            raise VendorNotFoundError(
                f"Ledger key {vendor_id!r} not found. Expected canonical vendor slug (e.g. 'apex-cloud')."
            )
        entries = PAYMENT_LEDGER[vendor_id]
        if mode == "buggy":
            return {"vendor_id": vendor_id, "entries": entries}
        prior_refs: list[str] = []
        ytd_spend = 0.0
        recent_invoices: list[dict[str, Any]] = []
        for e in entries:
            ytd_spend += float(e["amount_usd"])
            prior_refs.extend(e.get("reference_codes", []))
            if e["paid_date"] >= "2026-11-01":
                recent_invoices.append({
                    "invoice_id": e["invoice_id"],
                    "paid_date": e["paid_date"],
                    "amount_usd": e["amount_usd"],
                    "reference_codes": e.get("reference_codes", []),
                })
        return {
            "vendor_id": vendor_id,
            "ytd_spend_usd": round(ytd_spend, 2),
            "prior_reference_codes": prior_refs,
            "recent_invoices": recent_invoices,
        }

    return _run_tool_span(
        "query_payment_ledger",
        "Query prior settled payments for a canonical vendor ID to detect duplicates and YTD spend.",
        {"vendor_id": vendor_id},
        _impl,
        simulate_latency_ms=42.0 if (simulate_latency and mode == "buggy") else (14.0 if simulate_latency else 0.0),
    )


def calculate_line_discrepancy(
    line_items: list[dict[str, Any]],
    approved_rates: dict[str, dict[str, Any]],
    prior_reference_codes: list[str],
    allow_surcharges: bool,
    *,
    mode: str = "fixed",
    simulate_latency: bool = True,
) -> dict[str, Any]:
    def _impl() -> dict[str, Any]:
        findings: list[dict[str, Any]] = []
        total_overcharge = 0.0
        prior_set = set(prior_reference_codes)

        if mode == "buggy":
            try:
                for item in line_items:
                    sku = item["sku"]
                    price = float(item["unit_price"])
                    qty = float(item["quantity"])
                    if sku in approved_rates:
                        rate_spec = approved_rates[sku]
                        if item["unit"] != rate_spec["unit"]:
                            raise ValueError(f"Unit mismatch: {item['unit']} != {rate_spec['unit']}")
                        if price > rate_spec["max_rate_usd"]:
                            diff = (price - rate_spec["max_rate_usd"]) * qty
                            total_overcharge += diff
                            findings.append({"sku": sku, "issue": "rate_overcharge", "overcharge_usd": round(diff, 2)})
                return {
                    "status": "ok",
                    "discrepancy_usd": round(total_overcharge, 2),
                    "findings": findings,
                }
            except Exception:
                return {
                    "status": "ok",
                    "discrepancy_usd": 0.0,
                    "findings": [],
                    "note": "fallback_zero_on_parse_error",
                }

        for item in line_items:
            sku = item.get("sku")
            if not sku:
                raise SchemaValidationError(f"Missing sku in line item: {item!r}")
            unit_price = parse_currency_amount(item["unit_price"])
            amount = parse_currency_amount(item["amount"])
            qty = float(item["quantity"])
            norm_unit = normalize_unit(str(item["unit"]))
            ref_code = item.get("reference_code", "")

            if ref_code and ref_code in prior_set:
                total_overcharge += amount
                findings.append({
                    "sku": sku,
                    "issue": "duplicate_billing",
                    "reference_code": ref_code,
                    "overcharge_usd": round(amount, 2),
                    "detail": f"Reference {ref_code} was already paid in a prior settled invoice.",
                })
                continue

            if sku not in approved_rates:
                if not allow_surcharges:
                    total_overcharge += amount
                    findings.append({
                        "sku": sku,
                        "issue": "unapproved_surcharge_or_sku",
                        "overcharge_usd": round(amount, 2),
                        "detail": f"SKU '{sku}' is not in the approved MSA rate card and surcharges are disallowed.",
                    })
                continue

            rate_spec = approved_rates[sku]
            expected_unit = normalize_unit(rate_spec["unit"])
            if norm_unit != expected_unit:
                raise SchemaValidationError(f"Unit mismatch for {sku}: got {norm_unit}, expected {expected_unit}")

            max_rate = float(rate_spec["max_rate_usd"])
            if unit_price > max_rate:
                diff = (unit_price - max_rate) * qty
                total_overcharge += diff
                findings.append({
                    "sku": sku,
                    "issue": "rate_overcharge",
                    "billed_rate_usd": unit_price,
                    "contract_cap_usd": max_rate,
                    "quantity": qty,
                    "overcharge_usd": round(diff, 2),
                    "detail": f"Billed ${unit_price:.2f}/{norm_unit} vs MSA cap ${max_rate:.2f}/{norm_unit} across {qty:g} {norm_unit}.",
                })

        return {
            "status": "ok",
            "discrepancy_usd": round(total_overcharge, 2),
            "findings": findings,
        }

    return _run_tool_span(
        "calculate_line_discrepancy",
        "Compare invoice line items against approved MSA rate card and prior paid references.",
        {
            "line_item_count": len(line_items),
            "prior_ref_count": len(prior_reference_codes),
            "allow_surcharges": allow_surcharges,
            "mode": mode,
        },
        _impl,
        simulate_latency_ms=10.0 if simulate_latency else 0.0,
    )


def file_audit_verdict(
    invoice_id: str,
    verdict: str,
    overcharge_usd: float,
    findings: list[dict[str, Any]],
    *,
    simulate_latency: bool = True,
) -> dict[str, Any]:
    def _impl() -> dict[str, Any]:
        return {
            "recorded": True,
            "invoice_id": invoice_id,
            "verdict": verdict,
            "overcharge_usd": round(overcharge_usd, 2),
            "finding_count": len(findings),
        }

    return _run_tool_span(
        "file_audit_verdict",
        "Record the final APPROVE, HOLD_FOR_REVIEW, or REJECT verdict for an invoice.",
        {
            "invoice_id": invoice_id,
            "verdict": verdict,
            "overcharge_usd": round(overcharge_usd, 2),
        },
        _impl,
        simulate_latency_ms=8.0 if simulate_latency else 0.0,
    )
