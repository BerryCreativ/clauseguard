"""ClauseGuard multi-step & multi-turn agent loop instrumented with Sentry Agent Tracing 3.x."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

import sentry_sdk
import sentry_sdk.ai

from clauseguard.llm import ClauseGuardLLM
from clauseguard.tools import (
    TOOL_DEFINITIONS,
    VendorNotFoundError,
    calculate_line_discrepancy,
    fetch_invoice_bundle,
    file_audit_verdict,
    lookup_contract_terms,
    query_payment_ledger,
)

AGENT_NAME = "ClauseGuard"
SYSTEM_INSTRUCTIONS = (
    "You are ClauseGuard, a strict vendor invoice and MSA compliance audit agent. "
    "For every invoice: (1) fetch the invoice bundle, (2) look up the vendor's signed MSA terms, "
    "(3) check the payment ledger for duplicate references and YTD spend, "
    "(4) calculate exact line-item discrepancies against the MSA rate card, and "
    "(5) file an APPROVE or REJECT verdict citing exact dollar amounts and MSA clauses."
)


@dataclass
class AuditResult:
    invoice_id: str
    mode: str
    conversation_id: str
    verdict: str
    overcharge_usd: float
    expected_verdict: str
    expected_overcharge_usd: float
    verdict_correct: bool
    findings: list[dict[str, Any]] = field(default_factory=list)
    final_response: str = ""
    dispute_memo: str | None = None
    ledger_retries: int = 0
    executed_tools: list[str] = field(default_factory=list)
    agent_loop: str = "scripted"

    def to_dict(self) -> dict[str, Any]:
        return {
            "invoice_id": self.invoice_id,
            "mode": self.mode,
            "conversation_id": self.conversation_id,
            "verdict": self.verdict,
            "overcharge_usd": round(self.overcharge_usd, 2),
            "expected_verdict": self.expected_verdict,
            "expected_overcharge_usd": round(self.expected_overcharge_usd, 2),
            "verdict_correct": self.verdict_correct,
            "findings": self.findings,
            "final_response": self.final_response,
            "dispute_memo": self.dispute_memo,
            "ledger_retries": self.ledger_retries,
            "executed_tools": self.executed_tools,
            "agent_loop": self.agent_loop,
        }


class ClauseGuardAgent:
    """Multi-step, multi-turn Vendor Invoice & Contract Compliance Audit Agent.

    Two execution paths share the same tools and the same Sentry instrumentation:

    * provider="local" (default): a deterministic, scripted regression harness.
      The tool sequence and verdict logic are fixed in code (see _audit_scripted)
      so buggy-vs-fixed tests and benchmarks reproduce exactly. The local LLM
      engine only produces tiktoken-counted placeholder turns; no model decides
      anything in this mode.
    * provider="openai" (any OpenAI-compatible endpoint: OpenAI, Groq, Ollama,
      OpenRouter, ...): a genuine tool-calling agent loop (see _audit_live).
      The model receives the tool schemas, chooses which tools to call and with
      which arguments, sees the real tool results, and files its own verdict.
    """

    def __init__(
        self,
        *,
        mode: str = "fixed",
        provider: str = "local",
        model: str = "gpt-4o-mini",
        simulate_latency: bool = True,
        max_steps: int = 12,
    ) -> None:
        if mode not in ("buggy", "fixed"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.mode = mode
        self.provider = provider
        self.max_steps = max_steps
        self.model = model
        self.simulate_latency = simulate_latency
        self.llm = ClauseGuardLLM(
            provider=provider,
            model=model,
            simulate_latency=simulate_latency,
        )

    def audit_invoice(
        self,
        invoice_id: str,
        *,
        include_dispute_followup: bool = True,
        conversation_id: str | None = None,
        user_id: str = "ap_auditor_berry",
    ) -> AuditResult:
        """Run Turn 1 (compliance audit) and optional Turn 2 (dispute memo) in one Conversation."""
        from clauseguard.data import INVOICES

        conv_id = conversation_id or f"conv_{self.mode}_{invoice_id.lower().replace('-', '_')}_{uuid.uuid4().hex[:6]}"
        sentry_sdk.set_user({"id": user_id, "username": user_id, "email": f"{user_id}@berrycreative.example"})
        sentry_sdk.ai.set_conversation_id(conv_id)

        if self.llm.is_live:
            return self._audit_live(
                invoice_id,
                conv_id=conv_id,
                include_dispute_followup=include_dispute_followup,
            )
        return self._audit_scripted(
            invoice_id,
            conv_id=conv_id,
            include_dispute_followup=include_dispute_followup,
        )

    # ------------------------------------------------------------------
    # provider="local": deterministic scripted regression harness
    # ------------------------------------------------------------------
    def _audit_scripted(
        self,
        invoice_id: str,
        *,
        conv_id: str,
        include_dispute_followup: bool,
    ) -> AuditResult:
        """Fixed tool sequence + Python verdict logic, for reproducible buggy-vs-fixed benchmarks."""
        from clauseguard.data import INVOICES

        expected_verdict = INVOICES[invoice_id]["expected_verdict"]
        expected_overcharge = float(INVOICES[invoice_id]["expected_overcharge_usd"])

        user_prompt = f"Audit vendor invoice {invoice_id} against its signed MSA and payment ledger, then file the audit verdict."
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]

        ledger_retries = 0
        contract_data: dict[str, Any] = {}
        ledger_data: dict[str, Any] = {"prior_reference_codes": []}
        discrepancy_data: dict[str, Any] = {"discrepancy_usd": 0.0, "findings": []}
        verdict = "APPROVE"
        final_response = ""

        with sentry_sdk.start_span(
            name=f"invoke_agent {AGENT_NAME}",
            attributes={
                "sentry.op": "gen_ai.invoke_agent",
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": AGENT_NAME,
                "gen_ai.pipeline.name": "invoice-compliance-audit",
                "gen_ai.system_instructions": SYSTEM_INSTRUCTIONS,
                "gen_ai.tool.definitions": json.dumps(TOOL_DEFINITIONS),
                "gen_ai.input.messages": json.dumps([
                    {"role": "user", "parts": [{"type": "text", "content": user_prompt}]}
                ]),
                "clauseguard.mode": self.mode,
                "clauseguard.invoice_id": invoice_id,
                "clauseguard.turn": 1,
            },
        ) as agent_span:
            self.llm.chat(
                system_instructions=SYSTEM_INSTRUCTIONS,
                messages=messages,
                tools=TOOL_DEFINITIONS,
                local_decision={
                    "reasoning": f"I need to retrieve invoice {invoice_id} first to inspect its vendor and line items.",
                    "tool_calls": [{
                        "id": "call_fetch_inv",
                        "name": "fetch_invoice_bundle",
                        "arguments": {"invoice_id": invoice_id},
                    }],
                },
            )
            invoice_data = fetch_invoice_bundle(invoice_id, mode=self.mode, simulate_latency=self.simulate_latency)
            messages.append({
                "role": "tool",
                "tool_call_id": "call_fetch_inv",
                "name": "fetch_invoice_bundle",
                "content": json.dumps(invoice_data),
            })

            vendor_ref = invoice_data["vendor_display_name"] if self.mode == "buggy" else invoice_data["vendor_id"]
            self.llm.chat(
                system_instructions=SYSTEM_INSTRUCTIONS,
                messages=messages,
                tools=TOOL_DEFINITIONS,
                local_decision={
                    "reasoning": f"Now I will look up the signed MSA contract terms for {vendor_ref}.",
                    "tool_calls": [{
                        "id": "call_lookup_msa",
                        "name": "lookup_contract_terms",
                        "arguments": {"vendor_ref": vendor_ref},
                    }],
                },
            )
            contract_data = lookup_contract_terms(vendor_ref, mode=self.mode, simulate_latency=self.simulate_latency)
            messages.append({
                "role": "tool",
                "tool_call_id": "call_lookup_msa",
                "name": "lookup_contract_terms",
                "content": json.dumps(contract_data),
            })

            if self.mode == "buggy":
                bad_slug = invoice_data["vendor_display_name"]
                for attempt in range(1, 6):
                    self.llm.chat(
                        system_instructions=SYSTEM_INSTRUCTIONS,
                        messages=messages,
                        tools=TOOL_DEFINITIONS,
                        local_decision={
                            "reasoning": f"Attempt {attempt}: querying payment ledger for {bad_slug} to check duplicates.",
                            "tool_calls": [{
                                "id": f"call_ledger_{attempt}",
                                "name": "query_payment_ledger",
                                "arguments": {"vendor_id": bad_slug},
                            }],
                        },
                    )
                    try:
                        ledger_data = query_payment_ledger(bad_slug, mode=self.mode, simulate_latency=self.simulate_latency)
                        break
                    except VendorNotFoundError as exc:
                        ledger_retries += 1
                        messages.append({
                            "role": "tool",
                            "tool_call_id": f"call_ledger_{attempt}",
                            "name": "query_payment_ledger",
                            "content": json.dumps({"error": type(exc).__name__, "message": str(exc)}),
                        })
            else:
                canonical_vid = contract_data["vendor_id"]
                self.llm.chat(
                    system_instructions=SYSTEM_INSTRUCTIONS,
                    messages=messages,
                    tools=TOOL_DEFINITIONS,
                    local_decision={
                        "reasoning": f"Using canonical vendor_id '{canonical_vid}' to query payment ledger for prior paid references.",
                        "tool_calls": [{
                            "id": "call_ledger_1",
                            "name": "query_payment_ledger",
                            "arguments": {"vendor_id": canonical_vid},
                        }],
                    },
                )
                ledger_data = query_payment_ledger(canonical_vid, mode=self.mode, simulate_latency=self.simulate_latency)
                messages.append({
                    "role": "tool",
                    "tool_call_id": "call_ledger_1",
                    "name": "query_payment_ledger",
                    "content": json.dumps(ledger_data),
                })

            prior_refs = ledger_data.get("prior_reference_codes", [])
            self.llm.chat(
                system_instructions=SYSTEM_INSTRUCTIONS,
                messages=messages,
                tools=TOOL_DEFINITIONS,
                local_decision={
                    "reasoning": "Cross-checking all invoice line items against approved MSA rate card and prior paid references.",
                    "tool_calls": [{
                        "id": "call_calc_disc",
                        "name": "calculate_line_discrepancy",
                        "arguments": {
                            "line_item_count": len(invoice_data["line_items"]),
                            "allow_surcharges": contract_data["allow_surcharges"],
                        },
                    }],
                },
            )
            discrepancy_data = calculate_line_discrepancy(
                invoice_data["line_items"],
                contract_data["approved_rates"],
                prior_refs,
                bool(contract_data["allow_surcharges"]),
                mode=self.mode,
                simulate_latency=self.simulate_latency,
            )
            messages.append({
                "role": "tool",
                "tool_call_id": "call_calc_disc",
                "name": "calculate_line_discrepancy",
                "content": json.dumps(discrepancy_data),
            })

            overcharge_usd = float(discrepancy_data["discrepancy_usd"])
            findings = list(discrepancy_data.get("findings", []))
            verdict = "REJECT" if overcharge_usd > 0.0 else "APPROVE"

            self.llm.chat(
                system_instructions=SYSTEM_INSTRUCTIONS,
                messages=messages,
                tools=TOOL_DEFINITIONS,
                local_decision={
                    "reasoning": f"Discrepancy is ${overcharge_usd:,.2f} with {len(findings)} finding(s); filing verdict {verdict}.",
                    "tool_calls": [{
                        "id": "call_file_verdict",
                        "name": "file_audit_verdict",
                        "arguments": {
                            "invoice_id": invoice_id,
                            "verdict": verdict,
                            "overcharge_usd": overcharge_usd,
                        },
                    }],
                },
            )
            verdict_ack = file_audit_verdict(
                invoice_id,
                verdict,
                overcharge_usd,
                findings,
                simulate_latency=self.simulate_latency,
            )
            messages.append({
                "role": "tool",
                "tool_call_id": "call_file_verdict",
                "name": "file_audit_verdict",
                "content": json.dumps(verdict_ack),
            })

            if verdict == "REJECT":
                finding_lines = "; ".join(f["detail"] for f in findings)
                final_response = (
                    f"Verdict: REJECT {invoice_id} ({contract_data['vendor_name']}). "
                    f"Detected ${overcharge_usd:,.2f} in non-compliant charges under {contract_data['msa_id']}: {finding_lines}"
                )
            else:
                final_response = (
                    f"Verdict: APPROVE {invoice_id} ({contract_data['vendor_name']}). "
                    f"Billed total ${invoice_data['total_billed_usd']:,.2f} matches {contract_data['msa_id']} with $0.00 discrepancy."
                )

            self.llm.chat(
                system_instructions=SYSTEM_INSTRUCTIONS,
                messages=messages,
                tools=TOOL_DEFINITIONS,
                local_decision={
                    "reasoning": "Audit verdict filed; presenting final concise summary.",
                    "content": final_response,
                },
            )
            messages.append({"role": "assistant", "content": final_response})

            agent_span.set_attribute(
                "gen_ai.output.messages",
                json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": final_response}]}]),
            )
            agent_span.set_attribute("clauseguard.verdict", verdict)
            agent_span.set_attribute("clauseguard.overcharge_usd", overcharge_usd)

        dispute_memo: str | None = None
        if include_dispute_followup and verdict == "REJECT":
            followup_prompt = (
                f"Draft a concise dispute notice to {contract_data['vendor_name']} for {invoice_id} "
                f"citing {contract_data['dispute_clause']} and the exact dollar adjustment."
            )
            messages.append({"role": "user", "content": followup_prompt})
            with sentry_sdk.start_span(
                name=f"invoke_agent {AGENT_NAME}",
                attributes={
                    "sentry.op": "gen_ai.invoke_agent",
                    "gen_ai.operation.name": "invoke_agent",
                    "gen_ai.agent.name": AGENT_NAME,
                    "gen_ai.pipeline.name": "invoice-compliance-audit",
                    "gen_ai.input.messages": json.dumps([
                        {"role": "user", "parts": [{"type": "text", "content": followup_prompt}]}
                    ]),
                    "clauseguard.mode": self.mode,
                    "clauseguard.invoice_id": invoice_id,
                    "clauseguard.turn": 2,
                },
            ) as turn2_span:
                approved_payable = round(invoice_data["total_billed_usd"] - overcharge_usd, 2)
                bullet_text = " ".join(f"- {f['detail']}" for f in findings)
                dispute_memo = (
                    f"Subject: Dispute Notice — Invoice {invoice_id} ({contract_data['msa_id']})\n"
                    f"Per {contract_data['dispute_clause']} of {contract_data['msa_id']}, we are withholding "
                    f"${overcharge_usd:,.2f} on Invoice {invoice_id} (billed ${invoice_data['total_billed_usd']:,.2f}; "
                    f"undisputed balance ${approved_payable:,.2f}). Findings: {bullet_text} "
                    f"Please issue a revised credit memo within 10 business days."
                )
                self.llm.chat(
                    system_instructions=SYSTEM_INSTRUCTIONS,
                    messages=messages,
                    tools=[],
                    local_decision={
                        "reasoning": "Drafting vendor dispute memo citing exact MSA clause and dollar adjustment.",
                        "content": dispute_memo,
                    },
                )
                turn2_span.set_attribute(
                    "gen_ai.output.messages",
                    json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": dispute_memo}]}]),
                )

        sentry_sdk.flush(timeout=5.0)

        verdict_correct = (verdict == expected_verdict) and (abs(overcharge_usd - expected_overcharge) < 0.01)
        return AuditResult(
            invoice_id=invoice_id,
            mode=self.mode,
            conversation_id=conv_id,
            verdict=verdict,
            overcharge_usd=overcharge_usd,
            expected_verdict=expected_verdict,
            expected_overcharge_usd=expected_overcharge,
            verdict_correct=verdict_correct,
            findings=findings,
            final_response=final_response,
            dispute_memo=dispute_memo,
            ledger_retries=ledger_retries,
            executed_tools=[m["name"] for m in messages if m.get("role") == "tool"],
            agent_loop="scripted",
        )

    # ------------------------------------------------------------------
    # provider="openai": genuine model-driven tool-calling loop
    # ------------------------------------------------------------------
    def _audit_live(
        self,
        invoice_id: str,
        *,
        conv_id: str,
        include_dispute_followup: bool,
    ) -> AuditResult:
        """Let the live model choose tools, arguments and the verdict (bounded by max_steps)."""
        from clauseguard.data import INVOICES

        expected_verdict = INVOICES[invoice_id]["expected_verdict"]
        expected_overcharge = float(INVOICES[invoice_id]["expected_overcharge_usd"])

        user_prompt = f"Audit vendor invoice {invoice_id} against its signed MSA and payment ledger, then file the audit verdict."
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
        state: dict[str, Any] = {
            "invoice": None,
            "contract": None,
            "ledger": None,
            "discrepancy": None,
            "verdict": None,
            "overcharge_usd": 0.0,
            "findings": [],
            "ledger_errors": 0,
        }
        executed_tools: list[str] = []
        final_response = ""

        with sentry_sdk.start_span(
            name=f"invoke_agent {AGENT_NAME}",
            attributes={
                "sentry.op": "gen_ai.invoke_agent",
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": AGENT_NAME,
                "gen_ai.pipeline.name": "invoice-compliance-audit",
                "gen_ai.system_instructions": SYSTEM_INSTRUCTIONS,
                "gen_ai.tool.definitions": json.dumps(TOOL_DEFINITIONS),
                "gen_ai.input.messages": json.dumps([
                    {"role": "user", "parts": [{"type": "text", "content": user_prompt}]}
                ]),
                "clauseguard.mode": self.mode,
                "clauseguard.invoice_id": invoice_id,
                "clauseguard.turn": 1,
                "clauseguard.agent_loop": "live",
                "clauseguard.max_steps": self.max_steps,
            },
        ) as agent_span:
            finished = False
            for _step in range(self.max_steps):
                resp = self.llm.chat(
                    system_instructions=SYSTEM_INSTRUCTIONS,
                    messages=messages,
                    tools=TOOL_DEFINITIONS,
                )
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
                if resp.tool_calls:
                    assistant_msg["tool_calls"] = resp.tool_calls
                messages.append(assistant_msg)

                if not resp.tool_calls:
                    final_response = resp.content or ""
                    finished = True
                    break

                for tc in resp.tool_calls:
                    name = str(tc.get("name", ""))
                    executed_tools.append(name)
                    result = self._dispatch_tool(name, tc.get("arguments"), invoice_id, state)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", "call_unknown"),
                        "name": name,
                        "content": json.dumps(result, default=str),
                    })

            if not finished:
                agent_span.set_attribute("clauseguard.max_steps_reached", True)
                final_response = final_response or (
                    f"Stopped after max_steps={self.max_steps} without a final answer from the model."
                )

            if state["verdict"] is not None:
                verdict = str(state["verdict"])
            else:
                match = re.search(r"\b(REJECT|APPROVE|HOLD_FOR_REVIEW)\b", final_response.upper())
                verdict = match.group(1) if match else "NO_VERDICT"
            overcharge_usd = float(state["overcharge_usd"] or 0.0)
            findings = list(state["findings"])

            agent_span.set_attribute(
                "gen_ai.output.messages",
                json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": final_response}]}]),
            )
            agent_span.set_attribute("clauseguard.verdict", verdict)
            agent_span.set_attribute("clauseguard.overcharge_usd", overcharge_usd)

        dispute_memo: str | None = None
        if include_dispute_followup and verdict == "REJECT":
            contract = state["contract"] or {}
            vendor_name = contract.get("vendor_name", "the vendor")
            clause = contract.get("dispute_clause", "the MSA dispute clause")
            followup_prompt = (
                f"Draft a concise dispute notice to {vendor_name} for {invoice_id} "
                f"citing {clause} and the exact dollar adjustment."
            )
            messages.append({"role": "user", "content": followup_prompt})
            with sentry_sdk.start_span(
                name=f"invoke_agent {AGENT_NAME}",
                attributes={
                    "sentry.op": "gen_ai.invoke_agent",
                    "gen_ai.operation.name": "invoke_agent",
                    "gen_ai.agent.name": AGENT_NAME,
                    "gen_ai.pipeline.name": "invoice-compliance-audit",
                    "gen_ai.input.messages": json.dumps([
                        {"role": "user", "parts": [{"type": "text", "content": followup_prompt}]}
                    ]),
                    "clauseguard.mode": self.mode,
                    "clauseguard.invoice_id": invoice_id,
                    "clauseguard.turn": 2,
                    "clauseguard.agent_loop": "live",
                },
            ) as turn2_span:
                resp = self.llm.chat(
                    system_instructions=SYSTEM_INSTRUCTIONS,
                    messages=messages,
                    tools=[],
                )
                dispute_memo = resp.content or ""
                messages.append({"role": "assistant", "content": dispute_memo})
                turn2_span.set_attribute(
                    "gen_ai.output.messages",
                    json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": dispute_memo}]}]),
                )

        sentry_sdk.flush(timeout=5.0)

        verdict_correct = (verdict == expected_verdict) and (abs(overcharge_usd - expected_overcharge) < 0.01)
        return AuditResult(
            invoice_id=invoice_id,
            mode=self.mode,
            conversation_id=conv_id,
            verdict=verdict,
            overcharge_usd=overcharge_usd,
            expected_verdict=expected_verdict,
            expected_overcharge_usd=expected_overcharge,
            verdict_correct=verdict_correct,
            findings=findings,
            final_response=final_response,
            dispute_memo=dispute_memo,
            ledger_retries=int(state["ledger_errors"]),
            executed_tools=executed_tools,
            agent_loop="live",
        )

    def _dispatch_tool(
        self,
        name: str,
        raw_args: Any,
        invoice_id: str,
        state: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute one model-requested tool call and return a JSON-safe result for the model.

        Tool failures are already recorded on their gen_ai.execute_tool span (status=error,
        error.type); here they are returned to the model as an error payload so it can react.
        """
        args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
        kw = {"simulate_latency": self.simulate_latency}
        try:
            if name == "fetch_invoice_bundle":
                result = fetch_invoice_bundle(str(args.get("invoice_id") or invoice_id), mode=self.mode, **kw)
                state["invoice"] = result
                return result
            if name == "lookup_contract_terms":
                ref = str(args.get("vendor_ref") or args.get("vendor_id") or "")
                result = lookup_contract_terms(ref, mode=self.mode, **kw)
                state["contract"] = result
                return result
            if name == "query_payment_ledger":
                vid = str(args.get("vendor_id") or args.get("vendor_ref") or "")
                try:
                    result = query_payment_ledger(vid, mode=self.mode, **kw)
                except VendorNotFoundError:
                    state["ledger_errors"] += 1
                    raise
                state["ledger"] = result
                return result
            if name == "calculate_line_discrepancy":
                invoice = state["invoice"] or {}
                contract = state["contract"] or {}
                ledger = state["ledger"] or {}
                line_items = args.get("line_items") or invoice.get("line_items")
                approved_rates = args.get("approved_rates") or contract.get("approved_rates")
                if not line_items or not approved_rates:
                    return {
                        "error": "MissingInputs",
                        "message": "Call fetch_invoice_bundle and lookup_contract_terms first (or pass line_items and approved_rates).",
                    }
                prior = args.get("prior_reference_codes") or ledger.get("prior_reference_codes") or []
                allow = args.get("allow_surcharges")
                if allow is None:
                    allow = contract.get("allow_surcharges", False)
                result = calculate_line_discrepancy(
                    list(line_items), dict(approved_rates), list(prior), bool(allow), mode=self.mode, **kw
                )
                state["discrepancy"] = result
                return result
            if name == "file_audit_verdict":
                verdict = str(args.get("verdict", "")).strip().upper() or "NO_VERDICT"
                try:
                    overcharge = float(args.get("overcharge_usd", 0.0) or 0.0)
                except (TypeError, ValueError):
                    overcharge = 0.0
                raw_findings = args.get("findings")
                if not isinstance(raw_findings, list):
                    raw_findings = list((state["discrepancy"] or {}).get("findings", []))
                findings = [f if isinstance(f, dict) else {"detail": str(f)} for f in raw_findings]
                result = file_audit_verdict(
                    str(args.get("invoice_id") or invoice_id), verdict, overcharge, findings, **kw
                )
                state["verdict"] = verdict
                state["overcharge_usd"] = overcharge
                state["findings"] = findings
                return result
            return {"error": "UnknownTool", "message": f"No tool named {name!r}."}
        except Exception as exc:  # returned to the model; already traced on the tool span
            return {"error": type(exc).__name__, "message": str(exc)}
