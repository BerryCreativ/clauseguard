---
title: Debugging a $5,720 Blind Spot: Tracing ClauseGuard with Sentry Agent Tracing
published: false
tags: devchallenge, sentrychallenge
---

*This is a submission for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02)*

## What I Built

**ClauseGuard** is a multi-step, multi-turn vendor invoice and contract compliance audit agent built for small-business finance and operations teams. When a vendor invoice arrives, ClauseGuard inspects the line items, pulls the signed Master Services Agreement (MSA) rate card, checks the settled payment ledger for duplicate billings, calculates exact dollar discrepancies, files an `APPROVE` or `REJECT` verdict, and, when an invoice is rejected, drafts a vendor dispute memo citing the exact MSA clause in a follow-up turn.

It is built in Python 3.13 with five tools (`fetch_invoice_bundle`, `lookup_contract_terms`, `query_payment_ledger`, `calculate_line_discrepancy`, and `file_audit_verdict`), a FastAPI side-by-side explorer, and an OpenAI-compatible model client that works with OpenAI, Groq, Gemini, or open-weight models through Ollama.

**Two ways to run it.** `--provider openai` is the real agent. The model gets the five tool schemas, picks which tools to call and with what arguments, reads the actual tool results, and files its own verdict, in a loop capped at 12 steps (`_audit_live` in `agent.py`). `--provider local`, the default, is a deterministic regression harness. Its tool sequence and verdict logic are scripted in code (`_audit_scripted`), so the buggy and fixed versions can be compared run for run with no API key and no spend. The benchmark numbers and Sentry screenshots below come from that scripted harness, sending real Sentry spans.

**A note on latency:** in the offline harness, token counts are exact `tiktoken` counts, but latency is simulated. Each LLM turn sleeps a token-proportional delay (`llm.py`), each tool call sleeps a fixed 8–42 ms (`tools.py`), and `--no-latency` turns both off. The millisecond figures come from one sample run and shift a little between runs. Against a live endpoint (`OPENAI_API_KEY`, plus `OPENAI_BASE_URL` for Groq, Ollama and others), span durations are real inference time.

## Demo

This 30-second screen recording shows the ClauseGuard demo UI running both audits side by side. On `INV-2026-0841`, the buggy agent files `APPROVE` with 5 tool errors, 96,895 tokens, and $0 caught, while the fixed agent files `REJECT`, catches the $3,450.00 overcharge with 0 errors, and drafts the Turn 2 dispute memo. On `INV-2026-0892`, the fixed agent catches the $2,270.00 duplicate charge and fuel surcharge the buggy agent missed.

[UPLOAD: demo/clauseguard_demo.mp4]

![ClauseGuard demo UI: Buggy vs Fixed side-by-side result for INV-2026-0841](screenshots/06_clauseguard_demo_ui.png)

To run the interactive Buggy vs. Fixed demo locally and stream live traces straight to Sentry:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
export SENTRY_DSN="your-sentry-dsn"
.venv/bin/python -m clauseguard.cli --mode both
.venv/bin/uvicorn clauseguard.web:app --reload
# Open http://127.0.0.1:8000 and click "Run Side-by-Side (Buggy vs Fixed)"
```

## How I Traced My Agent with Sentry

ClauseGuard uses the official Python SDK (`sentry-sdk==3.1.0`) with native Sentry 3.x span streaming and manual OpenTelemetry GenAI instrumentation:

```python
import os

import sentry_sdk
import sentry_sdk.ai

sentry_sdk.init(
    dsn=os.environ["SENTRY_DSN"],
    traces_sample_rate=1.0,
    data_collection={"gen_ai": {"inputs": True, "outputs": True}},
)

sentry_sdk.set_user({"id": user_id, "username": user_id})
sentry_sdk.ai.set_conversation_id(conversation_id)
```

Every run emits the three-layer span hierarchy Sentry expects:

1. **Agent runs (`gen_ai.invoke_agent`)**: One root `invoke_agent ClauseGuard` span per turn, carrying `gen_ai.agent.name`, `gen_ai.pipeline.name`, `gen_ai.input.messages`, and `gen_ai.output.messages`.
2. **Model calls (`gen_ai.chat`)**: One `chat <model>` child span per LLM call, recording `gen_ai.request.model`, `gen_ai.response.model`, OTEL-shaped `gen_ai.input.messages` and `gen_ai.output.messages` (including `reasoning` and `tool_call` parts), and exact `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, and `gen_ai.usage.total_tokens`.
3. **Tool executions (`gen_ai.execute_tool`)**: Sibling `execute_tool <tool_name>` spans with `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result`, and `span.status = "error"` plus `error.type` whenever a tool fails.

In Sentry, these populate **Explore → Agents** (**Traces**, **LLM Calls**, and **Conversations** tabs) on the free Developer plan with no paywalled features.

## What the Traces Showed

We benchmarked ClauseGuard across three realistic vendor invoices with the scripted harness and streamed both modes live into Sentry (combined benchmark trace `99d9f14bbc4543bda27cf2b23e172fb5`: 6.15s total, 8 agent runs, 50 LLM calls, 42 tool calls, 310K tokens, 15 errors, $0.048 estimated cost):

- `INV-2026-0841` (Apex Cloud Systems): **$3,450.00 overcharge** ($240/hr billed vs. $185/hr MSA cap across 40 hrs + $1,250 unapproved emergency surcharge)
- `INV-2026-0892` (Meridian Freight Logistics): **$2,270.00 overcharge** ($1,850 duplicate shipment already paid on `INV-2026-0819` + $420 unapproved fuel surcharge)
- `INV-2026-0915` (Northstar Security Audits): **Clean invoice** ($3,360.00, matches MSA, expected `APPROVE`)

### 1. How the Agent Performed (Before vs. After)

Latency disclosure: every millisecond figure in this post comes from the simulated offline harness, not only the latency row below. That includes the conversation durations in the table under it, the 377.97ms figure, and the millisecond figures shown in the trace waterfalls and screenshots (token-proportional sleeps in `llm.py`, fixed 8–42 ms tool sleeps in `tools.py`, off with `--no-latency`). These timings come from one sample run, so they move a little each time you run it. Accuracy, span, call, error, and token rows are exact and come out the same on every run. The cost rows are estimates at `gpt-4o-mini` list rates, not exact billed amounts.

Counted from `sentry-sdk==3.1.0` spans across all 3 invoices (reference model: `gpt-4o-mini` with exact `tiktoken` counts):

| Metric | Buggy (v1) | Fixed (v2) | Delta |
| --- | ---: | ---: | ---: |
| Audit Accuracy (Correct Verdicts) | 1/3 (33.3%) | 3/3 (100.0%) | +2 verdicts |
| Total Sentry Spans | 60 | 40 | -33.3% |
| LLM Calls (`gen_ai.chat`) | 30 | 20 | -33.3% |
| Tool Calls (`gen_ai.execute_tool`) | 27 | 15 | -44.4% |
| Tool Error Spans (`status=error`) | 15 | 0 | -100.0% |
| Input Tokens (`gen_ai.usage.input_tokens`) | 287,902 | 19,648 | -93.2% |
| Output Tokens (`gen_ai.usage.output_tokens`) | 1,686 | 1,456 | -13.6% |
| Total Tokens | 289,588 | 21,104 | -92.7% |
| Est. Model Cost (`gpt-4o-mini` list rates) | $0.04420 | $0.00382 | -91.4% |
| Total Agent Latency (simulated, sample run) | 4,932.8 ms | 1,227.7 ms | -75.1% |

In Sentry's **Explore → Agents → Conversations** view, the contrast is immediate across all six live conversations:

| Conversation | Duration | Messages | Errors | Est. Cost |
| --- | ---: | ---: | ---: | ---: |
| `conv_buggy_inv_2026_0841_6c197f` | 1.00s | 10 | 5 | $0.0148 |
| `conv_buggy_inv_2026_0892_a537c4` | 2.00s | 10 | 5 | $0.0147 |
| `conv_buggy_inv_2026_0915_88c614` | 1.00s | 10 | 5 | $0.0148 |
| `conv_fixed_inv_2026_0841_68d06b` | 377.97ms | 7 | 0 | <$0.01 |
| `conv_fixed_inv_2026_0892_9b2ac2` | 375.63ms | 7 | 0 | <$0.01 |
| `conv_fixed_inv_2026_0915_331d5b` | 1.00s | 6 | 0 | <$0.01 |

On `INV-2026-0841`, the buggy agent burned roughly 7.7K to 11K tokens per chat span with 5 tool errors and still filed `APPROVE` ($0 overcharge). After fixing the three bugs, the same invoice flipped to `REJECT` ($3,450 overcharge caught) and drafted the Turn 2 vendor dispute memo in 377.97ms total with 0.8K to 1.5K tokens per chat span and 0 errors.

### 2. What Went Wrong

Inspecting the Sentry **Explore → Agents** waterfall and **LLM Calls** view exposed three separate bugs hiding inside what initially looked like a working agent:

1. **Runaway tool retry loop (`query_payment_ledger`):** The buggy agent passed the vendor's display name from the invoice (`"Apex Cloud Systems Inc."`) straight to `query_payment_ledger`, which requires a canonical vendor slug (`"apex-cloud"`). Every failed call raised `VendorNotFoundError` with `"Ledger key ... not found. Expected canonical vendor slug"`. The retry loop kept calling the model and retrying the same bad argument 5 times per invoice (15 error spans across 3 invoices), re-sending the entire growing conversation history on every retry.
2. **Raw OCR and MSA boilerplate dumped into the context window:** `fetch_invoice_bundle` returned 4 pages of raw OCR bounding-box JSON (~23 KB) and `lookup_contract_terms` returned all 10 sections of full legal MSA text and revision history (~13.7 KB). In Sentry's Agent Activity waterfall, `gen_ai.usage.input_tokens` jumped to 7.7K–11K tokens per `gen_ai.chat` span right after those two tool calls and compounded across every retry, accounting for **287,902 input tokens** across just 3 invoices.
3. **Silent schema/parsing fallback approving $5,720 in overcharges:** `INV-2026-0841` formatted prices as currency strings (`"$240.00"`) and used `"hrs"` instead of `"hours"`. In v1, `calculate_line_discrepancy` called `float(item["unit_price"])` inside a broad `except Exception:` block and silently returned `{"status": "ok", "discrepancy_usd": 0.0}`. Because no exception escaped, the agent confidently filed `APPROVE` on both `INV-2026-0841` ($3,450 overcharge) and `INV-2026-0892` ($2,270 duplicate + surcharge).

### 3. How I Fixed It

1. **Canonical vendor resolution before ledger queries:** `lookup_contract_terms` resolves aliases to the canonical `vendor_id` (`"apex-cloud"`), and the agent passes that canonical slug to `query_payment_ledger`. Tool errors dropped from **15 to 0** and LLM calls dropped by **33.3%**.
2. **Schema projection at the tool boundary:** Both `fetch_invoice_bundle` and `lookup_contract_terms` now return compact structured projections containing only line items, rate-card caps, surcharge rules, and the dispute clause. Per-span chat tokens dropped from **7.7K–11K** down to **0.8K–1.5K**, cutting total input tokens by **93.2%** and simulated latency by about **75%** in our sample run.
3. **Strict normalization and fail-loud validation:** Added `parse_currency_amount()` and `normalize_unit()` helpers, removed the silent `$0.00` fallback, added duplicate-reference and disallowed-surcharge checks, and propagated genuine `SchemaValidationError` failures with `span.status = "error"` and `error.type`. Audit accuracy jumped from **33.3% (1/3) to 100.0% (3/3)**, catching all **$5,720.00** in overcharges.

## Traces and Screenshots

All five screenshots below were captured live in Sentry on the free Developer plan:

1. **Explore → Agents Overview (`Traces` tab):** Shows all 8 ClauseGuard agent runs, 42 tool calls, 310K tokens, 15 errors, and $0.048 estimated cost across the combined before-and-after benchmark.
   `[UPLOAD: screenshots/01_agents_overview.png]`
2. **Buggy Trace Waterfall (`INV-2026-0841`):** Expanded waterfall showing 5 consecutive red `execute_tool query_payment_ledger` error spans (`"Ledger key ... not found. Expected canonical vendor slug"`) interleaved with ~130ms `gen_ai.chat` spans carrying 7.7K–11K tokens each.
   `[UPLOAD: screenshots/02_buggy_trace_waterfall.png]`
3. **Fixed Trace Waterfall (`INV-2026-0841`):** Clean `invoke_agent ClauseGuard` run completing in 368.20ms with 0 errors, compact 0.8K–1.5K token spans, a `REJECT` verdict catching the $3,450 overcharge, and a 66.98ms Turn 2 dispute memo.
   `[UPLOAD: screenshots/03_fixed_trace_waterfall.png]`
4. **LLM Calls & Tool Breakdown (`LLM Calls` tab):** Shows the Tool Calls summary (18 `query_payment_ledger` calls, 6 `fetch_invoice_bundle`, 6 `file_audit_verdict`) and full model outputs including both generated vendor dispute memos.
   `[UPLOAD: screenshots/04_tools_view.png]`
5. **Multi-Turn Conversations (`Conversations` tab):** Groups all 6 audit sessions by `gen_ai.conversation.id`, contrasting the 3 buggy 10-message / 5-error / ~$0.015 runs against the 3 fixed 6–7 message / 0-error / <$0.01 runs (with Turn 1 audit + Turn 2 dispute memo on `INV-2026-0841` and `INV-2026-0892`).
   `[UPLOAD: screenshots/05_conversations_view.png]`

## Bonus

ClauseGuard exercises all three bonus areas highlighted in the challenge:

- **Conversations (`sentry_sdk.ai.set_conversation_id` + `set_user`):** Turn 1 (invoice audit) and Turn 2 (drafting the vendor dispute memo citing MSA Section 3) share the same `gen_ai.conversation.id`, with OTEL-formatted `gen_ai.input.messages` and `gen_ai.output.messages` so Sentry's Conversations tab replays the full multi-turn session cleanly.
- **Finding broken tool calls:** Sentry's trace waterfall and `error.type: VendorNotFoundError` immediately surfaced the 15 failed `query_payment_ledger` calls, while inspecting `gen_ai.tool.call.arguments` against `gen_ai.tool.call.result` exposed the silent `fallback_zero_on_parse_error` bug in `calculate_line_discrepancy`.
- **Spotting wasted tokens:** Per-span `gen_ai.usage.input_tokens` showed that raw OCR and legal boilerplate inside tool outputs caused **93.2% of our input token spend** (268,254 wasted input tokens across 3 runs). Projecting tool outputs at the boundary cut total cost by **91.4%** and simulated latency by about **75%** (sample run).
