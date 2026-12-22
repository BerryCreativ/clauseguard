# ClauseGuard — Vendor Invoice & MSA Compliance Audit Agent

Built from scratch on December 22, 2026 for the **DEV Sentry Agent Tracing Challenge** (`#sentrychallenge`).

## What It Does
ClauseGuard audits incoming vendor invoices against signed Master Services Agreements (MSAs) and settled payment ledgers across 5 tools (`fetch_invoice_bundle`, `lookup_contract_terms`, `query_payment_ledger`, `calculate_line_discrepancy`, `file_audit_verdict`), then drafts a clause-citing vendor dispute memo in a follow-up turn grouped under the same Sentry **Conversation**.

## Two Execution Paths: Scripted Harness vs. Live Agent
- **`--provider local` (default) — deterministic regression harness.** The tool sequence and verdict logic are scripted in code (`ClauseGuardAgent._audit_scripted`) so buggy-vs-fixed tests and benchmarks reproduce exactly with no API key and $0 spend. The local "LLM" only emits placeholder turns; it is not a model and decides nothing. Token counts are exact `tiktoken` counts over the real serialized prompts, tool definitions and tool payloads.
- **`--provider openai` — live tool-calling agent.** Any OpenAI-compatible endpoint (OpenAI, Groq, Gemini OpenAI-compat, OpenRouter, Ollama). The model receives the five tool schemas, chooses which tools to call and with which arguments, gets the real tool results back, and files its own verdict (`ClauseGuardAgent._audit_live`, bounded by `--max-steps`, default 12). If it rejects an invoice, Turn 2's dispute memo is the model's own text. Tests drive this loop against a mock OpenAI-compatible server and check that changing the model's tool calls changes the tools executed and the verdict.

## Latency (Simulated Offline, Real Live)
In the offline harness, latency is **simulated**, not measured inference time:
- **LLM turns** (`llm.py`): a token-proportional sleep of 35 ms + 0.008 ms per input token + 0.12 ms per output token, capped at 450 ms.
- **Tool calls** (`tools.py`): a **fixed** 8–42 ms sleep per tool (it does not scale with tokens).
- `--no-latency` turns both off. Offline latency figures (for example in `RESULTS.md`) are one representative sample run and vary slightly between runs; every other number is exact and reproducible.

With `--provider openai`, span durations are real end-to-end time (model inference + network + tools).

## Official Sentry Agent Tracing (`sentry-sdk==3.1.0`)
- Emits native Sentry 3.x streamed spans:
  - `gen_ai.invoke_agent` (`invoke_agent ClauseGuard`)
  - `gen_ai.chat` (`chat <model>`) with OTEL `gen_ai.input.messages`, `gen_ai.output.messages`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.usage.total_tokens`
  - `gen_ai.execute_tool` (`execute_tool <tool_name>`) with `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result`, and `status="error"` + `error.type` on tool failures
- Multi-turn Conversations via `sentry_sdk.ai.set_conversation_id()` and `sentry_sdk.set_user()`.
- **Live Sentry mode:** Set `SENTRY_DSN` to stream traces straight to Sentry's **Dashboards → AI Agents** and **Explore → Agents → Conversations** views (free Developer plan, $0 spend).
- **Offline verification mode:** When `SENTRY_DSN` is unset, a real `sentry_sdk.transport.Transport` subclass captures the exact serialized Sentry 3.1.0 span envelopes to `traces/*.json` (local paths and hostname scrubbed). `traces/` is gitignored; regenerate it with the CLI.

## Quick Start
```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Run full test suite
.venv/bin/pytest -v

# Run buggy vs fixed benchmark (offline harness) & regenerate RESULTS.md + traces/*.json
.venv/bin/python -m clauseguard.cli --mode both

# Launch interactive side-by-side Demo UI at http://127.0.0.1:8000
.venv/bin/uvicorn clauseguard.web:app --reload
```

## Connecting Live Sentry & a Live Model
```bash
export SENTRY_DSN="https://<key>@<org>.ingest.<region>.sentry.io/<project_id>"

# Any OpenAI-compatible endpoint. The base URL is read from OPENAI_BASE_URL (or LLM_BASE_URL),
# the key from OPENAI_API_KEY (or LLM_API_KEY).
export OPENAI_API_KEY="..."
export OPENAI_BASE_URL="https://api.groq.com/openai/v1"
.venv/bin/python -m clauseguard.cli --mode both --provider openai --model llama-3.3-70b-versatile

# Local Ollama needs no key:
export OPENAI_BASE_URL="http://localhost:11434/v1"
.venv/bin/python -m clauseguard.cli --mode fixed --provider openai --model qwen2.5:7b
```

`--provider openai` without a key (and without a localhost base URL) exits with a clear error instead of silently falling back to the offline harness. Unknown model names tokenize with a `cl100k_base` fallback (or a chars/4 estimate if no BPE file is available offline), so token accounting never crashes.

## License
MIT. See [LICENSE](LICENSE).
