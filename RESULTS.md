# ClauseGuard — Sentry Agent Tracing Benchmark Results (offline deterministic harness, sample run)

> **How these numbers were produced (read first).** This is ONE sample run of the deterministic offline
> regression harness (`--provider local`). The tool sequence and verdict logic are scripted in code
> (`agent.py` `_audit_scripted`) so buggy-vs-fixed results reproduce exactly; no model makes decisions here.
> Span, tool-call, error, token and cost figures are exact: token counts are real `tiktoken` counts over the
> serialized prompts, tool definitions and tool payloads.
> **Latency is simulated, not measured inference time:** LLM turns sleep a token-proportional delay
> (`llm.py`: 35 ms + 0.008 ms/input token + 0.12 ms/output token, capped at 450 ms) and every tool call sleeps a
> fixed 8-42 ms (`tools.py`). Run with `--no-latency` to turn both off. Because the sleeps also include real
> scheduler overhead, millisecond figures vary slightly from run to run; treat them as a representative sample.

- **Generated (UTC):** `2026-12-22T19:04:31.174215+00:00`
- **Sentry SDK:** `sentry-sdk==3.1.0` (`offline_capture`)
- **LLM Provider / Reference Model:** `local` / `gpt-4o-mini` (exact `tiktoken` counts on real serialized prompts & tool payloads)

## Aggregate Before vs. After (All 3 Benchmark Invoices)

| Metric | Buggy (v1) | Fixed (v2) | Delta |
| --- | ---: | ---: | ---: |
| Audit Accuracy (Correct Verdicts) | 1/3 (33.3%) | 3/3 (100.0%) | +2 verdicts |
| Total Sentry Spans | 60 | 40 | -33.3% |
| LLM Calls (gen_ai.chat) | 30 | 20 | -33.3% |
| Tool Calls (gen_ai.execute_tool) | 27 | 15 | -44.4% |
| Tool Error Spans (status=error) | 15 | 0 | -100.0% |
| Input Tokens (gen_ai.usage.input_tokens) | 287,902 | 19,648 | -93.2% |
| Output Tokens (gen_ai.usage.output_tokens) | 1,686 | 1,456 | -13.6% |
| Total Tokens | 289,588 | 21,104 | -92.7% |
| Est. Model Cost (gpt-4o-mini list rates) | $0.04420 | $0.00382 | -91.4% |
| Total Agent Latency (ms, simulated sample run) | 4,932.8 ms | 1,227.7 ms | -75.1% |

_Table note: latency rows are simulated (token-proportional LLM sleeps in `llm.py` + fixed 8-42 ms tool sleeps in `tools.py`; off with `--no-latency`) and come from one representative sample run that varies slightly across runs. All other rows are exact and reproducible._

## Per-Invoice Breakdown

| Invoice | Mode | Verdict (Expected) | Overcharge Caught | Spans | LLM Calls | Tool Errors | Input Tokens | Total Tokens | Simulated Latency (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `INV-2026-0841` | `buggy` | `APPROVE` (REJECT, WRONG) | $0.00 / $3,450.00 | 20 | 10 | 5 | 96,335 | 96,895 | 1,902.8 |
| `INV-2026-0841` | `fixed` | `REJECT` (REJECT, PASS) | $3,450.00 / $3,450.00 | 14 | 7 | 0 | 7,512 | 8,073 | 438.9 |
| `INV-2026-0892` | `buggy` | `APPROVE` (REJECT, WRONG) | $0.00 / $2,270.00 | 20 | 10 | 5 | 95,529 | 96,077 | 1,505.8 |
| `INV-2026-0892` | `fixed` | `REJECT` (REJECT, PASS) | $2,270.00 / $2,270.00 | 14 | 7 | 0 | 7,273 | 7,826 | 435.9 |
| `INV-2026-0915` | `buggy` | `APPROVE` (APPROVE, PASS) | $0.00 / $0.00 | 20 | 10 | 5 | 96,038 | 96,616 | 1,524.1 |
| `INV-2026-0915` | `fixed` | `APPROVE` (APPROVE, PASS) | $0.00 / $0.00 | 12 | 6 | 0 | 4,863 | 5,205 | 352.8 |

## Captured Sentry 3.1.0 Envelopes

Each run's exact serialized Sentry SDK 3.1.0 span envelopes (gen_ai.invoke_agent, gen_ai.chat, gen_ai.execute_tool, gen_ai.conversation.id, gen_ai.usage.*) are written locally to `traces/` with local paths and the hostname scrubbed. `traces/` is gitignored; regenerate it with `python -m clauseguard.cli --mode both`.
