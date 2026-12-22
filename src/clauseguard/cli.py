"""CLI for running ClauseGuard benchmarks in buggy vs fixed mode and generating RESULTS.md."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sentry_sdk

from clauseguard.agent import ClauseGuardAgent
from clauseguard.data import INVOICES
from clauseguard.tracing import init_sentry, save_envelopes, summarize_spans


def run_benchmark(
    *,
    modes: tuple[str, ...] = ("buggy", "fixed"),
    provider: str = "local",
    model: str = "gpt-4o-mini",
    traces_dir: Path = Path("traces"),
    simulate_latency: bool = True,
    max_steps: int = 12,
) -> dict[str, Any]:
    # Build agents first so a misconfigured provider (e.g. keyless --provider openai) fails
    # loudly before anything runs.
    agents = {
        mode: ClauseGuardAgent(
            mode=mode, provider=provider, model=model, simulate_latency=simulate_latency, max_steps=max_steps
        )
        for mode in modes
    }
    sentry_mode, transport = init_sentry(environment="benchmark")
    results: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}

    for mode in modes:
        agent = agents[mode]
        for invoice_id in INVOICES:
            if transport is not None:
                transport.clear()

            audit = agent.audit_invoice(invoice_id, include_dispute_followup=True)
            sentry_sdk.flush(timeout=5.0)

            spans = transport.drain_spans() if transport is not None else []
            summary = summarize_spans(
                spans,
                mode=mode,
                invoice_id=invoice_id,
                conversation_id=audit.conversation_id,
                model=model,
            )

            trace_file = None
            if transport is not None and transport.envelopes:
                trace_path = traces_dir / f"{mode}_{invoice_id}.json"
                save_envelopes(transport.envelopes, trace_path)
                trace_file = str(trace_path)

            results[mode].append({
                "audit": audit.to_dict(),
                "telemetry": summary.to_dict(),
                "trace_file": trace_file,
            })

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sentry_mode": sentry_mode,
        "provider": provider,
        "model": model,
        "results": results,
    }


OFFLINE_DISCLOSURE = [
    "> **How these numbers were produced (read first).** This is ONE sample run of the deterministic offline",
    "> regression harness (`--provider local`). The tool sequence and verdict logic are scripted in code",
    "> (`agent.py` `_audit_scripted`) so buggy-vs-fixed results reproduce exactly; no model makes decisions here.",
    "> Span, tool-call, error, token and cost figures are exact: token counts are real `tiktoken` counts over the",
    "> serialized prompts, tool definitions and tool payloads.",
    "> **Latency is simulated, not measured inference time:** LLM turns sleep a token-proportional delay",
    "> (`llm.py`: 35 ms + 0.008 ms/input token + 0.12 ms/output token, capped at 450 ms) and every tool call sleeps a",
    "> fixed 8-42 ms (`tools.py`). Run with `--no-latency` to turn both off. Because the sleeps also include real",
    "> scheduler overhead, millisecond figures vary slightly from run to run; treat them as a representative sample.",
]

LIVE_DISCLOSURE = [
    "> **How these numbers were produced.** Live run (`--provider openai`): the model chose every tool call and",
    "> filed its own verdict (`agent.py` `_audit_live`). Token counts come from the provider's `usage` field and",
    "> latency is real end-to-end time (model inference + network + tools). Live results vary between runs.",
]


def write_results_markdown(report: dict[str, Any], out_path: Path) -> None:
    buggy_runs = report["results"].get("buggy", [])
    fixed_runs = report["results"].get("fixed", [])

    def _agg(runs: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "runs": len(runs),
            "correct": sum(1 for r in runs if r["audit"]["verdict_correct"]),
            "spans": sum(r["telemetry"]["total_spans"] for r in runs),
            "llm_calls": sum(r["telemetry"]["llm_spans"] for r in runs),
            "tool_calls": sum(r["telemetry"]["tool_spans"] for r in runs),
            "tool_errors": sum(r["telemetry"]["tool_error_spans"] for r in runs),
            "input_tokens": sum(r["telemetry"]["input_tokens"] for r in runs),
            "output_tokens": sum(r["telemetry"]["output_tokens"] for r in runs),
            "total_tokens": sum(r["telemetry"]["total_tokens"] for r in runs),
            "cost_usd": sum(r["telemetry"]["estimated_cost_usd"] for r in runs),
            "duration_ms": sum(r["telemetry"]["total_duration_ms"] for r in runs),
        }

    b = _agg(buggy_runs)
    f = _agg(fixed_runs)

    def _pct_change(old: float, new: float) -> str:
        if old == 0:
            return "n/a"
        delta = ((new - old) / old) * 100.0
        return f"{delta:+.1f}%"

    offline = report["provider"] == "local"
    latency_label = "Total Agent Latency (ms, simulated sample run)" if offline else "Total Agent Latency (ms, live)"
    lines = [
        "# ClauseGuard — Sentry Agent Tracing Benchmark Results ("
        + ("offline deterministic harness, sample run" if offline else "live model run")
        + ")",
        "",
        *(OFFLINE_DISCLOSURE if offline else LIVE_DISCLOSURE),
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Sentry SDK:** `sentry-sdk=={sentry_sdk.VERSION}` (`{report['sentry_mode']}`)",
        f"- **LLM Provider / Reference Model:** `{report['provider']}` / `{report['model']}` (exact `tiktoken` counts on real serialized prompts & tool payloads)",
        "",
        "## Aggregate Before vs. After (All 3 Benchmark Invoices)",
        "",
        "| Metric | Buggy (v1) | Fixed (v2) | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| Audit Accuracy (Correct Verdicts) | {b['correct']}/{b['runs']} ({b['correct']/b['runs']*100:.1f}%) | {f['correct']}/{f['runs']} ({f['correct']/f['runs']*100:.1f}%) | +{f['correct']-b['correct']} verdicts |",
        f"| Total Sentry Spans | {b['spans']} | {f['spans']} | {_pct_change(b['spans'], f['spans'])} |",
        f"| LLM Calls (gen_ai.chat) | {b['llm_calls']} | {f['llm_calls']} | {_pct_change(b['llm_calls'], f['llm_calls'])} |",
        f"| Tool Calls (gen_ai.execute_tool) | {b['tool_calls']} | {f['tool_calls']} | {_pct_change(b['tool_calls'], f['tool_calls'])} |",
        f"| Tool Error Spans (status=error) | {b['tool_errors']} | {f['tool_errors']} | {_pct_change(b['tool_errors'], f['tool_errors'])} |",
        f"| Input Tokens (gen_ai.usage.input_tokens) | {b['input_tokens']:,} | {f['input_tokens']:,} | {_pct_change(b['input_tokens'], f['input_tokens'])} |",
        f"| Output Tokens (gen_ai.usage.output_tokens) | {b['output_tokens']:,} | {f['output_tokens']:,} | {_pct_change(b['output_tokens'], f['output_tokens'])} |",
        f"| Total Tokens | {b['total_tokens']:,} | {f['total_tokens']:,} | {_pct_change(b['total_tokens'], f['total_tokens'])} |",
        f"| Est. Model Cost ({report['model']} list rates) | ${b['cost_usd']:.5f} | ${f['cost_usd']:.5f} | {_pct_change(b['cost_usd'], f['cost_usd'])} |",
        f"| {latency_label} | {b['duration_ms']:,.1f} ms | {f['duration_ms']:,.1f} ms | {_pct_change(b['duration_ms'], f['duration_ms'])} |",
        "",
        (
            "_Table note: latency rows are simulated (token-proportional LLM sleeps in `llm.py` + fixed 8-42 ms tool "
            "sleeps in `tools.py`; off with `--no-latency`) and come from one representative sample run that varies "
            "slightly across runs. All other rows are exact and reproducible._"
            if offline
            else "_Table note: latency rows are real wall-clock time from a live model run and vary between runs._"
        ),
        "",
        "## Per-Invoice Breakdown",
        "",
        "| Invoice | Mode | Verdict (Expected) | Overcharge Caught | Spans | LLM Calls | Tool Errors | Input Tokens | Total Tokens | "
        + ("Simulated Latency (ms)" if offline else "Latency (ms)")
        + " |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for inv_id in INVOICES:
        for mode_label, runs in (("buggy", buggy_runs), ("fixed", fixed_runs)):
            rec = next(r for r in runs if r["audit"]["invoice_id"] == inv_id)
            a = rec["audit"]
            t = rec["telemetry"]
            mark = "PASS" if a["verdict_correct"] else "WRONG"
            lines.append(
                f"| `{inv_id}` | `{mode_label}` | `{a['verdict']}` ({a['expected_verdict']}, {mark}) | "
                f"${a['overcharge_usd']:,.2f} / ${a['expected_overcharge_usd']:,.2f} | "
                f"{t['total_spans']} | {t['llm_spans']} | {t['tool_error_spans']} | "
                f"{t['input_tokens']:,} | {t['total_tokens']:,} | {t['total_duration_ms']:,.1f} |"
            )

    lines.extend([
        "",
        "## Captured Sentry 3.1.0 Envelopes",
        "",
        "Each run's exact serialized Sentry SDK 3.1.0 span envelopes (gen_ai.invoke_agent, gen_ai.chat, gen_ai.execute_tool, gen_ai.conversation.id, gen_ai.usage.*) are written locally to `traces/` with local paths and the hostname scrubbed. `traces/` is gitignored; regenerate it with `python -m clauseguard.cli --mode both`.",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="ClauseGuard — Sentry Agent Tracing CLI")
    parser.add_argument("--mode", choices=["buggy", "fixed", "both"], default="both")
    parser.add_argument("--provider", choices=["local", "openai"], default="local")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--traces-dir", default="traces")
    parser.add_argument("--results-md", default="RESULTS.md")
    parser.add_argument(
        "--no-latency",
        action="store_true",
        help="Disable the simulated offline latency (token-proportional LLM sleeps + fixed 8-42 ms tool sleeps).",
    )
    parser.add_argument("--max-steps", type=int, default=12, help="Max model turns per audit in live mode.")
    args = parser.parse_args()

    modes = ("buggy", "fixed") if args.mode == "both" else (args.mode,)
    try:
        report = run_benchmark(
            modes=modes,
            provider=args.provider,
            model=args.model,
            traces_dir=Path(args.traces_dir),
            simulate_latency=not args.no_latency,
            max_steps=args.max_steps,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.mode == "both":
        write_results_markdown(report, Path(args.results_md))
    print(json.dumps({
        "sentry_mode": report["sentry_mode"],
        "modes": list(modes),
        "results_md": args.results_md if args.mode == "both" else None,
    }, indent=2))


if __name__ == "__main__":
    main()
