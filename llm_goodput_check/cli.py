"""CLI entrypoint for llm-goodput-check (`run`, `compare`, `demo`)."""

from __future__ import annotations

import argparse
from functools import partial
import json
import os
from pathlib import Path
import sys
from typing import Any

from llm_goodput_check.client import call_openai_compat
from llm_goodput_check.evaluators import load_dataset
from llm_goodput_check.gate import compare_suites
from llm_goodput_check.mock_server import MockLLMServer
from llm_goodput_check.report import render_markdown_report, render_svg_chart
from llm_goodput_check.runner import run_suite


def _parse_concurrency(raw: str) -> list[int]:
    vals: list[int] = []
    for part in raw.split(","):
        stripped = part.strip()
        if not stripped:
            continue
        v = int(stripped)
        if v < 1:
            raise ValueError(f"Concurrency must be >= 1, got {v}")
        if v not in vals:
            vals.append(v)
    if not vals:
        raise ValueError("At least one concurrency level is required")
    return sorted(vals)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _write_json(path: Path, data: Any) -> None:
    _write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def _default_sample_dataset() -> Path:
    pkg_dir = Path(__file__).resolve().parent.parent
    candidate = pkg_dir / "examples" / "sample_dataset.jsonl"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Sample dataset not found at {candidate}")


def _cmd_run(args: argparse.Namespace) -> int:
    dataset = load_dataset(Path(args.dataset))
    concs = _parse_concurrency(args.concurrency)
    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    suite_name = args.name or args.model

    def _call(sample: dict[str, Any]) -> Any:
        return call_openai_compat(
            base_url=args.base_url,
            api_key=api_key,
            model=args.model,
            prompt=sample["prompt"],
            sample_id=sample["id"],
            system=sample.get("system"),
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            timeout_sec=args.timeout_sec,
            stream=not args.no_stream,
        )

    suite = run_suite(
        name=suite_name,
        dataset=dataset,
        concurrency_levels=concs,
        sla_ms=args.sla_ms,
        call_fn=_call,
        repeats=args.repeats,
    )

    out_dir = Path(args.out_dir)
    out_json = out_dir / f"run_{suite_name.replace('/', '_')}.json"
    _write_json(out_json, suite)
    md = render_markdown_report([suite], [], args.sla_ms, max_acc_drop_pp=1.0)
    _write_text(out_dir / f"run_{suite_name.replace('/', '_')}.md", md)

    print(f"Saved run JSON: {out_json}")
    for lv in suite["levels"]:
        print(
            f"  [c={lv['concurrency']}] acc={lv['accuracy_pct']:.1f}% "
            f"within_sla={lv['within_sla_pct']:.1f}% p95={lv['e2e_p95_ms']}ms "
            f"goodput={lv['goodput_rps']:.2f} req/s"
        )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    candidates = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.candidates]
    comparisons = compare_suites(
        baseline,
        candidates,
        sla_ms=args.sla_ms,
        max_acc_drop_pp=args.max_acc_drop_pp,
        min_goodput_gain_pct=args.min_goodput_gain_pct,
        enforce_p95_sla=args.enforce_p95_sla,
    )

    runs = [baseline, *candidates]
    out_dir = Path(args.out_dir)
    _write_json(out_dir / "comparison.json", {"comparisons": comparisons})
    _write_text(
        out_dir / "report.md",
        render_markdown_report(runs, comparisons, args.sla_ms, args.max_acc_drop_pp),
    )
    _write_text(
        out_dir / "report.svg",
        render_svg_chart(runs, comparisons, args.sla_ms, args.max_acc_drop_pp),
    )

    for c in comparisons:
        print(
            f"[{c['verdict']}] {c['candidate_name']} @ c={c['concurrency']}: "
            f"goodput={c['goodput_gain_pct']}% acc_delta={c['accuracy_delta_pp']:+.2f}pp"
        )
    print(f"Reports written to: {out_dir}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    dataset_path = Path(args.dataset) if args.dataset else _default_sample_dataset()
    dataset = load_dataset(dataset_path)
    concs = _parse_concurrency(args.concurrency)
    sla_ms = args.sla_ms
    max_drop = args.max_acc_drop_pp

    models = [
        "baseline-pure-llm",
        "candidate-fast-unsafe",
        "candidate-harness-opt",
    ]
    suites: list[dict[str, Any]] = []

    with MockLLMServer(fast_mode=args.fast_mock) as base_url:
        for model in models:
            call_fn = partial(
                _invoke_mock_sample,
                base_url=base_url,
                model=model,
                timeout_sec=10.0,
            )
            suites.append(
                run_suite(
                    name=model,
                    dataset=dataset,
                    concurrency_levels=concs,
                    sla_ms=sla_ms,
                    call_fn=call_fn,
                    repeats=1,
                )
            )

    baseline, *candidates = suites
    comparisons = compare_suites(
        baseline,
        candidates,
        sla_ms=sla_ms,
        max_acc_drop_pp=max_drop,
        min_goodput_gain_pct=args.min_goodput_gain_pct,
        enforce_p95_sla=True,
    )

    out_dir = Path(args.out_dir)
    _write_json(
        out_dir / "summary.json",
        {"sla_ms": sla_ms, "max_acc_drop_pp": max_drop, "runs": suites, "comparisons": comparisons},
    )
    _write_text(out_dir / "report.md", render_markdown_report(suites, comparisons, sla_ms, max_drop))
    _write_text(out_dir / "report.svg", render_svg_chart(suites, comparisons, sla_ms, max_drop))

    print("=== LLM Goodput & Accuracy-Floor Demo ===")
    print(f"SLA Target: <= {sla_ms:.0f} ms | Max Allowed Accuracy Drop: -{max_drop:.1f} pp")
    for s in suites:
        lv = s["levels"][-1]
        print(
            f"  {s['name']:<24} c={lv['concurrency']} acc={lv['accuracy_pct']:>6.2f}% "
            f"p95={lv['e2e_p95_ms']:>6.1f}ms goodput={lv['goodput_rps']:>5.2f} req/s"
        )
    print("\nA/B Acceptance Gate:")
    for c in comparisons:
        print(f"  -> {c['candidate_name']:<24} {c['verdict']} ({c['reason']})")
    print(f"\nArtifacts: {out_dir / 'report.md'} | {out_dir / 'report.svg'}")
    return 0


def _invoke_mock_sample(sample: dict[str, Any], base_url: str, model: str, timeout_sec: float) -> Any:
    return call_openai_compat(
        base_url=base_url,
        api_key="mock-key",
        model=model,
        prompt=sample["prompt"],
        sample_id=sample["id"],
        system=sample.get("system"),
        timeout_sec=timeout_sec,
        stream=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-goodput-check",
        description="Benchmark LLM task accuracy, tail latency, and Goodput with an explicit accuracy-drop gate.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Benchmark a single OpenAI-compatible LLM endpoint")
    p_run.add_argument("--base-url", required=True, help="OpenAI-compatible base URL (e.g. http://localhost:8000/v1)")
    p_run.add_argument("--model", required=True, help="Model name")
    p_run.add_argument("--dataset", required=True, help="Path to JSONL evaluation dataset")
    p_run.add_argument("--concurrency", default="1,4", help="Comma-separated concurrency levels (default: 1,4)")
    p_run.add_argument("--sla-ms", type=float, default=2000.0, help="End-to-end SLA latency threshold in ms")
    p_run.add_argument("--repeats", type=int, default=1, help="Dataset repeat factor per concurrency")
    p_run.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding API key (never printed)")
    p_run.add_argument("--max-tokens", type=int, default=256)
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--timeout-sec", type=float, default=30.0)
    p_run.add_argument("--no-stream", action="store_true", help="Disable SSE streaming (TTFT equals E2E)")
    p_run.add_argument("--name", help="Custom label for this run suite")
    p_run.add_argument("--out-dir", default="goodput_out", help="Output directory")
    p_run.set_defaults(func=_cmd_run)

    p_cmp = sub.add_parser("compare", help="Compare candidate runs against a baseline under the accuracy-drop gate")
    p_cmp.add_argument("--baseline", required=True, help="Baseline run_*.json path")
    p_cmp.add_argument("--candidates", nargs="+", required=True, help="One or more candidate run_*.json paths")
    p_cmp.add_argument("--sla-ms", type=float, default=2000.0, help="SLA latency threshold in ms")
    p_cmp.add_argument("--max-acc-drop-pp", type=float, default=1.0, help="Max allowed accuracy drop in percentage points")
    p_cmp.add_argument("--min-goodput-gain-pct", type=float, default=5.0, help="Min required Goodput improvement percent")
    p_cmp.add_argument("--enforce-p95-sla", action="store_true", help="Also fail gate if candidate E2E p95 exceeds SLA")
    p_cmp.add_argument("--out-dir", default="goodput_out", help="Output directory")
    p_cmp.set_defaults(func=_cmd_compare)

    p_demo = sub.add_parser("demo", help="Run a zero-API-key local SSE demo showcasing Goodput + accuracy-floor gating")
    p_demo.add_argument("--dataset", help="Optional custom JSONL dataset path")
    p_demo.add_argument("--concurrency", default="1,4", help="Concurrency sweep (default: 1,4)")
    p_demo.add_argument("--sla-ms", type=float, default=450.0, help="Demo SLA threshold in ms")
    p_demo.add_argument("--max-acc-drop-pp", type=float, default=1.0, help="Max allowed accuracy drop in percentage points")
    p_demo.add_argument("--min-goodput-gain-pct", type=float, default=5.0)
    p_demo.add_argument("--out-dir", default="demo_out", help="Output directory")
    p_demo.add_argument("--fast-mock", action="store_true", help="Use accelerated mock timings for CI/tests")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
