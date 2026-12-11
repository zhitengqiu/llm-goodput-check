"""Concurrency sweep benchmark runner and layer bottleneck diagnosis."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import time
from typing import Any, Callable

from llm_goodput_check.client import CallResult
from llm_goodput_check.evaluators import evaluate_response


@dataclass(frozen=True)
class ConcurrencyMetrics:
    """Aggregated correctness, tail latency, and Goodput metrics at one concurrency."""

    concurrency: int
    total_requests: int
    ok_requests: int
    error_requests: int
    correct_requests: int
    within_sla_requests: int
    good_requests: int
    wall_time_sec: float
    accuracy_pct: float
    within_sla_pct: float
    good_rate_pct: float
    goodput_rps: float
    throughput_rps: float
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    ttft_p99_ms: float | None
    e2e_p50_ms: float | None
    e2e_p95_ms: float | None
    e2e_p99_ms: float | None


def percentile(values: list[float], q: float) -> float | None:
    """Compute linear-interpolated percentile q in [0, 100]."""
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    pos = (len(ordered) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    val = ordered[lo] * (1.0 - frac) + ordered[hi] * frac
    return round(val, 2)


def aggregate_level_metrics(
    concurrency: int,
    records: list[tuple[dict[str, Any], CallResult, bool, str]],
    wall_time_sec: float,
    sla_ms: float,
) -> ConcurrencyMetrics:
    """Compute Goodput, accuracy, SLA compliance, and latency percentiles."""
    total = len(records)
    ok_results = [res for _, res, _, _ in records if res.ok]
    ok_count = len(ok_results)
    err_count = total - ok_count

    correct_count = sum(1 for _, res, is_correct, _ in records if res.ok and is_correct)
    # Failed / errored calls NEVER count as within SLA or Goodput.
    within_sla_count = sum(
        1 for _, res, _, _ in records if res.ok and res.e2e_ms <= sla_ms
    )
    good_count = sum(
        1
        for _, res, is_correct, _ in records
        if res.ok and is_correct and res.e2e_ms <= sla_ms
    )

    safe_wall = max(wall_time_sec, 1e-9)
    ttfts = [res.ttft_ms for res in ok_results if res.ttft_ms is not None]
    e2es = [res.e2e_ms for res in ok_results]

    return ConcurrencyMetrics(
        concurrency=concurrency,
        total_requests=total,
        ok_requests=ok_count,
        error_requests=err_count,
        correct_requests=correct_count,
        within_sla_requests=within_sla_count,
        good_requests=good_count,
        wall_time_sec=round(safe_wall, 3),
        accuracy_pct=round(correct_count / total * 100.0, 2) if total else 0.0,
        within_sla_pct=round(within_sla_count / total * 100.0, 2) if total else 0.0,
        good_rate_pct=round(good_count / total * 100.0, 2) if total else 0.0,
        goodput_rps=round(good_count / safe_wall, 3),
        throughput_rps=round(ok_count / safe_wall, 3),
        ttft_p50_ms=percentile(ttfts, 50),
        ttft_p95_ms=percentile(ttfts, 95),
        ttft_p99_ms=percentile(ttfts, 99),
        e2e_p50_ms=percentile(e2es, 50),
        e2e_p95_ms=percentile(e2es, 95),
        e2e_p99_ms=percentile(e2es, 99),
    )


def diagnose_suite(levels: list[dict[str, Any]], sla_ms: float) -> dict[str, Any]:
    """Identify whether bottlenecks live in queuing, prefill/IO, decode, or accuracy."""
    if not levels:
        return {"tags": [], "findings": []}

    ordered = sorted(levels, key=lambda x: x["concurrency"])
    low = ordered[0]
    high = ordered[-1]
    tags: list[str] = []
    findings: list[str] = []

    if any(lv["error_requests"] > 0 for lv in ordered):
        tags.append("ERROR_OR_TIMEOUT_SPIKE")
        findings.append(
            "HTTP/timeout errors occurred; check upstream rate limits, retry storms, and request timeouts."
        )

    if high["accuracy_pct"] < 90.0:
        tags.append("ACCURACY_BOTTLENECK")
        findings.append(
            f"Accuracy is {high['accuracy_pct']:.1f}% at c={high['concurrency']}; offload deterministic math/parsing from LLM to harness code."
        )

    if (
        len(ordered) >= 2
        and low.get("e2e_p95_ms")
        and high.get("e2e_p95_ms")
        and low["e2e_p95_ms"] > 0
    ):
        ratio = high["e2e_p95_ms"] / low["e2e_p95_ms"]
        if ratio > 1.6:
            tags.append("QUEUEING_TAIL")
            findings.append(
                f"Tail latency inflated {ratio:.2f}x from c={low['concurrency']} to c={high['concurrency']}; suspect server batching/KV-cache contention or serial pre-fetch."
            )

    ttft_p50 = high.get("ttft_p50_ms")
    e2e_p50 = high.get("e2e_p50_ms")
    if ttft_p50 is not None and e2e_p50 and e2e_p50 > 0:
        ttft_share = ttft_p50 / e2e_p50
        if ttft_share > 0.55:
            tags.append("HIGH_TTFT_PREFILL_OR_IO")
            findings.append(
                f"TTFT accounts for {ttft_share * 100:.0f}% of E2E p50; optimize prompt prefix cache, retrieval parallelism, or prefill size."
            )
        elif ttft_share <= 0.35:
            tags.append("DECODE_BOUND")
            findings.append(
                f"Decode dominates E2E (TTFT is only {ttft_share * 100:.0f}% of p50); enforce concise JSON output or reduce generated tokens."
            )

    if high["e2e_p95_ms"] is not None and high["e2e_p95_ms"] > sla_ms:
        tags.append("SLA_BREACH_P95")
        findings.append(
            f"c={high['concurrency']} E2E p95 ({high['e2e_p95_ms']:.0f}ms) exceeds {sla_ms:.0f}ms SLA target."
        )

    if not tags:
        tags.append("HEALTHY_BALANCED")
        findings.append("Low error rate, accuracy >= 90%, and p95 within SLA.")

    return {"tags": tags, "findings": findings}


def run_suite(
    name: str,
    dataset: list[dict[str, Any]],
    concurrency_levels: list[int],
    sla_ms: float,
    call_fn: Callable[[dict[str, Any]], CallResult],
    repeats: int = 1,
) -> dict[str, Any]:
    """Run all dataset samples across each concurrency level and collect diagnostics."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    work_items = [dict(sample) for _ in range(repeats) for sample in dataset]

    levels_out: list[dict[str, Any]] = []
    sample_failures: list[dict[str, Any]] = []

    for c in concurrency_levels:
        if c < 1:
            raise ValueError("concurrency must be >= 1")
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=c) as pool:
            results = list(pool.map(call_fn, work_items))
        wall_sec = time.perf_counter() - t0

        evaluated: list[tuple[dict[str, Any], CallResult, bool, str]] = []
        for sample, res in zip(work_items, results):
            if res.ok:
                is_correct, reason = evaluate_response(res.text, sample["expected"])
            else:
                is_correct, reason = False, res.error or "request failed"
            evaluated.append((sample, res, is_correct, reason))
            if (not res.ok or not is_correct or res.e2e_ms > sla_ms) and len(sample_failures) < 12:
                sample_failures.append(
                    {
                        "concurrency": c,
                        "sample_id": sample["id"],
                        "ok": res.ok,
                        "correct": is_correct,
                        "e2e_ms": res.e2e_ms,
                        "reason": reason,
                    }
                )

        metrics = aggregate_level_metrics(c, evaluated, wall_sec, sla_ms)
        levels_out.append(asdict(metrics))

    return {
        "schema": "llm-goodput-check/1.0",
        "name": name,
        "sla_ms": sla_ms,
        "dataset_size": len(dataset),
        "repeats": repeats,
        "levels": levels_out,
        "diagnosis": diagnose_suite(levels_out, sla_ms),
        "sample_failures": sample_failures,
    }
