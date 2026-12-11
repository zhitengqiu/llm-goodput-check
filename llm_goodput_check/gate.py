"""A/B acceptance gate enforcing a pre-agreed maximum accuracy drop floor."""

from __future__ import annotations

from typing import Any


def evaluate_ab_gate(
    baseline_metrics: dict[str, Any],
    candidate_metrics: dict[str, Any],
    sla_ms: float,
    max_acc_drop_pp: float = 1.0,
    min_goodput_gain_pct: float = 5.0,
    enforce_p95_sla: bool = False,
) -> dict[str, Any]:
    """
    Evaluate whether a candidate passes the FDE acceptance gate vs. baseline.

    Precedence (encoding ICML 2024 LLMCompiler insight):
      1. Accuracy floor: reject if acc_delta_pp < -max_acc_drop_pp
      2. Optional strict tail SLA: reject if enforce_p95_sla and e2e_p95_ms > sla_ms
      3. Goodput improvement: reject if goodput_gain_pct < min_goodput_gain_pct
      4. PASS
    """
    base_acc = float(baseline_metrics["accuracy_pct"])
    cand_acc = float(candidate_metrics["accuracy_pct"])
    acc_delta_pp = round(cand_acc - base_acc, 2)

    base_gp = float(baseline_metrics["goodput_rps"])
    cand_gp = float(candidate_metrics["goodput_rps"])

    if base_gp > 0:
        goodput_gain_pct: float | None = round((cand_gp - base_gp) / base_gp * 100.0, 2)
        improved_enough = goodput_gain_pct >= min_goodput_gain_pct
    else:
        goodput_gain_pct = None if cand_gp > 0 else 0.0
        improved_enough = cand_gp > 0

    base_p95 = baseline_metrics.get("e2e_p95_ms")
    cand_p95 = candidate_metrics.get("e2e_p95_ms")
    if base_p95 and cand_p95:
        p95_change_pct: float | None = round((cand_p95 - base_p95) / base_p95 * 100.0, 2)
    else:
        p95_change_pct = None

    if acc_delta_pp < -max_acc_drop_pp:
        verdict = "REJECTED_ACCURACY_DROP"
        reason = (
            f"Accuracy dropped {acc_delta_pp:+.2f} pp (exceeds max allowed -{max_acc_drop_pp:.2f} pp floor)"
        )
    elif enforce_p95_sla and (cand_p95 is None or cand_p95 > sla_ms):
        verdict = "REJECTED_LATENCY_SLA"
        reason = f"E2E p95 {cand_p95} ms violates strict {sla_ms:.0f} ms SLA"
    elif not improved_enough:
        verdict = "REJECTED_NO_GOODPUT_GAIN"
        gp_txt = f"{goodput_gain_pct:+.2f}%" if goodput_gain_pct is not None else "0.00%"
        reason = f"Goodput gain {gp_txt} is below required +{min_goodput_gain_pct:.2f}% threshold"
    else:
        verdict = "PASS"
        gp_txt = f"{goodput_gain_pct:+.2f}%" if goodput_gain_pct is not None else "from 0 baseline"
        reason = (
            f"Goodput improved {gp_txt} while keeping accuracy delta {acc_delta_pp:+.2f} pp within -{max_acc_drop_pp:.2f} pp floor"
        )

    return {
        "concurrency": candidate_metrics["concurrency"],
        "verdict": verdict,
        "passed": verdict == "PASS",
        "reason": reason,
        "baseline_accuracy_pct": base_acc,
        "candidate_accuracy_pct": cand_acc,
        "accuracy_delta_pp": acc_delta_pp,
        "max_acc_drop_pp": max_acc_drop_pp,
        "baseline_goodput_rps": base_gp,
        "candidate_goodput_rps": cand_gp,
        "goodput_gain_pct": goodput_gain_pct,
        "baseline_e2e_p95_ms": base_p95,
        "candidate_e2e_p95_ms": cand_p95,
        "p95_change_pct": p95_change_pct,
    }


def compare_suites(
    baseline_suite: dict[str, Any],
    candidate_suites: list[dict[str, Any]],
    sla_ms: float,
    max_acc_drop_pp: float = 1.0,
    min_goodput_gain_pct: float = 5.0,
    enforce_p95_sla: bool = False,
) -> list[dict[str, Any]]:
    """Compare one baseline suite against multiple candidates across shared concurrencies."""
    base_by_c = {lv["concurrency"]: lv for lv in baseline_suite.get("levels", [])}
    results: list[dict[str, Any]] = []

    for cand in candidate_suites:
        cand_by_c = {lv["concurrency"]: lv for lv in cand.get("levels", [])}
        shared_c = sorted(set(base_by_c) & set(cand_by_c))
        if not shared_c:
            raise ValueError(
                f"No shared concurrency levels between {baseline_suite['name']} and {cand['name']}"
            )
        per_c = [
            evaluate_ab_gate(
                base_by_c[c],
                cand_by_c[c],
                sla_ms=sla_ms,
                max_acc_drop_pp=max_acc_drop_pp,
                min_goodput_gain_pct=min_goodput_gain_pct,
                enforce_p95_sla=enforce_p95_sla,
            )
            for c in shared_c
        ]
        # Headline gate is the highest shared concurrency level (stress point).
        headline = dict(per_c[-1])
        headline["baseline_name"] = baseline_suite["name"]
        headline["candidate_name"] = cand["name"]
        headline["per_concurrency"] = per_c
        results.append(headline)

    return results
