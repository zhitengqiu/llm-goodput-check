"""Markdown & pure-SVG visual report generators for LLM Goodput checks."""

from __future__ import annotations

from html import escape
from typing import Any


def _fmt_ms(val: float | None) -> str:
    return "—" if val is None else f"{val:.1f}"


def _fmt_gain(val: float | None) -> str:
    if val is None:
        return "+∞ (from 0)"
    return f"{val:+.1f}%"


def render_markdown_report(
    runs: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    sla_ms: float,
    max_acc_drop_pp: float,
) -> str:
    """Render a structured FDE Goodput Diagnostic & A/B Acceptance Markdown report."""
    lines = [
        "# LLM Goodput & Accuracy-Floor Report",
        "",
        f"> **SLA Target**: `<= {sla_ms:.0f} ms` E2E | "
        f"**Pre-agreed Accuracy Floor**: max `-{max_acc_drop_pp:.2f} pp` drop vs. baseline",
        "",
        "## 1. Concurrency Sweep Metrics",
        "",
        "| Suite | Conc | Acc (%) | Within SLA (%) | TTFT p50 (ms) | E2E p50 (ms) | E2E p95 (ms) | E2E p99 (ms) | Raw RPS | Goodput (req/s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for suite in runs:
        for lv in suite.get("levels", []):
            lines.append(
                f"| **{suite['name']}** | c={lv['concurrency']} | {lv['accuracy_pct']:.2f}% | "
                f"{lv['within_sla_pct']:.2f}% | {_fmt_ms(lv['ttft_p50_ms'])} | "
                f"{_fmt_ms(lv['e2e_p50_ms'])} | {_fmt_ms(lv['e2e_p95_ms'])} | "
                f"{_fmt_ms(lv['e2e_p99_ms'])} | {lv['throughput_rps']:.2f} | **{lv['goodput_rps']:.2f}** |"
            )

    if comparisons:
        lines.extend(
            [
                "",
                "## 2. A/B Acceptance Gate Verdicts",
                "",
                "| Candidate (vs Baseline) | Conc | Accuracy Delta | Goodput Gain | E2E p95 Delta | Verdict | Detail |",
                "| :--- | :---: | :---: | :---: | :---: | :--- | :--- |",
            ]
        )
        for comp in comparisons:
            p95_delta = (
                f"{comp['p95_change_pct']:+.1f}%"
                if comp.get("p95_change_pct") is not None
                else "—"
            )
            badge = "✅ PASS" if comp["passed"] else f"❌ {comp['verdict']}"
            lines.append(
                f"| **{comp['candidate_name']}** (`{comp['baseline_name']}`) | "
                f"c={comp['concurrency']} | {comp['accuracy_delta_pp']:+.2f} pp | "
                f"{_fmt_gain(comp['goodput_gain_pct'])} | {p95_delta} | **{badge}** | {comp['reason']} |"
            )

    lines.extend(["", "## 3. Layer Bottleneck Diagnosis", ""])
    for suite in runs:
        diag = suite.get("diagnosis") or {}
        tags = ", ".join(f"`{t}`" for t in diag.get("tags", [])) or "`NONE`"
        lines.append(f"### `{suite['name']}` ({tags})")
        for finding in diag.get("findings", []):
            lines.append(f"- {finding}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _bar_panel(
    x: int,
    y: int,
    w: int,
    h: int,
    panel_title: str,
    unit: str,
    bars: list[tuple[str, float, str, str]],
    y_max: float,
    ref_line: tuple[float, str, str] | None = None,
) -> list[str]:
    """Render one SVG bar chart panel with optional reference line."""
    out: list[str] = []
    out.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" '
        f'fill="#111827" stroke="#1f2937" stroke-width="1.5" />'
    )
    out.append(
        f'<text x="{x + 18}" y="{y + 28}" fill="#f8fafc" font-size="16" '
        f'font-weight="700">{escape(panel_title)}</text>'
    )
    out.append(
        f'<text x="{x + w - 18}" y="{y + 28}" text-anchor="end" fill="#94a3b8" '
        f'font-size="12">{escape(unit)}</text>'
    )

    plot_x = x + 46
    plot_y = y + 54
    plot_w = w - 68
    plot_h = h - 124
    safe_max = max(y_max, 1e-6)

    # Subtle grid lines (0%, 50%, 100%)
    for frac in (0.0, 0.5, 1.0):
        gy = plot_y + plot_h * (1.0 - frac)
        val_lbl = safe_max * frac
        lbl_str = f"{val_lbl:.0f}" if safe_max >= 10 else f"{val_lbl:.1f}"
        out.append(
            f'<line x1="{plot_x}" y1="{gy:.1f}" x2="{plot_x + plot_w}" y2="{gy:.1f}" '
            f'stroke="#1e293b" stroke-width="1" />'
        )
        out.append(
            f'<text x="{plot_x - 8}" y="{gy + 4:.1f}" text-anchor="end" '
            f'fill="#64748b" font-size="11">{lbl_str}</text>'
        )

    count = max(len(bars), 1)
    slot_w = plot_w / count
    bar_w = min(56.0, slot_w * 0.56)

    for idx, (label, value, color, badge) in enumerate(bars):
        bx = plot_x + idx * slot_w + (slot_w - bar_w) / 2.0
        clamped = max(0.0, min(value, safe_max))
        bh = (clamped / safe_max) * plot_h
        by = plot_y + plot_h - bh
        cx = bx + bar_w / 2.0

        out.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(bh, 2.0):.1f}" '
            f'rx="5" fill="{color}" />'
        )
        val_text = f"{value:.2f}" if safe_max < 25 else f"{value:.1f}"
        out.append(
            f'<text x="{cx:.1f}" y="{max(y + 48, by - 7):.1f}" text-anchor="middle" '
            f'fill="#f8fafc" font-size="13" font-weight="700">{escape(val_text)}</text>'
        )
        out.append(
            f'<text x="{cx:.1f}" y="{plot_y + plot_h + 20}" text-anchor="middle" '
            f'fill="#cbd5e1" font-size="11.5" font-weight="600">{escape(label)}</text>'
        )
        if badge:
            pill_fill = (
                "#14532d" if badge == "PASS" else ("#7f1d1d" if "REJECT" in badge else "#334155")
            )
            pill_txt = (
                "#4ade80" if badge == "PASS" else ("#fca5a5" if "REJECT" in badge else "#cbd5e1")
            )
            pw = 62 if "REJECT" in badge else 50
            out.append(
                f'<rect x="{cx - pw / 2:.1f}" y="{plot_y + plot_h + 29}" '
                f'width="{pw}" height="18" rx="4" fill="{pill_fill}" />'
            )
            out.append(
                f'<text x="{cx:.1f}" y="{plot_y + plot_h + 41.5}" text-anchor="middle" '
                f'fill="{pill_txt}" font-size="10" font-weight="700">{escape(badge)}</text>'
            )

    if ref_line is not None:
        ref_val, ref_color, ref_label = ref_line
        if 0 <= ref_val <= safe_max:
            ry = plot_y + plot_h * (1.0 - ref_val / safe_max)
            out.append(
                f'<line x1="{plot_x}" y1="{ry:.1f}" x2="{plot_x + plot_w}" y2="{ry:.1f}" '
                f'stroke="{ref_color}" stroke-width="2" stroke-dasharray="6,4" />'
            )
            lbl_w = max(72, len(ref_label) * 7 + 14)
            pill_y = max(plot_y + 2, ry - 20)
            pill_x = plot_x + plot_w - lbl_w - 2
            out.append(
                f'<rect x="{pill_x:.1f}" y="{pill_y:.1f}" width="{lbl_w}" height="17" '
                f'rx="4" fill="#0b1220" fill-opacity="0.92" stroke="{ref_color}" stroke-width="1" />'
            )
            out.append(
                f'<text x="{pill_x + lbl_w / 2:.1f}" y="{pill_y + 12.2:.1f}" text-anchor="middle" '
                f'fill="{ref_color}" font-size="10.5" font-weight="700">{escape(ref_label)}</text>'
            )

    return out


def _short_label(name: str) -> str:
    mapping = {
        "baseline-pure-llm": "baseline",
        "candidate-fast-unsafe": "fast-unsafe",
        "candidate-harness-opt": "harness-opt",
    }
    if name in mapping:
        return mapping[name]
    return name[:13]


def render_svg_chart(
    runs: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    sla_ms: float,
    max_acc_drop_pp: float,
    title: str = "LLM Goodput & Accuracy-Floor Benchmark",
) -> str:
    """Render a standalone 3-panel pure-SVG summary chart (zero external dependencies)."""
    comp_map = {c["candidate_name"]: c for c in comparisons}
    baseline_name = comparisons[0]["baseline_name"] if comparisons else (runs[0]["name"] if runs else "")

    headline_conc = None
    if comparisons:
        headline_conc = comparisons[0]["concurrency"]
    elif runs and runs[0].get("levels"):
        headline_conc = runs[0]["levels"][-1]["concurrency"]

    items: list[tuple[str, dict[str, Any], str]] = []
    for suite in runs:
        levels = suite.get("levels") or []
        if not levels:
            continue
        lv = next((x for x in levels if x["concurrency"] == headline_conc), levels[-1])
        name = suite["name"]
        if name == baseline_name:
            badge = "BASE"
        elif name in comp_map:
            badge = "PASS" if comp_map[name]["passed"] else "REJECTED"
        else:
            badge = ""
        items.append((name, lv, badge))

    def _color_for(badge: str) -> str:
        if badge == "PASS":
            return "#22c55e"
        if badge == "REJECTED":
            return "#ef4444"
        return "#38bdf8"

    gp_bars = [
        (_short_label(n), float(lv["goodput_rps"]), _color_for(b), b)
        for n, lv, b in items
    ]
    p95_bars = [
        (_short_label(n), float(lv.get("e2e_p95_ms") or 0.0), _color_for(b), b)
        for n, lv, b in items
    ]
    acc_bars = [
        (_short_label(n), float(lv["accuracy_pct"]), _color_for(b), b)
        for n, lv, b in items
    ]

    max_gp = max((v for _, v, _, _ in gp_bars), default=1.0) * 1.22
    max_p95 = max([sla_ms] + [v for _, v, _, _ in p95_bars], default=sla_ms) * 1.18

    base_acc = next((lv["accuracy_pct"] for n, lv, _ in items if n == baseline_name), None)
    floor_ref = None
    if base_acc is not None:
        floor_val = max(0.0, float(base_acc) - max_acc_drop_pp)
        floor_ref = (floor_val, "#ef4444", f"Acc Floor {floor_val:.1f}%")

    conc_txt = f"c={headline_conc}" if headline_conc is not None else "latest"
    subtitle = (
        f"Goodput = Correct & Within SLA (<={sla_ms:.0f}ms) req/s  |  "
        f"Quality Floor: max -{max_acc_drop_pp:.1f} pp drop vs. baseline  |  Concurrency: {conc_txt}"
    )

    svg: list[str] = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="560" viewBox="0 0 1200 560">',
        "<style>text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }</style>",
        '<rect x="0" y="0" width="1200" height="560" fill="#0b1220" />',
        f'<text x="36" y="44" fill="#f8fafc" font-size="24" font-weight="800">{escape(title)}</text>',
        f'<text x="36" y="72" fill="#94a3b8" font-size="13.5">{escape(subtitle)}</text>',
    ]

    svg.extend(
        _bar_panel(
            x=36,
            y=96,
            w=360,
            h=356,
            panel_title="Goodput (Valid & On-Time)",
            unit="req/s (higher = better)",
            bars=gp_bars,
            y_max=max(max_gp, 0.5),
        )
    )
    svg.extend(
        _bar_panel(
            x=420,
            y=96,
            w=360,
            h=356,
            panel_title="E2E p95 Tail Latency",
            unit="ms (lower = better)",
            bars=p95_bars,
            y_max=max(max_p95, 100.0),
            ref_line=(sla_ms, "#f59e0b", f"SLA {sla_ms:.0f}ms"),
        )
    )
    svg.extend(
        _bar_panel(
            x=804,
            y=96,
            w=360,
            h=356,
            panel_title="Task Accuracy",
            unit="% (zero-based scale)",
            bars=acc_bars,
            y_max=114.0,
            ref_line=floor_ref,
        )
    )

    # Bottom verdict strip
    svg.append(
        '<rect x="36" y="472" width="1128" height="64" rx="10" fill="#111827" stroke="#1f2937" stroke-width="1.5" />'
    )
    if comparisons:
        summary_parts = []
        for c in comparisons[:2]:
            status_lbl = "PASS" if c["passed"] else c["verdict"]
            summary_parts.append(
                f"{_short_label(c['candidate_name'])}: {status_lbl} "
                f"(Goodput {_fmt_gain(c['goodput_gain_pct'])}, Acc {c['accuracy_delta_pp']:+.1f}pp)"
            )
        footer_main = "  |  ".join(summary_parts)
    else:
        footer_main = "Single-suite diagnostic snapshot generated by llm-goodput-check."

    svg.append(
        f'<text x="54" y="499" fill="#e2e8f0" font-size="13.5" font-weight="600">{escape(footer_main)}</text>'
    )
    svg.append(
        '<text x="54" y="521" fill="#64748b" font-size="12">'
        "Generated by llm-goodput-check (Python stdlib, zero dependencies) — Agree on the accuracy floor BEFORE tuning latency."
        "</text>"
    )
    svg.append("</svg>")
    return "\n".join(svg) + "\n"
