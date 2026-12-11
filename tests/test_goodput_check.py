"""Comprehensive unit and live-mock integration tests for llm-goodput-check."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from llm_goodput_check.cli import main as cli_main
from llm_goodput_check.client import CallResult, call_openai_compat, resolve_completions_url
from llm_goodput_check.evaluators import evaluate_response, load_dataset
from llm_goodput_check.gate import evaluate_ab_gate
from llm_goodput_check.mock_server import MockLLMServer
from llm_goodput_check.report import render_markdown_report, render_svg_chart
from llm_goodput_check.runner import aggregate_level_metrics, percentile


class EvaluatorsTest(unittest.TestCase):
    def test_exact_contains_regex_and_json_fields(self) -> None:
        ok, _ = evaluate_response("  breach ", {"type": "exact", "value": "BREACH"})
        self.assertTrue(ok)
        ok, _ = evaluate_response("OK", {"type": "exact", "value": "BREACH"})
        self.assertFalse(ok)

        ok, _ = evaluate_response(
            "ORDER=ORD-10 TOTAL=42.00",
            {"type": "contains", "values": ["ORDER=ORD-10", "TOTAL=42.00"]},
        )
        self.assertTrue(ok)
        ok, _ = evaluate_response(
            "ORDER=ORD-10",
            {"type": "contains", "values": ["ORDER=ORD-10", "TOTAL=42.00"]},
        )
        self.assertFalse(ok)

        ok, _ = evaluate_response("Answer -> LABEL: MULTI_DAY", {"type": "regex", "pattern": r"LABEL:\s*MULTI_DAY\b"})
        self.assertTrue(ok)
        ok, _ = evaluate_response("LABEL: SINGLE_DAY", {"type": "regex", "pattern": r"LABEL:\s*MULTI_DAY\b"})
        self.assertFalse(ok)

        fenced = 'Sure:\n```json\n{"ticker": "ACME", "pct_change": 4.505, "retryable": true}\n```'
        ok, _ = evaluate_response(
            fenced,
            {"type": "json_fields", "fields": {"ticker": "acme", "pct_change": 4.5, "retryable": True}, "tolerance": 0.02},
        )
        self.assertTrue(ok)

        # bool must not silently compare equal to int 1/0
        ok, _ = evaluate_response(
            '{"retryable": 1}',
            {"type": "json_fields", "fields": {"retryable": True}},
        )
        self.assertFalse(ok)


class MetricsMathTest(unittest.TestCase):
    def test_percentile_and_goodput_failure_penalties(self) -> None:
        self.assertIsNone(percentile([], 95))
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0], 50), 25.0)

        sample = {"id": "s1", "prompt": "p", "expected": {"type": "exact", "value": "OK"}}
        records = [
            (sample, CallResult("s1", True, "OK", 20.0, 100.0, 2), True, "ok"),
            (sample, CallResult("s2", True, "BAD", 25.0, 110.0, 3), False, "wrong"),
            (sample, CallResult("s3", True, "OK", 30.0, 500.0, 2), True, "ok"),  # breaches 200ms SLA
            (sample, CallResult("s4", False, "", None, 50.0, 0, error="HTTP 500"), False, "HTTP 500"),
        ]
        m = aggregate_level_metrics(concurrency=2, records=records, wall_time_sec=0.5, sla_ms=200.0)
        self.assertEqual(m.total_requests, 4)
        self.assertEqual(m.ok_requests, 3)
        self.assertEqual(m.error_requests, 1)
        self.assertEqual(m.correct_requests, 2)
        # Only ok requests <= 200ms count (s4 failed at 50ms and must NOT count)
        self.assertEqual(m.within_sla_requests, 2)
        self.assertEqual(m.good_requests, 1)
        self.assertEqual(m.accuracy_pct, 50.0)
        self.assertEqual(m.goodput_rps, 2.0)


class AcceptanceGateTest(unittest.TestCase):
    def test_icml_llmcompiler_movie_rec_passes(self) -> None:
        # Movie Rec: 77.00% -> 77.13%, faster latency, higher Goodput -> PASS
        base = {"concurrency": 4, "accuracy_pct": 77.00, "goodput_rps": 1.20, "e2e_p95_ms": 7420.0}
        cand = {"concurrency": 4, "accuracy_pct": 77.13, "goodput_rps": 1.85, "e2e_p95_ms": 5470.0}
        res = evaluate_ab_gate(base, cand, sla_ms=8000.0, max_acc_drop_pp=1.0, enforce_p95_sla=True)
        self.assertEqual(res["verdict"], "PASS")
        self.assertTrue(res["passed"])

    def test_hotpotqa_style_accuracy_drop_rejected(self) -> None:
        # Faster & higher goodput candidate drops accuracy past pre-agreed 1.0 pp floor -> REJECTED
        base = {"concurrency": 4, "accuracy_pct": 83.33, "goodput_rps": 1.50, "e2e_p95_ms": 700.0}
        cand = {"concurrency": 4, "accuracy_pct": 78.00, "goodput_rps": 3.50, "e2e_p95_ms": 220.0}
        res = evaluate_ab_gate(base, cand, sla_ms=450.0, max_acc_drop_pp=1.0, enforce_p95_sla=True)
        self.assertEqual(res["verdict"], "REJECTED_ACCURACY_DROP")
        self.assertFalse(res["passed"])

    def test_sla_and_no_goodput_gain_rejections(self) -> None:
        base = {"concurrency": 4, "accuracy_pct": 90.0, "goodput_rps": 2.0, "e2e_p95_ms": 400.0}
        slow = {"concurrency": 4, "accuracy_pct": 90.0, "goodput_rps": 2.4, "e2e_p95_ms": 600.0}
        res_sla = evaluate_ab_gate(base, slow, sla_ms=450.0, max_acc_drop_pp=1.0, enforce_p95_sla=True)
        self.assertEqual(res_sla["verdict"], "REJECTED_LATENCY_SLA")

        flat = {"concurrency": 4, "accuracy_pct": 90.0, "goodput_rps": 2.05, "e2e_p95_ms": 380.0}
        res_flat = evaluate_ab_gate(base, flat, sla_ms=450.0, min_goodput_gain_pct=5.0)
        self.assertEqual(res_flat["verdict"], "REJECTED_NO_GOODPUT_GAIN")


class LiveMockE2ETest(unittest.TestCase):
    def test_url_resolution_and_sse_streaming(self) -> None:
        self.assertEqual(resolve_completions_url("http://localhost:8000/v1/"), "http://localhost:8000/v1/chat/completions")
        self.assertEqual(
            resolve_completions_url("http://localhost:8000/v1/chat/completions"),
            "http://localhost:8000/v1/chat/completions",
        )
        with MockLLMServer(fast_mode=True) as base_url:
            res = call_openai_compat(
                base_url=base_url,
                api_key="test",
                model="candidate-harness-opt",
                prompt='Compute the 1-day percentage return from prev_close=100.00 to close=104.50 for ticker ACME.',
                stream=True,
            )
            self.assertTrue(res.ok, res.error)
            self.assertIsNotNone(res.ttft_ms)
            self.assertLessEqual(res.ttft_ms, res.e2e_ms)
            self.assertIn("ACME", res.text)

    def test_cli_demo_generates_valid_reports_and_svg(self) -> None:
        dataset_path = Path(__file__).resolve().parents[1] / "examples" / "sample_dataset.jsonl"
        samples = load_dataset(dataset_path)
        self.assertEqual(len(samples), 12)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "demo_out"
            rc = cli_main([
                "demo",
                "--concurrency", "1,4",
                "--sla-ms", "120",
                "--max-acc-drop-pp", "1.0",
                "--out-dir", str(out_dir),
                "--fast-mock",
            ])
            self.assertEqual(rc, 0)

            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            for run in summary["runs"]:
                for lv in run["levels"]:
                    self.assertEqual(lv["error_requests"], 0, f"Unexpected HTTP errors in {run['name']}")
            by_name = {r["name"]: r for r in summary["runs"]}
            self.assertEqual(by_name["candidate-harness-opt"]["levels"][-1]["accuracy_pct"], 100.0)
            verdicts = {c["candidate_name"]: c["verdict"] for c in summary["comparisons"]}
            self.assertEqual(verdicts["candidate-fast-unsafe"], "REJECTED_ACCURACY_DROP")
            self.assertEqual(verdicts["candidate-harness-opt"], "PASS")

            md_text = (out_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("REJECTED_ACCURACY_DROP", md_text)
            self.assertIn("candidate-harness-opt", md_text)

            svg_text = (out_dir / "report.svg").read_text(encoding="utf-8")
            root = ET.fromstring(svg_text)
            self.assertTrue(root.tag.endswith("svg"))

    def test_cli_run_and_compare_end_to_end(self) -> None:
        dataset_path = Path(__file__).resolve().parents[1] / "examples" / "sample_dataset.jsonl"
        with MockLLMServer(fast_mode=True) as base_url, tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "runs"
            self.assertEqual(
                cli_main([
                    "run", "--base-url", base_url, "--model", "baseline-pure-llm",
                    "--dataset", str(dataset_path), "--concurrency", "1,2",
                    "--sla-ms", "120", "--out-dir", str(out_dir), "--name", "baseline",
                ]),
                0,
            )
            self.assertEqual(
                cli_main([
                    "run", "--base-url", base_url, "--model", "candidate-harness-opt",
                    "--dataset", str(dataset_path), "--concurrency", "1,2",
                    "--sla-ms", "120", "--out-dir", str(out_dir), "--name", "candidate",
                ]),
                0,
            )
            self.assertEqual(
                cli_main([
                    "compare",
                    "--baseline", str(out_dir / "run_baseline.json"),
                    "--candidates", str(out_dir / "run_candidate.json"),
                    "--sla-ms", "120", "--max-acc-drop-pp", "1.0",
                    "--enforce-p95-sla", "--out-dir", str(out_dir),
                ]),
                0,
            )
            cmp_json = json.loads((out_dir / "comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(cmp_json["comparisons"][0]["verdict"], "PASS")
            ET.fromstring((out_dir / "report.svg").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
