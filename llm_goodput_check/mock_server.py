"""Local OpenAI-compatible SSE mock server for zero-API-key demo & tests."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import threading
import time
from typing import Any


def _solve_prompt_deterministically(prompt: str, model: str) -> str:
    """Compute answers for example prompts, simulating realistic model failure modes."""
    # Return percentage tasks (ret-01 .. ret-04)
    m_ret = re.search(
        r"prev_close=([0-9.]+)\s+to\s+close=([0-9.]+)\s+for\s+ticker\s+([A-Z0-9_-]+)",
        prompt,
    )
    if m_ret:
        prev_c = float(m_ret.group(1))
        curr_c = float(m_ret.group(2))
        ticker = m_ret.group(3)
        pct = round((curr_c - prev_c) / prev_c * 100.0, 2)
        status = "UP" if pct >= 0 else "DOWN"

        # baseline-pure-llm occasionally slips on non-round LLM arithmetic (ORION / APEX)
        if model == "baseline-pure-llm" and ticker in {"ORION"}:
            pct = 4.65
        # candidate-fast-unsafe cuts corners & hallucinates signs/decimals
        if model == "candidate-fast-unsafe" and ticker in {"ORION", "APEX"}:
            pct = 12.5
            status = "UP"
        return json.dumps({"ticker": ticker, "pct_change": pct, "status": status})

    # SLA checks (sla-05 .. sla-08)
    m_lat = re.search(r"latency is ([0-9.]+) ms and SLA threshold is ([0-9.]+) ms", prompt)
    if m_lat:
        val, limit = float(m_lat.group(1)), float(m_lat.group(2))
        if model == "candidate-fast-unsafe" and val < limit:
            return "BREACH"
        return "BREACH" if val > limit else "OK"

    m_err = re.search(r"error_rate is ([0-9.]+)% and max_error_rate is ([0-9.]+)%", prompt)
    if m_err:
        val, limit = float(m_err.group(1)), float(m_err.group(2))
        if model == "baseline-pure-llm" and val > limit:
            return "OK"
        return "BREACH" if val > limit else "OK"

    # Log parsing (log-09 .. log-10)
    m_log = re.search(
        r"node=([a-zA-Z0-9_-]+)\s+event=\S+\s+code=(\d+)\s+retryable=(true|false)",
        prompt,
    )
    if m_log:
        node = m_log.group(1)
        code = int(m_log.group(2))
        retryable = m_log.group(3) == "true"
        if model == "candidate-fast-unsafe" and node == "core-07":
            return "node=core-07 code=429 retryable=true"  # breaks JSON format
        return json.dumps({"node": node, "code": code, "retryable": retryable})

    # Arithmetic total (sum-11)
    m_sum = re.search(
        r"Order\s+([A-Z0-9-]+)\s+items:\s+subtotal=([0-9]+(?:\.[0-9]+)?),\s+shipping=([0-9]+(?:\.[0-9]+)?),\s+discount=([0-9]+(?:\.[0-9]+)?)",
        prompt,
    )
    if m_sum:
        order_id = m_sum.group(1)
        total = float(m_sum.group(2)) + float(m_sum.group(3)) - float(m_sum.group(4))
        if model == "candidate-fast-unsafe":
            total += 20.0  # forgets discount when truncated
        return f"ORDER={order_id} TOTAL={total:.2f}"

    # Date gap rule (rgx-12)
    m_gap = re.search(r"gap_days=(\d+)\s+\(threshold<=(\d+)\)", prompt)
    if m_gap:
        gap, thr = int(m_gap.group(1)), int(m_gap.group(2))
        choice = "MULTI_DAY" if gap > thr else "SINGLE_DAY"
        if model == "baseline-pure-llm":
            return "LABEL: MULTI_DAY"
        return f"LABEL: {choice}"

    return "OK"


class MockLLMServer:
    """In-process OpenAI-compatible SSE server with configurable latency profiles."""

    def __init__(self, fast_mode: bool = False) -> None:
        self.fast_mode = fast_mode
        self._lock = threading.Lock()
        self._inflight = 0
        self._seq = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _timings_for(self, model: str) -> tuple[float, float]:
        """Return (ttft_sec, decode_sec) scaled by concurrency and fast_mode."""
        with self._lock:
            inflight = self._inflight
            self._seq += 1
            seq = self._seq

        scale = 0.2 if self.fast_mode else 1.0
        if model == "baseline-pure-llm":
            # Every 3rd sample stays slightly faster; others suffer prefill/IO + queueing tail.
            if seq % 3 == 1:
                ttft = 0.12 + 0.03 * max(0, inflight - 1)
                decode = 0.14 + 0.02 * max(0, inflight - 1)
            else:
                ttft = 0.26 + 0.06 * max(0, inflight - 1)
                decode = 0.28 + 0.05 * max(0, inflight - 1)
        elif model == "candidate-fast-unsafe":
            ttft = 0.065 + 0.01 * max(0, inflight - 1)
            decode = 0.085 + 0.01 * max(0, inflight - 1)
        else:
            # candidate-harness-opt: code offload + parallel IO -> flat low tail latency
            ttft = 0.06 + 0.008 * max(0, inflight - 1)
            decode = 0.08 + 0.008 * max(0, inflight - 1)
        return ttft * scale, decode * scale

    def start(self) -> str:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                if not self.path.endswith("/chat/completions"):
                    self.send_error(404, "Not found")
                    return
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                try:
                    req = json.loads(raw)
                except json.JSONDecodeError:
                    self.send_error(400, "Invalid JSON")
                    return

                model = str(req.get("model") or "candidate-harness-opt")
                messages = req.get("messages") or []
                prompt = ""
                for msg in reversed(messages):
                    if msg.get("role") == "user":
                        prompt = str(msg.get("content") or "")
                        break
                stream = bool(req.get("stream", False))

                with parent._lock:
                    parent._inflight += 1
                try:
                    ttft_sec, decode_sec = parent._timings_for(model)
                    text = _solve_prompt_deterministically(prompt, model)
                    time.sleep(ttft_sec)

                    if not stream:
                        time.sleep(decode_sec)
                        body = json.dumps(
                            {
                                "id": "mock-cmpl",
                                "object": "chat.completion",
                                "model": model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {"role": "assistant", "content": text},
                                        "finish_reason": "stop",
                                    }
                                ],
                            }
                        ).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        self.wfile.flush()
                        return

                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    mid = max(1, len(text) // 2)
                    parts = [text[:mid], text[mid:]] if len(text) > 1 else [text]
                    for idx, chunk in enumerate(parts):
                        if idx > 0 and decode_sec > 0:
                            time.sleep(decode_sec)
                        if not chunk:
                            continue
                        evt = {
                            "id": "mock-cmpl",
                            "object": "chat.completion.chunk",
                            "model": model,
                            "choices": [{"index": 0, "delta": {"content": chunk}}],
                        }
                        line = f"data: {json.dumps(evt)}\n\n".encode("utf-8")
                        self.wfile.write(line)
                        self.wfile.flush()

                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                finally:
                    with parent._lock:
                        parent._inflight -= 1

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        host, port = self._server.server_address
        return f"http://{host}:{port}/v1"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> str:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
