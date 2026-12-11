"""Zero-dependency OpenAI-compatible HTTP / SSE client with TTFT & E2E timing."""

from __future__ import annotations

from dataclasses import dataclass
import json
import time
from typing import Any
import urllib.error
import urllib.request


@dataclass(frozen=True)
class CallResult:
    """Single inference call outcome including TTFT and E2E timings."""

    sample_id: str
    ok: bool
    text: str
    ttft_ms: float | None
    e2e_ms: float
    output_chars: int
    error: str | None = None
    http_status: int | None = None


def resolve_completions_url(base_url: str) -> str:
    """Normalize a base URL into an OpenAI-compatible `/chat/completions` URL."""
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    return f"{cleaned}/chat/completions"


def _extract_non_stream_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content
    return str(choices[0].get("text") or "")


def call_openai_compat(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    sample_id: str = "sample",
    system: str | None = None,
    max_tokens: int = 256,
    temperature: float = 0.0,
    timeout_sec: float = 30.0,
    stream: bool = True,
    extra_headers: dict[str, str] | None = None,
) -> CallResult:
    """Execute one OpenAI-compatible chat completion request and measure TTFT + E2E."""
    url = resolve_completions_url(base_url)
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
        }
    ).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    t_start = time.perf_counter()

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status = getattr(resp, "status", 200)
            content_type = (resp.headers.get("Content-Type") or "").lower()

            if not stream or ("application/json" in content_type and "text/event-stream" not in content_type):
                raw = resp.read().decode("utf-8", errors="replace")
                payload = json.loads(raw)
                text = _extract_non_stream_text(payload)
                e2e_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                return CallResult(
                    sample_id=sample_id,
                    ok=True,
                    text=text,
                    ttft_ms=e2e_ms,
                    e2e_ms=e2e_ms,
                    output_chars=len(text),
                    http_status=status,
                )

            chunks: list[str] = []
            ttft_ms: float | None = None
            raw_non_sse_lines: list[str] = []

            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if line.startswith("data:"):
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    token = delta.get("content")
                    if token is None:
                        token = (choices[0].get("message") or {}).get("content")
                    if isinstance(token, str) and token:
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                        chunks.append(token)
                elif line.startswith("{"):
                    raw_non_sse_lines.append(line)

            if not chunks and raw_non_sse_lines:
                payload = json.loads("".join(raw_non_sse_lines))
                text = _extract_non_stream_text(payload)
                e2e_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                return CallResult(
                    sample_id=sample_id,
                    ok=True,
                    text=text,
                    ttft_ms=e2e_ms,
                    e2e_ms=e2e_ms,
                    output_chars=len(text),
                    http_status=status,
                )

            text = "".join(chunks)
            e2e_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            if ttft_ms is None:
                ttft_ms = e2e_ms
            return CallResult(
                sample_id=sample_id,
                ok=True,
                text=text,
                ttft_ms=ttft_ms,
                e2e_ms=e2e_ms,
                output_chars=len(text),
                http_status=status,
            )

    except urllib.error.HTTPError as exc:
        e2e_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return CallResult(
            sample_id=sample_id,
            ok=False,
            text="",
            ttft_ms=None,
            e2e_ms=e2e_ms,
            output_chars=0,
            error=f"HTTP {exc.code}: {exc.reason}",
            http_status=exc.code,
        )
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        e2e_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return CallResult(
            sample_id=sample_id,
            ok=False,
            text="",
            ttft_ms=None,
            e2e_ms=e2e_ms,
            output_chars=0,
            error=f"{type(exc).__name__}: {exc}",
        )
