[English](./README.md) | [简体中文](./README_CN.md)

# llm-goodput-check

> **Stop benchmarking tokens/s in a vacuum.**  
> Measure **Goodput** — *requests per second that are both **task-correct** and **within your E2E latency SLA*** — guarded by a pre-agreed **Accuracy-Drop Floor** (`--max-acc-drop-pp`).

Zero-dependency Python 3.10+ CLI (`stdlib` only). Built for LLM application engineers, Forward Deployed Engineers (FDEs), and inference teams who need to pinpoint whether latency lives in **data retrieval, queueing, TTFT prefill, decode, or retry tails** — and prove A/B improvements without silent quality regressions.

![LLM Goodput & Accuracy-Floor Benchmark](./assets/demo_report.svg)

---

## Why Goodput + Accuracy-Drop Gate?

Raw latency and `tokens/s` lie when optimizations silently break correctness:

- **Same base model, huge harness upside**: In the **ICML 2024 LLMCompiler** paper ([Kim et al., PMLR v235](https://proceedings.mlr.press/v235/kim24y.html)), changing orchestration alone on **GPT-3.5-turbo** for Movie Recommendation improved latency from **7.42 s → 5.47 s** while keeping accuracy intact (**77.00% → 77.13%**).
- **The hidden trap**: On **HotpotQA** in the same paper, faster orchestration traded away slight accuracy. An optimization that cuts latency by 40% while dropping task accuracy by 15 pp is a **production regression**, not a win.
- **Engineering rule**: Before touching prompts, caches, or routing, lock two numbers upfront:
  1. **E2E SLA target** (`--sla-ms`)
  2. **Max acceptable accuracy drop** (`--max-acc-drop-pp`, e.g. `1.0` percentage point)

$$
\text{Goodput (req/s)} = \frac{\text{Count}(\text{HTTP OK} \land \text{Task Correct} \land \text{E2E} \le \text{SLA})}{\text{Wall Time (sec)}}
$$

---

## 10-Second Quickstart (Zero API Keys Required)

Run the built-in local OpenAI-compatible SSE mock server to compare three profiles (`baseline-pure-llm`, `candidate-fast-unsafe`, `candidate-harness-opt`) across `c=1,4`:

```bash
git clone https://github.com/zhitengqiu/llm-goodput-check.git
cd llm-goodput-check
python3 -m llm_goodput_check demo
```

What happens in the demo:
- `baseline-pure-llm`: slow prefill + queueing contention + LLM arithmetic slips → fails SLA, low Goodput.
- `candidate-fast-unsafe`: cuts E2E p95 sharply, **but fails rule accuracy** → caught and blocked as **`REJECTED_ACCURACY_DROP`**.
- `candidate-harness-opt`: deterministic arithmetic/parsing offloaded to harness code + parallel I/O → **100% accuracy, flat tail latency, large Goodput gain → `PASS`**.

Outputs `demo_out/report.md`, `demo_out/report.svg`, and `demo_out/summary.json`.

---

## Benchmark Your Own OpenAI-Compatible Endpoint

### 1. Prepare a JSONL dataset (`id`, `prompt`, `expected`)

Supports four deterministic evaluator types (`exact`, `contains`, `regex`, `json_fields`):

```json
{"id": "ret-01", "system": "Return JSON only.", "prompt": "prev_close=100.00 close=104.50 ACME", "expected": {"type": "json_fields", "fields": {"ticker": "ACME", "pct_change": 4.5, "status": "UP"}, "tolerance": 0.02}}
```

See [`examples/sample_dataset.jsonl`](./examples/sample_dataset.jsonl).

### 2. Run Baseline vs. Candidate Sweeps

```bash
export OPENAI_API_KEY="sk-..."

# Baseline (e.g., pure LLM prompt)
python3 -m llm_goodput_check run \
  --base-url https://api.openai.com/v1 \
  --model gpt-4o-mini \
  --name baseline \
  --dataset examples/sample_dataset.jsonl \
  --concurrency 1,4 \
  --sla-ms 1500 \
  --out-dir ./runs

# Candidate (e.g., harness-offloaded or re-orchestrated endpoint)
python3 -m llm_goodput_check run \
  --base-url http://localhost:8000/v1 \
  --model qwen-harness \
  --name candidate \
  --dataset examples/sample_dataset.jsonl \
  --concurrency 1,4 \
  --sla-ms 1500 \
  --out-dir ./runs
```

### 3. Enforce the A/B Acceptance Gate

```bash
python3 -m llm_goodput_check compare \
  --baseline ./runs/run_baseline.json \
  --candidates ./runs/run_candidate.json \
  --sla-ms 1500 \
  --max-acc-drop-pp 1.0 \
  --min-goodput-gain-pct 5.0 \
  --enforce-p95-sla \
  --out-dir ./runs
```

Generates `./runs/report.md`, `./runs/report.svg`, and `./runs/comparison.json`.

---

## Automatic Layer Bottleneck Diagnosis

Every `run` inspects latency ratios and scaling behavior like a kernel performance trace:

| Tag | Trigger Signal | Likely Root Cause & Next Fix |
| :--- | :--- | :--- |
| `QUEUEING_TAIL` | `e2e_p95` inflates `> 1.6x` at higher concurrency | Server batching contention, KV-cache pressure, or serial external API calls |
| `HIGH_TTFT_PREFILL_OR_IO` | `ttft_p50 / e2e_p50 > 55%` | Heavy prompt prefix, missing prompt cache, or blocking RAG/tool pre-fetch |
| `DECODE_BOUND` | `ttft_p50 / e2e_p50 <= 35%` | Verbose output; tighten structured JSON schema / `max_tokens` |
| `ACCURACY_BOTTLENECK` | `accuracy_pct < 90%` | Offload arithmetic, date math, and format checks out of the LLM to code |
| `ERROR_OR_TIMEOUT_SPIKE` | `error_requests > 0` | Rate limits, upstream timeouts, or retry storms (counted as failed Goodput) |

---

## Development & Tests

Zero third-party packages required:

```bash
python3 -m unittest discover -s tests -v
```

---

## Weekend FDE Goodput Audit

Want a reproducible **2-hour A/B Goodput & Accuracy-Floor Audit** on your live OpenAI-compatible pipeline (using desensitized or synthetic test samples)?  
**Open a GitHub Issue** with your target concurrency, SLA threshold, and max allowed accuracy drop.

MIT License — see [LICENSE](./LICENSE).
