[English](./README.md) | [简体中文](./README_CN.md)

# llm-goodput-check

> **别再孤立地只看 `tokens/s` 了。**  
> 用系统性能工程视角评测大模型系统：**Goodput = 每秒既答对任务、又在端到端 SLA 时限内完成的请求数**，并用书面化的**最大允许掉分红线（`--max-acc-drop-pp`）**卡死“伪提速”。

100% Python 标准库（3.10+，**零第三方依赖**）。帮你像做内核性能定位一样分清瓶颈到底卡在**取数 I/O、并发排队、首字 Prefill（TTFT）、吐字 Decode，还是格式/算术幻觉**，并用客观 A/B 门禁证明优化效果。

![LLM Goodput & Accuracy-Floor Benchmark](./assets/demo_report.svg)

---

## 为什么要测「Goodput + 最大掉分红线」？

只看吐字速度或平均延迟，极易掉进“靠截断提示词/牺牲准确率换速度”的假优化陷阱：

- **同基模、改编排就能同时优化指标**：**ICML 2024 LLMCompiler**（[Kim et al., PMLR v235](https://proceedings.mlr.press/v235/kim24y.html)）实测，用同一个 `GPT-3.5-turbo` 跑电影推荐，仅调整工具调用编排就把延迟从 **7.42 s 降到 5.47 s**，且准确率保住并微升（**77.00% → 77.13%**）。
- **必须先签“允许掉多少分”**：同一篇论文的 **HotpotQA** 场景则是提速但略微掉分。因此，真正在做工程交付与 FDE 验收时，**先锁定 SLA 延迟上限和最大允许掉分红线，再谈提速多少**。

> **Goodput（有效吞吐）= 同时满足 `HTTP 成功` ∧ `规则评测答对` ∧ `E2E <= SLA` 的请求数 ÷ 总墙钟耗时（req/s）**

---

## 10 秒零成本体验（无需 API Key）

内置标准库 OpenAI SSE 模拟服务端，在 `c=1,4` 两档并发下自动对比三条路线（`baseline-pure-llm`、`candidate-fast-unsafe`、`candidate-harness-opt`）：

```bash
git clone https://github.com/zhitengqiu/llm-goodput-check.git
cd llm-goodput-check
python3 -m llm_goodput_check demo
```

演示结果一目了然：
- `baseline-pure-llm`：纯模型硬算 + 串行 I/O + 并发排队尾延迟 → 超出 SLA，Goodput 低；
- `candidate-fast-unsafe`：延迟降得极快，**但准确率跌破预设红线** → 被门禁直接拦下并判定 **`REJECTED_ACCURACY_DROP`**；
- `candidate-harness-opt`：将算术/日期/格式校验剥离给确定性代码（Harness）+ 并行取数 → **正确率 100%、p95 延迟大幅下降、Goodput 翻倍 → `PASS`**。

运行后自动生成 `demo_out/report.md`、`demo_out/report.svg` 和 `demo_out/summary.json`。

---

## 接入真实 OpenAI 兼容接口（两步压测 + A/B 门禁）

### 1. 准备脱敏评测集（JSONL）

原生支持 `exact`、`contains`、`regex`、`json_fields` 四类确定性判题规则（样本示例见 [`examples/sample_dataset.jsonl`](./examples/sample_dataset.jsonl)）。

### 2. 分别跑基线与优化版两档并发

```bash
export OPENAI_API_KEY="sk-..."

python3 -m llm_goodput_check run \
  --base-url https://api.openai.com/v1 \
  --model gpt-4o-mini \
  --name baseline \
  --dataset examples/sample_dataset.jsonl \
  --concurrency 1,4 \
  --sla-ms 1500 \
  --out-dir ./runs

python3 -m llm_goodput_check run \
  --base-url http://localhost:8000/v1 \
  --model qwen-harness \
  --name candidate \
  --dataset examples/sample_dataset.jsonl \
  --concurrency 1,4 \
  --sla-ms 1500 \
  --out-dir ./runs
```

### 3. 一键生成 Markdown + SVG 验收报告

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

---

## 自动分层瓶颈诊断（内核调优思路迁移）

| 诊断标签 | 触发特征 | 根因判断与优先动作 |
| :--- | :--- | :--- |
| `QUEUEING_TAIL` | 并发升高后 `e2e_p95` 膨胀 `> 1.6x` | 服务端批处理排队、KV-cache 争用或串行外部调用 |
| `HIGH_TTFT_PREFILL_OR_IO` | `ttft_p50 / e2e_p50 > 55%` | 提示词过长、未命中 Prefix Cache 或阻塞式检索 |
| `DECODE_BOUND` | `ttft_p50 / e2e_p50 <= 35%` | 生成冗长；改短 JSON 输出结构或收敛推理步数 |
| `ACCURACY_BOTTLENECK` | `accuracy_pct < 90%` | 把算术、日期差、JSON 校验从 LLM 剥离给确定性代码 |
| `ERROR_OR_TIMEOUT_SPIKE` | 出现 HTTP 错误或超时 | 触发限流/重试风暴（失败请求严禁计入 Goodput） |

---

## 本地测试

```bash
python3 -m unittest discover -s tests -v
```

---

## 周末 FDE 推理体检预约

如果你的线上 OpenAI 兼容服务存在**延迟拖尾、偶发算错/格式崩坏**问题，需要一次 **2 小时可复现的 Goodput + 准确率红线 A/B 体检（仅基于脱敏/公开评测样本）**：  
欢迎直接在本仓库 **提交 Issue**（附上目标并发、SLA 时限和可接受的最大掉分红线）。

MIT License — 详见 [LICENSE](./LICENSE)。
