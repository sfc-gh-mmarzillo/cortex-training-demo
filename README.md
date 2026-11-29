# Cortex Training demo: a small, specialized model at frontier accuracy

**A 0.6B open-weights model, fine-tuned in about 6 minutes with Snowflake Cortex Training, matches the best
frontier model we tested at reading messy enterprise documents. It costs ~30× less per document and
answers ~4× faster.**

This repo is a runnable, end-to-end demo of the workflow behind
[ResolveAI's SRE-1](https://resolve.ai/labs/sre-1/paper), the production-investigation model ResolveAI trained
on Snowflake Cortex Training. SRE-1 shows that a smaller open-weights model, trained on domain data, can lead the
**price-performance frontier** on a hard enterprise task. This demo reproduces that *pattern* on a task anyone
can run in an afternoon: turning large, unstructured operational documents into structured, actionable records.

---

## 1. Summary for business readers

| | |
|---|---|
| **The task** | Read a messy support ticket, incident report, email thread, audit finding or bug report (250–400 words) and return a structured record: document type, industry, **severity**, people, organizations, products, and a one-sentence summary. This is the triage step in front of every support, ops, and risk queue. |
| **What we trained** | `Qwen/Qwen3-0.6B`, a 0.6-billion-parameter open-weights model (far smaller than any frontier model), on 200 labeled examples, using Cortex Training (serverless GPUs, no cluster to manage). |
| **What we compared** | The same model *before* training, plus three frontier models served through Cortex AI Gateway: `claude-sonnet-4-6`, `openai-gpt-5`, `openai-gpt-5-nano`. Same 97 held-out documents, same prompt, same scoring. |
| **Headline result** | The trained 0.6B model had the **highest severity accuracy (75.3%)** and **document-type accuracy (86.6%)** of all five, at **0.08 credits per 1,000 documents** vs. 2.55 for Claude Sonnet 4.6 and 5.43 for GPT-5, with a 0.44 s median response. |
| **What it cost to produce** | One training run: ~5.6 GPU-minutes (≈0.45 AI Credits). The whole demo, end to end (data generation, training, benchmark, judging): roughly 3 AI Credits. |
| **Where frontier models still win** | Free-text summary quality: an LLM judge scores GPT-5's summaries 3.78/5 vs. 3.37 for the tuned model. A specialized model is the right tool for the high-volume structured part of the job, and a frontier model for open-ended reasoning. That is the same division of labor SRE-1 is built on. |

### Why this matters (the SRE-1 themes, applied)

ResolveAI's SRE-1 paper makes a few claims that this demo lets you check on your own data:

1. **Specialization beats scale on price-performance.** SRE-1 is a 27B open-weights model that "dominates the
   Pareto frontier of accuracy and cost" for production root-cause analysis. Here, a 0.6B model sits at the
   accuracy-per-dollar frontier for document triage: equal or better accuracy than every frontier model on the
   structured fields, at one to two orders of magnitude lower cost ([§4](#4-results)).
2. **Training moves the same model, on the same task.** SRE-1's reinforcement learning took a single investigation's
   pass rate from **6.9% → 38.8%** on the same incidents and tools. Here, supervised fine-tuning takes the same
   0.6B model from **66.0% → 75.3%** severity accuracy, **64.9% → 86.6%** document-type accuracy, and
   **93.8% → 100%** valid JSON, with nothing but the weights changed.
3. **Your data is the moat.** Incidents and internal documents are private; there is no public corpus for them.
   SRE-1 was trained on production environments only ResolveAI could build. Here, the training data never
   leaves Snowflake: it is generated, labeled, split and trained on in place.
4. **No GPU cluster required.** SRE-1's training loop ran on ResolveAI's own infrastructure while Cortex Training
   ran the forward/backward passes and sampling on Snowflake-managed GPUs (192 trainer + up to 320 sampler GPUs).
   This demo uses the same split: a short Python loop in a Snowflake Workspace drives a single serverless GPU.
5. **Measure it like a lab.** SRE-1 builds answer keys and calibrates LLM judges against expert engineers. This demo
   keeps a never-trained-on holdout set, scores structured fields by exact match, and uses an LLM judge from a
   different model family for the free-text summaries.

> **What this demo is not:** it is supervised fine-tuning (not reinforcement learning) of a 0.6B model on
> 2,000 synthetic documents, evaluated on 97 holdout documents. It demonstrates the *workflow and the shape of the
> result*. It does not reproduce SRE-1's numbers or claim its results. Differences of 1–2 points between models
> are within noise at this sample size.

---

## 2. Architecture

```mermaid
flowchart LR
    subgraph WS["Snowflake Workspace (client side, CPU)"]
        G["setup/01_generate_data.sql<br/>AI_COMPLETE: 2,000 synthetic docs<br/>+ answer-key labels"]
        T["src/02_train.py<br/>tokenize · batch · training loop"]
        B["src/03_benchmark.py<br/>same prompt, same 97 holdout docs"]
        R["src/04_report.sql<br/>exact-match scoring · LLM judge · cost"]
    end

    subgraph DATA["Snowflake tables (DEMO_RUN schema)"]
        D1[(RAW_DOCUMENTS)]
        D2[("SFT_TRAINING_DATA<br/>95% train / 5% holdout")]
        D3[(CT_CHECKPOINTS)]
        D4[("CT_BENCH_RESULTS<br/>CT_BENCH_SUMMARY")]
    end

    subgraph CT["Cortex Training (server side, managed GPUs)"]
        FB["forward / backward<br/>optimizer step"]
        CK["checkpoint store"]
        DEP["model deployments<br/>tuned + base Qwen3-0.6B<br/>OpenAI-compatible endpoint"]
    end

    subgraph GW["Cortex AI Gateway"]
        M1[claude-sonnet-4-6]
        M2[openai-gpt-5]
        M3[openai-gpt-5-nano]
        U[("AI_GATEWAY_USAGE_HISTORY<br/>per-request credits")]
    end

    G --> D1 --> D2
    D2 --> T
    T -- "REST: batches" --> FB
    FB -- "loss" --> T
    FB --> CK --> D3
    D3 --> B
    B -- "deploy, score, drop" --> DEP
    B -- "same prompts" --> GW
    GW --> U
    B --> D4
    U --> R
    D4 --> R
```

The training loop is about 30 lines of Python that run in a CPU notebook. Every GPU-heavy operation (forward and
backward passes, optimizer steps, checkpointing, serving) happens in Cortex Training. Model deployments are
created for the benchmark and **dropped automatically** when it finishes, so nothing keeps billing.

---

## 3. Training

| | |
|---|---|
| Base model | `Qwen/Qwen3-0.6B` (Apache 2.0) |
| Method | Supervised fine-tuning, full parameters, bf16, 1× H200 |
| Data | 2,000 synthetic documents (8 document types × 10 industries × 4 severities), written by `llama3.1-8b`; reference answers by `llama3.3-70b` with structured output |
| Steps | 200 (batch size 1, learning rate 1e-5); loss masked to the answer tokens |
| Loss | 1.19 at step 1 → 0.64 average over the first 20 steps → **0.42** over the last 20 |
| Wall time | 5.6 minutes |
| GPU cost | ≈ 0.45 AI Credits (5.6 GPU-min × 4.80 credits/GPU-hour) |

### Training costs

Cortex Training On Demand bills **per second of GPU time, in AI Credits**, with no minimum. Billing starts when a
GPU is assigned to the job (including the model-load step) and stops when the job completes, fails, or is
cancelled. Time spent queued or validating is free. The on-demand rate used here is **4.80 AI Credits per H200
GPU-hour** (Service Consumption Table; ≈ $9.60/GPU-hour at $2.00 per AI Credit).

**What this demo actually cost to train and evaluate** (measured by the scripts, one clean run):

| Phase | GPUs | GPU time | AI Credits | ≈ USD at $2/credit |
|---|---|---|---|---|
| Fine-tuning, 200 steps (`02_train.py`) | 1× H200 | 5.6 min | 0.45 | $0.90 |
| Tuned-model deployment for the benchmark (load + score 97 docs + drop) | 1× H200 | 3.8 min | 0.31 | $0.62 |
| Base-model deployment for the benchmark | 1× H200 | 3.8 min | 0.31 | $0.62 |
| **Total GPU (Cortex Training)** | | **13.2 min** | **≈ 1.07** | **≈ $2.14** |
| Data generation + labeling (4,000 `AI_COMPLETE` calls) | serverless | – | ≈ 1 | ≈ $2 |
| Frontier models via AI Gateway (291 requests) + LLM judge (485 calls) | serverless | – | ≈ 0.9 | ≈ $1.80 |

Over the whole build, including two extra training runs and a failed benchmark attempt, the account metered
1.9 credits of `AI_TRAINING`. Check your own with:

```sql
SELECT service_type, ROUND(SUM(credits_used), 3) AS credits
FROM SNOWFLAKE.ACCOUNT_USAGE.METERING_HISTORY
WHERE service_type IN ('AI_TRAINING', 'AI_FUNCTIONS', 'AI_INFERENCE')
  AND start_time >= DATEADD(day, -7, CURRENT_TIMESTAMP())
GROUP BY 1;
```

**Estimating a bigger run:** cost ≈ GPUs × hours × 4.80 credits. At this demo's measured speed (~1.7 s per step on one GPU,
including job startup, for ~2K-token examples), 2,000 steps would be about an hour of GPU time, ≈ 5 credits.
Larger models need more GPUs per job (the [models page](https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-training/models)
lists each model's GPU footprint and recommended configurations), so they cost proportionally more. Treat these as
estimates and confirm with the metering query. Reserved GPU capacity is priced separately (ask your account team).

**Keeping costs bounded:**
- Training jobs and deployments are cancelled or dropped in `finally` blocks, so a crash doesn't leave a GPU billing.
- `src/99_cleanup.py` releases anything still running. Run it after any interrupted session.
- A deployment left up bills 4.80 credits/hour (≈ 115 credits/day) even when idle. Drop deployments you aren't using.

---

## 4. Results

97 held-out documents that were never trained on. Same prompt for every model. Run on 2026-11-28.

| Model | Served by | Valid JSON | **Severity acc.** | **Doc-type acc.** | People found | Summary (LLM judge, 1–5) | p50 latency | p90 latency | **Credits / 1K docs** |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen3-0.6B, trained** | Cortex Training deployment | **100%** | **75.3%** | **86.6%** | 96.9% | 3.37 | **0.44 s** | **0.66 s** | **0.08** |
| claude-sonnet-4-6 | AI Gateway | 100% | 73.2% | 82.5% | 99.0% | 3.54 | 1.68 s | 2.17 s | 2.55 |
| Qwen3-0.6B, base | Cortex Training deployment | 93.8% | 66.0% | 64.9% | 66.0% | 2.73 | 0.42 s | 0.62 s | 0.08 |
| openai-gpt-5 | AI Gateway | 100% | 58.8% | 84.5% | 99.0% | **3.78** | 9.62 s | 14.23 s | 5.43 |
| openai-gpt-5-nano | AI Gateway | 100% | 58.8% | 84.5% | 92.8% | 3.71 | 5.81 s | 7.51 s | 0.30 |

### Price-performance frontier (severity accuracy vs. cost per 1K documents)

```mermaid
quadrantChart
    title Severity accuracy vs. cost (log scale, left = cheaper)
    x-axis "Cheaper" --> "More expensive per 1K docs"
    y-axis "Less accurate" --> "More accurate"
    quadrant-1 "Accurate, expensive"
    quadrant-2 "Frontier: accurate and cheap"
    quadrant-3 "Cheap, less accurate"
    quadrant-4 "Expensive, less accurate"
    "Qwen3-0.6B trained (75.3%, 0.08)": [0.06, 0.84]
    "Qwen3-0.6B base (66.0%, 0.08)": [0.08, 0.53]
    "gpt-5-nano (58.8%, 0.30)": [0.34, 0.29]
    "claude-sonnet-4-6 (73.2%, 2.55)": [0.80, 0.77]
    "gpt-5 (58.8%, 5.43)": [0.97, 0.30]
```

**Reading the results**

- **Before vs. after training is the cleanest signal.** The base and trained models are the same 0.6B weights on the
  same GPU type with the same prompt. Training alone added +9.3 points on severity, +21.7 points on document type,
  +30.9 points on finding the people named, and took malformed output from 6.2% to 0%.
- **On the structured fields, the trained model matches or beats every frontier model.** Its 2-point severity lead
  over Claude Sonnet 4.6 is within noise on 97 documents. "Ties the best frontier model" is the fair reading.
- **On free-text summaries, frontier models are better.** The judge prefers GPT-5's summaries (3.78 vs. 3.37).
  If summary prose matters more than structured fields, route that part to a frontier model through the gateway.
- **Latency.** The trained model answers in under half a second. GPT-5's reasoning adds ~10 s per document.

### How the cost numbers are computed (and when the small model wins)

- **Gateway models:** actual billed credits for each request, joined from
  `SNOWFLAKE.ACCOUNT_USAGE.AI_GATEWAY_USAGE_HISTORY` (97/97 requests matched per model).
- **Deployed models:** GPU time × 4.80 AI Credits per H200 GPU-hour (Service Consumption Table, on demand). The
  0.08 figure is the GPU time spent *scoring* at 8 concurrent requests (97 docs in ~6 s). It excludes the
  ~3.5 minutes it takes to load the model when a deployment starts.
- **The honest break-even:** a deployment holds its GPU for as long as it is up, at **4.80 credits/hour whether
  or not it is busy**. At the measured throughput, one GPU handles roughly 50,000+ documents per hour, so it beats
  Claude Sonnet 4.6 on cost above **~1,900 documents/hour** of sustained volume, and gpt-5-nano above
  **~16,000/hour**. Below that, either batch the work (deploy → score → drop, as this demo does) or use the gateway.
  This mirrors SRE-1's framing: the specialized model leads *the frontier of accuracy at a given budget*, and the
  right operating point depends on volume.

---

## 5. Run it yourself

**Requirements:** a Snowflake account in an AWS commercial region with **Cortex Training enabled** (preview;
ask your account team), a role that can create databases and integrations (ACCOUNTADMIN for the demo), and
access to Cortex AI Gateway (granted to PUBLIC by default).

| Step | What to do | Time | Approx. cost |
|---|---|---|---|
| 0 | Copy `config.example.toml` to `config.toml` and set your account `host` (hyphenated form). | 1 min | – |
| 1 | Edit and run `setup/00_setup.sql` (schema, egress network rule, external access integration). | 1 min | – |
| 2 | Create a programmatic access token (Settings → Authentication) and save it as `.ct_pat` in the workspace root. It is git-ignored; never commit it. | 2 min | – |
| 3 | Attach `CT_DEMO_EAI` to the Workspace notebook service that will run the Python files. | 1 min | – |
| 4 | Run `setup/01_generate_data.sql` (2,000 documents + answer keys). | 10–20 min | ~1 AI Credit (4,000 AI_COMPLETE calls) |
| 5 | Run `src/02_train.py` (fine-tune, save checkpoint, release GPU). | ~7 min | ~0.5 |
| 6 | Run `src/03_benchmark.py` (deploy tuned + base, score holdout, score gateway models, drop deployments). | ~8 min | ~1.4 |
| 7 | Run `src/04_report.sql` (scoring, LLM judge, cost, summary table). | ~3 min | small (485 judge calls) |
| ✓ | If any step is interrupted, run `src/99_cleanup.py`. It cancels jobs and drops deployments so no GPU is left billing. | 1 min | – |

To try a different model, more steps, or other frontier models, edit `config.toml`; nothing else is hard-coded.
For the supported models, see [Cortex Training models](https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-training/models).

### Optional: recurring gateway monitor

`src/05_gateway_monitor.py` re-runs the frontier models through Cortex AI Gateway on a schedule (for example every other
day) and adds a tool-use task through the **Context7 MCP server** in *AI Gateway → MCP & Tools*. Create its tables
with `setup/02_gateway_monitor.sql`, save the Context7 connection URL in `CT_GW_CONFIG`, and schedule the file from
the Workspace. Trends are in `CT_GW_TREND`.

---

## 6. Repo layout

```
README.md
config.example.toml        settings template (copy to config.toml)
.gitignore                 keeps config.toml and .ct_pat out of git
setup/
  00_setup.sql             schema, network rule, external access integration
  01_generate_data.sql     synthetic documents + answer keys + train/holdout split
  02_gateway_monitor.sql   tables/views for the optional recurring monitor
src/
  common.py                config, PAT, clients, JSON parsing, bulk insert
  02_train.py              Cortex Training SFT loop
  03_benchmark.py          deploy → score → drop, plus AI Gateway models
  04_report.sql            scoring, LLM judge, cost, summary
  05_gateway_monitor.py    optional scheduled gateway + MCP benchmark
  99_cleanup.py            release any GPUs still held
archive/                   earlier one-off scripts, kept for reference
```

Output tables (in `CORTEX_TRAINING_DEMO.DEMO_RUN`): `RAW_DOCUMENTS`, `SFT_TRAINING_DATA`, `CT_CHECKPOINTS`,
`CT_BENCH_RUNS`, `CT_BENCH_RESULTS`, `CT_BENCH_JUDGE`, and the views `CT_BENCH_SCORED`, `CT_BENCH_COST`,
`CT_BENCH_SUMMARY`.

---

## References

- ResolveAI Labs, *SRE-1: A 27B Model for Production Investigations*: https://resolve.ai/labs/sre-1/paper
- ResolveAI, *Introducing SRE-1 and Primary On-call*: https://resolve.ai/news/introduces-SRE-1-model-and-primary-on-call
- Snowflake, *Cortex Training: serverless fine-tuning for open-weight LLMs*: https://www.snowflake.com/en/blog/cortex-training-fine-tune-open-weight-llms/
- Snowflake docs: [Cortex Training](https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-training) ·
  [Cortex AI Gateway](https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-ai-gateway)

SRE-1 figures quoted above (27B parameters, 6.9% → 38.8% single-investigation pass rate, Pareto-frontier claim,
trainer/sampler GPU counts, training on Cortex Training) are from ResolveAI's published announcement and paper
summary. All numbers in §3–§4 were measured by this repo's scripts in our account.
