# HackerRank Orchestrate · December 2026 — Are the Campaigns Working?

A **26-state LangGraph Marketing Campaign Decision Agent**, **deterministic SQLite/Pydantic Data Foundation**, **multimodal image/video creative analyzer**, **SciPy/Statsmodels A/B comparison engine**, **Google OR-Tools CP-SAT budget optimizer**, **6-gate deterministic validator**, and **3-layer whole-agent evaluator** that allocates remaining client budgets across **30 marketing campaigns** (`500` scored requests, `37` worked sample plans).

> **Key Outcome (Verified Final Scored Run)**: `500 / 500` scored requests completed cleanly in [`output.csv`](output.csv) (`0` constraint violations, `1.0000` schema validity, `1.0000` evidence correctness, `1.0000` tool selection/argument accuracy, `0.0000` hallucination rate), achieving **`497 / 500` (`0.9970` Challenge Score)** at **`3,031,253` total tokens (`$0.269119` total estimated cost, `$0.000538`/request)**. Three conservative `REPAIR`-path suboptimal allocations (`case_526`, `case_638`, `case_642`) are documented transparently in [Known Limitations & Verified Gaps](#17-known-limitations--verified-gaps).

---

## Table of Contents

1. [Project Overview & Problem Statement](#1-project-overview--problem-statement)
2. [End-to-End Solution Architecture](#2-end-to-end-solution-architecture)
3. [Individual Subsystem & Flow Diagrams](#3-individual-subsystem--flow-diagrams)
4. [Data Model & Canonical Schema (`erDiagram`)](#4-data-model--canonical-schema)
5. [Core Implementation & Feature Status](#5-core-implementation--feature-status)
6. [How A/B Comparisons, Temporal Rules & Creative Evidence Work](#6-how-ab-comparisons-temporal-rules--creative-evidence-work)
7. [3-Layer Whole-Agent Evaluator (`evaluation.md`)](#7-3-layer-whole-agent-evaluator)
8. [Benchmark Experiments, Model Comparisons & Failure Mode Analysis](#8-benchmark-experiments-model-comparisons--failure-mode-analysis)
9. [Token Usage, Pricing & Creative Cache Breakdown (`usage_report.md`)](#9-token-usage-pricing--creative-cache-breakdown)
10. [Agent Execution Traces & Coding Transcripts](#10-agent-execution-traces--coding-transcripts)
11. [Version Progression & Engineering Improvements](#11-version-progression--engineering-improvements)
12. [Technology Stack](#12-technology-stack)
13. [Project Directory Structure & Module Reference](#13-project-directory-structure--module-reference)
14. [Installation, Setup & Environment Variables](#14-installation-setup--environment-variables)
15. [Reproducing `output.csv`, Evaluations & Submission Packaging](#15-reproducing-outputcsv-evaluations--submission-packaging)
16. [Testing & Code Quality](#16-testing--code-quality)
17. [Known Limitations & Verified Gaps](#17-known-limitations--verified-gaps)
18. [Challenge Quick-Reference Links](#18-challenge-quick-reference-links)

---

## 1. Project Overview & Problem Statement

Every row in [`dataset/marketing_requests.csv`](dataset/marketing_requests.csv) represents a client budget-allocation review at an `as_of` cutoff date for one of **30 client campaigns**. The agent must decide:

1. **Which ads to fund (`ad_variant_id`) and where (`scope_id`)**, strictly honoring scope eligibility, spend caps, `ad_limits`, shared multi-ad caps, indivisible block prices, reservation pricing, and fixed booking bundles.
2. **How to protect the client's objective and secondary limit** using settled, reconciled, non-superseded reports published by `as_of`, excluding future-reported outcomes, future-effective ad limits (`effective_on > as_of`), provisional partial exports, and non-poolable multi-delivery cells.
3. **What creative edits or follow-up A/B tests to recommend** grounded in actual image/video/transcript/OCR inspection and `ab_tests.sqlite`, plus feasibility checks (`estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline`) against post-rollout `unallocated_budget_usd`.

**Design Principle**: The LLM handles orchestration, qualitative creative interpretation, comparison synthesis, and candidate strategy; **deterministic Python, Pandas, SciPy, Statsmodels, and OR-Tools CP-SAT** handle every temporal cutoff, snapshot resolution, numeric calculation (`Decimal`), constraint check, and exact optimization.

Read the complete challenge specification in [`problem_statement.md`](problem_statement.md) and JSON field contract in [`dataset/output_json.md`](dataset/output_json.md).

---

## 2. End-to-End Solution Architecture

The architecture uses a **modular Python multi-stage pipeline** orchestrated by a **26-state LangGraph `StateGraph`** and backed by a pre-synced SQLite canonical store.

```mermaid
flowchart TD
    REQ["Client Request CSV / --case-id / --run-all"] --> SYNC["Incremental SHA-256 Data Foundation Sync"]
    DS[("dataset/*.sqlite, CSVs, campaign_briefs/, media/")] --> SYNC
    SYNC --> DB[(".data_cache/normalized.sqlite + manifest.json + audit_log.jsonl")]

    DB --> PKG["CaseEvidencePackage Builder (Temporal as_of + Snapshot + Pooling)"]
    PKG --> GRAPH["26-State LangGraph Orchestrator"]

    subgraph ORCH["LangGraph Orchestration & Tool Calling"]
        direction TB
        RES["Scope, Delivery, Report, Ad & Limit Resolution (83 Typed Tools)"]
        AB["A/B Comparison & Statistical Analyzer (SciPy / Statsmodels)"]
        MED["Multimodal Creative Pipeline (FFmpeg + OpenCV + Pillow + VL + OCR/ASR)"]
        PERF["Deterministic Performance & Financial Engine (Decimal)"]
        LLM["Main Reasoning LLM (Gemini / NVIDIA NIM with Retry & Fallback)"]
        OPT["OR-Tools CP-SAT Allocation Optimizer"]
        VAL["6-Gate Deterministic DecisionValidator + Bounded REPAIR"]
        RES --> AB --> MED --> PERF --> LLM --> OPT --> VAL
    end

    GRAPH --> ORCH
    ORCH --> TRACE[(".data_cache/traces/<case_id>.jsonl")]
    ORCH --> LEDGER["Thread-Safe TokenUsageLedger"]
    VAL --> FMT["Strict 8-Column Output Formatter"]
    FMT --> CSV[("output.csv (UTF-8, LF)")]

    CSV --> EVAL["3-Layer Whole-Agent Evaluator (evaluation/main.py)"]
    TRACE --> EVAL
    LEDGER --> EVAL
    EVAL --> EVMD[("code/evaluation/evaluation.md")]
    EVAL --> USMD[("code/evaluation/usage_report.md")]
```

---

## 3. Individual Subsystem & Flow Diagrams

### 3.1 26-State Orchestrator Execution Flow

Implemented verbatim via `ExecutionPhase` in [`code/src/agent/execution_state.py`](code/src/agent/execution_state.py) and wired in [`code/src/agent/orchestrator.py`](code/src/agent/orchestrator.py):

```mermaid
flowchart TD
    RECEIVED["RECEIVED"] --> VALIDATING["VALIDATING"]
    VALIDATING -->|Valid| CONTEXT["CONTEXT_LOADING"]
    VALIDATING -->|Invalid Request| FAILED["FAILED"]
    CONTEXT --> RULE["RULE_EXTRACTION"]
    RULE --> SCOPE["SCOPE_RESOLUTION"]
    SCOPE --> DELIVERY["DELIVERY_RESOLUTION"]
    DELIVERY --> REPORT["REPORT_RESOLUTION"]
    REPORT --> TEMPORAL["TEMPORAL_VALIDATION"]
    TEMPORAL --> METRIC["METRIC_VALIDATION"]
    METRIC --> AD["AD_RESOLUTION"]
    AD --> ADLIM["AD_LIMIT_RESOLUTION"]
    ADLIM --> AB["AB_TEST_ANALYSIS (or Skipped)"]
    AB --> MEDIA["MEDIA_RESOLUTION"]
    MEDIA -->|Has Images| IMG["IMAGE_ANALYSIS"]
    MEDIA -->|Text Only| CREATIVE["CREATIVE_EVIDENCE_BUILDING"]
    IMG -->|Has Videos| VID["VIDEO_ANALYSIS"]
    IMG -->|No Videos| CREATIVE
    MEDIA -->|Has Videos Only| VID
    VID --> CREATIVE
    CREATIVE --> PERF["PERFORMANCE_ANALYSIS"]
    PERF --> FIN["FINANCIAL_CALCULATION"]
    FIN -->|Missing Critical Formula Input| CLARIFY["NEEDS_CLARIFICATION"]
    FIN -->|Complete| CAND["CANDIDATE_GENERATION (Bounded Tool Loop)"]
    CAND -->|LLM Fatal Error| FAILED
    CAND --> ALLOC["ALLOCATION_OPTIMIZATION (OR-Tools CP-SAT)"]
    ALLOC --> VAL["DECISION_VALIDATION (6 Gates)"]
    VAL -->|Valid| FMT["OUTPUT_FORMATTING"]
    VAL -->|Invalid & retries remain| REPAIR["REPAIR (Bounded Attempts)"]
    REPAIR --> VAL
    VAL -->|Exhausted Retries| FAILED
    FMT --> COMPLETED["COMPLETED"]
```

### 3.2 Request Execution & Tooling Sequence Diagram

```mermaid
sequenceDiagram
    participant CLI as code/main.py / agent_runner.py
    participant DF as Data Foundation (SQLite + Manifest)
    participant LG as LangGraph Orchestrator
    participant MM as Multimodal Pipeline (VL / OCR / ASR)
    participant LLM as Gemini / NVIDIA NIM Client
    participant ORT as OR-Tools Optimizer & 6-Gate Validator
    participant EV as 3-Layer Evaluator

    CLI->>DF: sync_data_foundation_tool (SHA-256 skip if unchanged)
    CLI->>LG: Invoke graph with case_id, mode, model, prompt_version
    LG->>DF: Load CaseEvidencePackage & apply as_of cutoff
    LG->>MM: Conditional inspect image / FFmpeg keyframes + OCR / ASR (disk cached)
    MM-->>LG: CreativeAnalysisSummary + CreativeEvidence correlations
    LG->>LLM: Bounded tool-calling turn with Evidence Summary + allowed source_ids
    LLM-->>LG: Read-only tool calls (e.g. validate_test_comparability) -> candidate JSON
    LG->>ORT: Upgrade valid suboptimal proposals OR solve exact CP-SAT + check 6 gates
    alt Gate Failure (Invalid Proposal)
        ORT->>ORT: Bounded REPAIR + re-validate Gates 1-6
    end
    LG-->>CLI: Write trace JSONL + formatted CSV row
    CLI->>EV: Run Layer 1-3 evaluation -> evaluation.md + usage_report.md
```

### 3.3 Multimodal Creative & Performance Correlation Pipeline

Implemented in [`code/src/media/`](code/src/media/creative_analyzer.py):

```mermaid
flowchart LR
    PATH["Ad Media Path (Carousels Split)"] --> SAFE["Path Traversal Guard (asset_loader.py)"]
    SAFE --> TYPE{"Media Classifier"}
    TYPE -->|JPG / PNG| PREP["Pillow Resize <=1280px & Base64 Encode"]
    TYPE -->|MP4 Video| VID["FFmpeg + OpenCV Frame & WAV Extraction (Max 8 Frames)"]
    PREP --> OCR1["OCR: nvidia/nemotron-ocr-v2 -> paddleocr -> Tesseract"]
    VID --> OCR2["Keyframes OCR (Capped at 3 Frames)"]
    VID --> ASR["ASR: nvidia/parakeet-tdt-0.6b-v3 (404/405 URL Cache)"]
    PREP --> VLM["Vision LLM (gemini-3.5-flash-lite / nemotron-3.5-super-vl)"]
    VID --> VLM
    OCR1 --> CACHE["SHA-256 JSON Disk Cache (.data_cache/creative_cache/)"]
    OCR2 --> CACHE
    ASR --> CACHE
    VLM --> CACHE
    CACHE --> CORR["Correlation Engine + video_segment_metrics.sqlite"]
    CORR --> OUT["CreativeEvidence (Subjective Scores Never Used as Weights)"]
```

---

## 4. Data Model & Canonical Schema

All raw SQLite, CSV, and Markdown campaign inputs (`dataset/`) are normalized into **17 Pydantic canonical models** ([`code/src/data/canonical_models.py`](code/src/data/canonical_models.py)) and mirrored with raw + normalized columns in `.data_cache/normalized.sqlite` via [`code/data_foundation/ingestion.py`](code/data_foundation/ingestion.py) and [`code/src/data/sqlalchemy_models.py`](code/src/data/sqlalchemy_models.py).

```mermaid
erDiagram
    CAMPAIGN_BRIEFS ||--o{ MARKETING_REQUESTS : "campaign_id (30 briefs to 537 requests)"
    CAMPAIGN_BRIEFS ||--o{ ADS : "campaign_id (221 ads)"
    MARKETING_REQUESTS ||--o{ CASE_SCOPES : "case_id (1,239 scopes)"
    CASE_SCOPES ||--o{ DELIVERY_REPORT : "scope_id (2,155 deliveries)"
    ADS ||--o{ DELIVERY_REPORT : "ad_id"
    ADS ||--o{ AD_LIMITS : "ad_id (792 limits)"
    CASE_SCOPES ||--o{ AD_LIMITS : "scope_id"
    DELIVERY_REPORT ||--o{ OUTCOME_REPORTS : "delivery_id (4,571 reports)"
    DELIVERY_REPORT ||--o{ SECONDARY_REPORTS : "delivery_id (2,193 reports)"
    DELIVERY_REPORT ||--o{ AB_TESTS : "delivery_id (210 arm rows)"
    DELIVERY_REPORT ||--o{ VIDEO_SEGMENT_METRICS : "delivery_id (594 segment rows)"
```

### Source Dataset Inventory (`dataset/`)

| Artifact | Verified Count | Purpose |
| --- | ---: | --- |
| `marketing_requests.csv` | `500` requests | Scored evaluation requests with client prompt, budget, and `as_of` cutoff |
| `sample_marketing_requests.csv` / `sample_output.csv` | `37` requests / plans | Development & benchmark split with reference worked plans |
| `campaign_briefs/*.md` | `30` briefs | Client objectives, target audience, primary/secondary KPI rules, deadlines |
| `ads.sqlite` & `media/` | `221` ads (`60` `.jpg`, `28` `.mp4`) | Ad copy, CTAs, brand, `ad_source` (`client` vs `peer`), single/carousel/video paths |
| `case_scopes.sqlite` | `1,239` scopes | Eligibility flags, region, language, age band, platform, placement, scope caps |
| `delivery_report.sqlite` | `2,155` deliveries | Historical spend, impressions, clicks, interactions, video starts per `(scope_id, ad_id)` |
| `outcome_reports.sqlite` & `secondary_reports.sqlite` | `4,571` & `2,193` rows | Funnel counts, settlement dates, revisions, denominators, review windows |
| `ad_limits.sqlite`, `ab_tests.sqlite`, `video_segment_metrics.sqlite` | `792`, `210`, `594` rows | Effective-dated limits, test arm delivery assignments, video playback/CTA retention |

---

## 5. Core Implementation & Feature Status

| Subsystem | Module(s) | Status | Verified Behavior |
| --- | --- | --- | --- |
| **Data Ingestion & Normalization** | [`code/data_foundation/`](code/data_foundation/), [`code/src/data/`](code/src/data/) | **Fully Implemented** | Incremental SHA-256 sync (`manifest.json`), dual raw+normalized storage, Unicode/dash/age-band/language/Decimal normalization, path traversal guard |
| **Typed Tool Registry** | [`code/src/tools/`](code/src/tools/) | **Fully Implemented** | `82` typed specification tools across 9 categories + `1` startup sync tool (`83` total), Pydantic `ToolOutputBase`/`ToolError`, secret-redacted JSONL execution log |
| **Multimodal Media Pipeline** | [`code/src/media/`](code/src/media/) | **Fully Implemented** | Pillow resize/format normalization, OpenCV/FFmpeg keyframe+WAV extraction, Vision LLM structured JSON, NVIDIA NIM OCR/PaddleOCR + Tesseract fallback, NVIDIA ASR with 404/405 caching, SHA-256 disk cache (`1,375` cached assets) |
| **Analytics & A/B Engine** | [`code/src/analytics/`](code/src/analytics/) | **Fully Implemented** | `Decimal` funnel metrics, poolability checks, Fisher exact / chi-square two-sided tests (`SciPy`/`Statsmodels`), net value / CPO / reservation pricing calculators |
| **OR-Tools Optimizer & 6-Gate Validator** | [`code/src/decision/`](code/src/decision/) | **Fully Implemented** | CP-SAT integer/linear allocation across `cost_per_outcome`, `max_confirmed_outcomes`, `net_value`, shared caps, indivisible blocks, fixed bundles; 6 deterministic gates + bounded `REPAIR` |
| **26-State LangGraph Orchestrator** | [`code/src/agent/`](code/src/agent/) | **Fully Implemented** | Conditional media/A/B skipping, bounded tool loop (`LANGGRAPH_MAX_TOOL_ITERATIONS=12`), creative `source_id` grounding, multi-key `ThreadPoolExecutor` batch runner |
| **Multi-Provider LLM Client & Retry** | [`code/src/llm/`](code/src/llm/) | **Fully Implemented** | Unified NVIDIA NIM & Google Gemini OpenAI-compatible routing, `thought_signature` preservation, Tenacity `RetryInfo` backoff, `PerDay` fast-fail model caching, fallback chains, thread-safe `TokenUsageLedger` |
| **3-Layer Evaluator & Benchmark** | [`code/evaluation/`](code/evaluation/) | **Fully Implemented** | Layer 1–3 deterministic verifier + optional `--llm-judge` (OFF by default), sequential benchmark runner (`full` and `gemini3` profiles) with per-experiment resume checkpoints |
| **CLI Entry Points** | [`code/main.py`](code/main.py), [`code/evaluation/main.py`](code/evaluation/main.py) | **Fully Implemented** | Full batch/single-case/sample/benchmark/evaluation CLI |
| **Optional FastAPI / Streamlit UI** | Declared in [`code/requirements.txt`](code/requirements.txt) | **Not Implemented** | Listed in dependency manifest only; `0` source files import `fastapi` or `streamlit`. Execution is via Python CLI and API (`run_case`, `run_batch`, `evaluate_run`). |

---

## 6. How A/B Comparisons, Temporal Rules & Creative Evidence Work

### Temporal Cutoff & Snapshot Resolution
- Every query filters records strictly by `reported_on <= as_of` and ad limits by `effective_on <= as_of` AND `reported_on <= as_of` ([`code/src/data/temporal_audit.py`](code/src/data/temporal_audit.py), [`code/data_foundation/resolvers.py`](code/data_foundation/resolvers.py)).
- Superseded snapshots, `placeholder` exports, incomplete final-day windows, and peer-only deliveries are excluded from client investment candidates while leaving exact provenance flags in the audit trail.
- `NULL` scope capacity is never assumed unlimited; `0` capacity blocks allocation unless explicit override rules apply.

### A/B Comparison & Test Proposal Logic
1. **Completed Comparisons (`status="analyzed"`)**: Joined via `ab_tests.sqlite` on `comparison_id` where `reported_on <= as_of`. The engine inspects `delivery_ids` per `arm_id`, checks whether multi-delivery arms are statistically poolable (`metrics_blocked_by_pooling`), runs exact **Fisher exact** (small sample) or **chi-square** tests + outcome/cost lift calculations, and reports per-arm primary & secondary metric compliance (crediting specific isolated creative elements only when `varied`/`held_fixed` actually isolate them).
2. **Proposed Future Tests (`status="proposed"`)**: When evidence is unresolved or the client asks what to test next, the agent outputs `comparison_id: null`, `arms`, `varied`, `held_fixed`, and a concrete `decision_rule`. When test pricing/timing are supplied in the request, Python calculates `estimated_cost_usd` (`arm1 + arm2 + one_time_fee`), compares against post-rollout `available_for_test_usd == unallocated_budget_usd` (`fits_budget`), and checks whether `delivery_days + reporting_wait_days` settle before the client deadline (`fits_deadline`). Rollout `unallocated_budget_usd` is never reduced by proposed future tests.

### Multimodal Creative Grounding
- Vision/OCR/ASR features (`message_clarity`, `cta_visibility`, timestamps, visible copy) are stored alongside objective funnel metrics in `CreativeEvidence` but are **strictly prohibited** from acting as allocation optimization weights (`orchestrator.py` and `optimizer.py` optimize purely on verified financial/metric records).
- `creative_recommendations[].source_id` entries proposed by the LLM are filtered against the verified `allowed_ids` of the case (`evidence_manager.py`) so ungrounded IDs like fabricated `case_XX_metrics` are never emitted.

---

## 7. 3-Layer Whole-Agent Evaluator (`evaluation.md`)

Implemented in [`code/evaluation/main.py`](code/evaluation/main.py) (`evaluate_run`):

| Layer | Name | Exact Metrics Checked | Source of Truth |
| --- | --- | --- | --- |
| **Layer 1** | **Challenge Benchmark** | `challenge_score`, `exact_decision_accuracy`, `calculation_accuracy`, `constraint_compliance`, `output_validity`, `total_constraint_violations` | `sample_output.csv` (sample split) or OR-Tools oracle + 6-gate `DecisionValidator` + calculation checks (scored split) |
| **Layer 2** | **Agent Trajectory & Grounding** | `evidence_correctness`, `tool_selection_accuracy`, `tool_argument_accuracy`, `tool_efficiency`, `hallucination_rate`, `avg_step_count`, `total_retries` | `.data_cache/traces/<case_id>.jsonl`, `evidence_refs_json` vs `CaseEvidencePackage` & `extract_forbidden_temporal_source_ids` |
| **Layer 3** | **Efficiency & Cost** | `total_tokens`, `total_api_cost_usd`, `avg_latency_seconds`, `avg_tokens_per_successful_request`, `success_per_1k_tokens`, `cost_per_successful_decision`, `cost_normalized_challenge_performance`, `efficiency_score` | Thread-safe `TokenUsageLedger` populated from live OpenAI SDK `response.usage` metadata |
| *Optional* | *Auxiliary LLM Judge* | Qualitative reasoning & creative alignment score | **Strictly OFF by default** (`--llm-judge`); never overrides deterministic pass/fail gates |

### Final 500-Case Scored Run Summary ([`code/evaluation/evaluation.md`](code/evaluation/evaluation.md))

Command that produced [`output.csv`](output.csv):
```bash
python code/main.py --run-all --mode llm --model gemini-3.5-flash-lite --vision-model gemini-3.5-flash-lite --prompt-version v4 --workers 4 --evaluate
```

| Metric | Value | Notes |
| --- | ---: | --- |
| **Scored Requests Completed** | **500 / 500** | `0` `FAILED`, `0` `NEEDS_CLARIFICATION` |
| **Cases Passed** | **497 / 500** | Overall evaluator flag `FAIL` solely due to 3 `REPAIR` suboptimality cases |
| **Challenge Score** | **0.9970** | Near-oracle optimality across all 500 requests |
| **Exact Decision Accuracy** | **0.9940** | `497/500` matched exact OR-Tools oracle allocation & unallocated USD |
| **Calculation Accuracy** | **1.0000** | Exact numeric agreement on `decision_metrics_json` & budget math |
| **Constraint Compliance** | **1.0000** | **0 constraint violations** across all 500 rows |
| **Output Schema Validity** | **1.0000** | All 500 rows comply with the 8-column UTF-8 LF JSON contract |
| **Evidence Correctness** | **1.0000** | `0` temporal leaks or ungrounded `source_id` citations |
| **Tool Selection Accuracy** | **1.0000** | Core dependency-ordered tools verified in every trace |
| **Tool Argument Accuracy** | **1.0000** | Valid `case_id`, `scope_id`, `as_of`, and metric parameters |
| **Tool Efficiency** | **0.9943** | Bounded tool usage (`avg 22.06 steps/case`, `4` total `REPAIR` loops) |
| **Hallucination Rate** | **0.0000** | Zero fabricated entities, reports, or future records |
| **Avg Latency / Request** | **9.1855 s** | `4`-worker multi-key parallel execution with warm creative cache |
| **Efficiency Score** *(internal)* | **0.1640** | `(accuracy * constraint_compliance) / ((total_tokens / requests) / 1000)` |

---

## 8. Benchmark Experiments, Model Comparisons & Failure Mode Analysis

### 8.1 Prompt Engineering Matrix (`code/src/prompts/variants/`)

Four controlled system prompt variants were authored for benchmarking alongside the baseline full specification prompt [`system_prompt.txt`](code/src/prompts/system_prompt.txt) (`4,186` chars, `145` lines):

| Prompt ID | File | Size | Focus |
| --- | --- | ---: | --- |
| `v1` | `v1_basic.txt` | `924` chars (`14` lines) | Basic role, high-level tool overview, strict JSON output schema |
| `v2` | `v2_rule_aware.txt` | `1,164` chars (`10` lines) | Explicit scope isolation, `as_of`/`effective_on`, snapshot reconciliation, caps & bundles |
| `v3` | `v3_evidence_first.txt` | `834` chars (`9` lines) | Strict `CaseEvidencePackage` grounding, `source_id` citations, visual vs metric separation |
| `v4` | `v4_compact_optimized.txt` | `568` chars (`7` lines) | Compressed high-signal policy rules minimizing input token overhead & tool budget |

### 8.2 37-Case Sample Split Comparison (`--benchmark-profile gemini3`)

Run on `sample` (`37` worked ground-truth plans in [`dataset/sample_output.csv`](dataset/sample_output.csv)) using `--workers 3` across dedicated Gemini keys ([`code/evaluation/benchmark_comparison.md`](code/evaluation/benchmark_comparison.md), [`code/evaluation/benchmark_comparison.json`](code/evaluation/benchmark_comparison.json)):

| Exp ID | Mode | Model | Prompt | Pass | Challenge Score | Constraint Comp | Halluc Rate | Total Tokens | Cost (USD) | Avg Latency (s) | Cost-Norm Perf | Efficiency Score |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `F` | `deterministic` | `deterministic-python-ortools` | `none` | `37/37` | `1.0000` | `1.0000` | `0.0000` | `0` | `$0.000000` | `3.086` | `0.00` | `0.0000` |
| **`G1_flash_lite_v4`** | **`llm`** | **`gemini-3.5-flash-lite`** | **`v4`** | **`36/37`** | **`0.9730`** | **`0.9730`** | **`0.0000`** | **`867,797`** | **`$0.079614`** | **`17.234`** | **`452.18`** | **`0.0404`** |
| `G2_flash3_v3` | `llm` | `gemini-3-flash-preview` | `v3` | `23/37` | `0.6216` | `0.6216` | `0.0000` | `670,268` | `$0.075498` | `9.135` | `304.64` | `0.0213` |
| `G3_hydrogen_v2` | `llm` | `gemini-4-hydrogen` | `v2` | `4/37` | `0.1081` | `0.1081` | `0.0000` | `594,917` | `$0.118943` | `4.186` | `33.63` | `0.0007` |

*Note*: Experiment `F` (`deterministic`) is excluded from LLM winner selection per challenge policy (used solely as the Python reference baseline). Among LLM configurations, **`G1_flash_lite_v4`** won decisively on accuracy, cost-normalized performance (`452.18`), and efficiency score (`0.0404`).

### 8.3 Partial NVIDIA NIM `A_v1` Run (Observed Trace Artifacts)

Before pivoting under the 1-hour submission deadline to multi-key Gemini, **`A_v1`** (`nvidia/nemotron-3.5-lightning-30b-a3b` + `v1`, `nvidia/nemotron-3.5-super-vl-120b-a12b`, `nvidia/nemotron-ocr-v2`, `nvidia/parakeet-tdt-0.6b-v3`) completed **`9` sample cases** (`9/9` `COMPLETED` in `.data_cache/benchmark/traces/A_v1/`):
- **Total Model Calls**: `532` (`76` LLM, `171` VL, `279` OCR, `6` ASR)
- **Tokens Consumed**: `1,243,275` total (`809,572` input + `433,703` output)
- **Cold-Cache Average Latency**: **`151.76s` per case** (~`22.8 minutes` for just 9 cold cases). Running the full 9-experiment NVIDIA matrix (`F` + 8 LLM variants × 37 = 296 LLM runs) plus 500 scored cases would have far exceeded the submission deadline, triggering the `--benchmark-profile gemini3` pivot + multi-key worker pooling + `1,375`-entry warm creative cache.

### 8.4 Exact Verified Failure Modes & Root Causes

Every failure across benchmarks and the 500-case production run was inspected directly in `.jsonl` trace logs:

1. **`G1_flash_lite_v4` (`1/37` fail — `case_22`)**:
   - **Root Cause**: HTTP `429 RESOURCE_EXHAUSTED` (`GenerateRequestsPerMinutePerProjectPerModel-FreeTier`, limit `15` RPM on `gemini-3.5-flash-lite`, `RetryInfo.retryDelay: 6s`, `"Please retry in 6.905847612s"`).
   - **Resolution**: Commit `0bc5fc4` added Gemini `RetryInfo` delay parsing (honoring server backoff up to `35s`) plus automatic fallback to `gemini-3.1-flash-lite`, which resolved RPM failures across the subsequent 500-case run (`0` failed cases).
2. **`G2_flash3_v3` (`14/37` fails) & `G3_hydrogen_v2` (`33/37` fails)**:
   - **Root Cause**: Free-tier daily quota exhaustion (`429 GenerateRequestsPerDayPerProjectPerModel-FreeTier`, limit `20` RPD per project/key for `gemini-3-flash` [`14/14` fails] and `gemini-4-hydrogen` [`32` `PerDay` fails + `1` `PerMinute` limit `5` RPM fail on `case_05`]). Because `G2` and `G3` ran with `PerDay` quota caps of 20 requests/day during the benchmark prior to daily-quota model caching, they hit hard `PerDay` walls mid-split while `G1` had higher free-tier quota (`1,000`+ RPD on `flash-lite`).
   - **Resolution**: Commits `0bc5fc4` & `0497a1a` implemented non-retryable `PerDay` fast-fail, module-level `"daily_quota"` runtime blacklisting (`llm_client.py`), and 4-key sharding.
3. **Final 500-Case Scored Run (`3/500` FAIL verdicts — `case_526`, `case_638`, `case_642`)**:
   - **Root Cause**: All 3 passed Evidence and Reasoning cleanly and achieved `0` constraint violations after 1 `REPAIR` loop (`valid=True`). However:
     - On `case_526`, the LLM proposed `$130` for `scope_990 / ad_97` (violating the `$65` Gate 2/3 cap); `repair_allocation` truncated it to `$65` (objective `11.07`) instead of re-optimizing the leftover `$35` onto `scope_991 / ad_98` (oracle objective `13.08`).
     - On `case_638`, the LLM selected blocked `not_poolable` `ad_188`; `repair_allocation` dropped the invalid leg to `{}` (`$150` unallocated) rather than solving `scope_1453 / ad_71` (`$150`, oracle objective `20.76`).
     - On `case_642`, the LLM selected `ad_191` (`secondary_status="pending"`); `repair_allocation` dropped it to `{}` (`$140` unallocated) rather than solving `scope_1462 / ad_107` (`$140`, oracle objective `17.39`).
   - **Why**: Commit `0497a1a` upgrades valid suboptimal LLM proposals to the OR-Tools optimum *only when Gate 1–5 initially pass*; proposals entering `REPAIR` invoke conservative `repair_allocation` (dropping/clamping offending legs) without a post-repair OR-Tools re-solve.

---

## 9. Token Usage, Pricing & Creative Cache Breakdown (`usage_report.md`)

Reported verbatim from [`code/evaluation/usage_report.md`](code/evaluation/usage_report.md) for the final 500-case run (`output.csv`):

- **Providers**: Google Gemini API, NVIDIA NIM
- **Requests in Run**: `500`
- **Total Model Calls**: `871`
- **Input (Prompt) Tokens**: `2,845,655` (`5,691.31` avg/req)
- **Output (Completion) Tokens**: `185,598` (`371.20` avg/req)
- **Cached Input Tokens**: `416,578`
- **Reasoning Tokens**: `0`
- **Total Tokens**: `3,031,253` (`6,062.51` avg/req across all 500 requests; `6,099.10` per passed decision in `evaluation.md`)
- **Estimated Total Cost (USD)**: **$0.269119** (`$0.000538`/request)

| Provider | Model | Calls | Input Tokens | Output Tokens | Cached Input | Reasoning | Total Tokens | Est. Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Google Gemini API | `gemini-3.1-flash-lite` | `402` | `1,166,150` | `148,684` | `0` | `0` | `1,314,834` | `$0.132073` |
| Google Gemini API | `gemini-3.5-flash-lite` | `422` | `1,679,505` | `36,914` | `416,578` | `0` | `1,716,419` | `$0.137046` |
| NVIDIA NIM | `nvidia/nemotron-ocr-v2` | `46` | `0` | `0` | `0` | `0` | `0` | `$0.000000` |
| NVIDIA NIM | `nvidia/parakeet-tdt-0.6b-v3` | `1` | `0` | `0` | `0` | `0` | `0` | `$0.000000` |
| **TOTAL** | **All Models** | **`871`** | **`2,845,655`** | **`185,598`** | **`416,578`** | **`0`** | **`3,031,253`** | **`$0.269119`** |

### Why Multimodal Token Cost Was Low in the Final Run (Warm Creative Cache)
Because creative inspection (`creative_analyzer.py`) hashes `(asset_sha256, prompt_hash, creative_type, options)` into `.data_cache/creative_cache/`, across-campaign creative analyses accumulated across earlier runs (`1,375` cached JSON entries: **`811` images** — `361` `gemini-3.5-flash-lite`, `422` `gemini-3.1-flash-lite`, `28` `nvidia/nemotron-3.5-super-vl-120b-a12b`; **`564` videos** — `289` `gemini-3.5-flash-lite`, `259` `gemini-3.1-flash-lite`, `16` `nvidia/nemotron-3.5-super-vl-120b-a12b`) were reused safely by the 500-case run. NVIDIA Parakeet ASR returned HTTP `404` on its first call and was cached in `_UNAVAILABLE_ASR_URLS` so video analysis continued uninterrupted without timeout storms. *(Note: a standalone smoke write left `.data_cache/token_usage_summary.json` zeroed; [`code/evaluation/usage_report.md`](code/evaluation/usage_report.md) holds the authoritative full-run ledger captured at run completion.)*

---

## 10. Agent Execution Traces & Coding Transcripts

1. **Scored Runtime Agent Traces (packaged in `code.zip`)**:
   - Located in `.data_cache/traces/` (`500` `<case_id>.jsonl` files matching `dataset/marketing_requests.csv`; sanitized copies placed in `code.zip`).
   - Each JSONL trace records `state_transition`, `state_skipped`, `tool_call` (with `source_ids` and latency), `validation` (`gate_1`..`gate_6` booleans), and `run_summary` (completed/skipped phases, token usage breakdown, redacted errors) with zero chain-of-thought or API secrets.
2. **Coding Assistant Transcripts (`chat_transcript.zip`)**:
   - Prepared at repository root per [`SUBMISSION.md`](SUBMISSION.md) and [`agent_trace_instructions.md`](agent_trace_instructions.md):
     - [`log.txt`](log.txt): UTF-8 LF append-only per-turn log beside `AGENTS.md` with `User Prompt`, `Agent Response Summary`, `Actions`, and `Context`.
     - `agent-trace.zip`: Exported main & subagent JSONL conversation sessions with secrets scrubbed (`nvapi-...`, `AIza...`, Bearer tokens).

---

## 11. Version Progression & Engineering Improvements

| Milestone (Git Commits) | Key Capabilities Added | Measured Impact |
| --- | --- | --- |
| **V0 — Deterministic Data Foundation** (`0258cfa`) | CSV/SQLite/Brief/Media ingestion, SHA-256 `manifest.json` incremental sync, Unicode/dash/age-band/language/Decimal normalization, temporal & pooling resolvers | Eliminated LLM hallucination on raw schema joins and future leakage |
| **V1 — Canonical Data Layer & Prompts** (`37ac753`–`a8c3411`) | 17 Pydantic canonical models, SQLAlchemy/Pandas loaders, 18-rule quality report, 5 system prompt specs | Strict typed boundary between storage and analytics |
| **V2 — NIM Client, Multimodal & Analytics** (`2b7bcdb`–`3d21d66`) | OpenAI SDK client + Tenacity retries + token ledger; Pillow/OpenCV/FFmpeg + VL + OCR/ASR + segment correlation; SciPy/Statsmodels A/B & Decimal calculators | Enabled real media inspection (`1,375` cached analyses) and statistical A/B validation |
| **V3 — OR-Tools Optimizer, 6-Gate Validator & 83 Tools** (`3b199e6`–`99b16cd`) | CP-SAT integer/linear allocation optimizer, 6-gate deterministic validator + repair, strict CSV formatter, 83 typed tools | Locked `0` constraint violations & `1.0000` schema compliance (`37/37` oracle sample match) |
| **V4 — 26-State LangGraph & 3-Layer Evaluator** (`1f69754`–`264fc38`) | Complete `ExecutionPhase` state machine, JSONL tracer, evidence grounding manager, Layer 1–3 evaluator, `v1..v4` prompt variants | Automated end-to-end verification & cost/token observability |
| **V5 — Performance & Gemini Multi-Key Scaling** (`34dbded`–`0bc5fc4`) | Scoped case-package cache (`5.26s/case` sync overhead -> `~0.1s`), 404/405 ASR URL cache, 3-frame OCR cap, Gemini `thought_signature` & `RetryInfo` backoff, 4-key parallel pools | Cut NIM `151.76s/case` bottleneck down to **`9.19s/case`** on 500 scored requests; **`$0.269`** total API spend |
| **V6 — Grounding, Optimality & Review Hardening** (`0497a1a`–`eb21581`) | Creative `source_id` whitelist filtering, valid suboptimal -> OR-Tools upgrade, `"daily_quota"` runtime model caching, unified `build_default_llm_client`, ASR thread lock, `AIza...` redaction | Boosted 500-case score from early 488/500 to **`497/500` PASS (`0.9970` Challenge Score, `0` hallucinations)** |

---

## 12. Technology Stack

| Layer | Verified Technology | Actual Purpose in Repository |
| --- | --- | --- |
| **Language & Config** | Python `3.12`, `pydantic>=2.0.0`, `python-dotenv>=1.0.0` | End-to-end backend, schema validation, `.env` loading across keys & paths |
| **Agent Orchestration** | `langgraph>=1.0.0`, `langchain-core>=1.0.0` | 26-state execution graph, typed `StructuredTool` export |
| **LLMs & Multimodal APIs** | `openai>=1.50.0`, Google Gemini API, NVIDIA NIM API | Chat reasoning (`gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `nemotron-3.5-lightning`), Vision (`gemini-*-flash-lite`, `nemotron-3.5-super-vl`), OCR (`nemotron-ocr-v2`, `paddleocr`), ASR (`parakeet-tdt-0.6b-v3`) |
| **Reliability & Retries** | `tenacity>=9.0.0`, `requests>=2.32.0`, `httpx` | Exponential jitter + Gemini `RetryInfo` delay parsing, REST OCR/ASR calls |
| **Data & Databases** | `sqlite3`, `sqlalchemy>=2.0.0`, `pandas>=2.2.0` | Normalized canonical store (`.data_cache/normalized.sqlite`), query repository, analytics DataFrames |
| **Statistics & Optimization** | `ortools>=9.10.0`, `scipy>=1.13.0`, `statsmodels>=0.14.0` | CP-SAT constrained budget solver, Fisher exact & chi-square A/B testing |
| **Media Processing & OCR** | `pillow>=10.0.0`, `opencv-python>=4.9.0`, `imageio-ffmpeg>=0.5.0`, `pytesseract>=0.3.10` | Image resizing/normalization, FFmpeg/OpenCV video frame & WAV extraction, local OCR fallback |
| **Testing & Linting** | `pytest>=8.0.0`, `ruff` | `110` unit/integration/e2e tests across 12 files + static lint checks |
| *Optional (Unimplemented)* | `fastapi>=0.115.0`, `uvicorn>=0.30.0`, `streamlit>=1.38.0` | Present in `code/requirements.txt` only; not imported or exposed as a server/dashboard |

---

## 13. Project Directory Structure & Module Reference

```text
hackerrank-orchestrate-december26/
├── AGENTS.md                        # Challenge instructions & transcript format
├── problem_statement.md             # Full input/output specification & rubric
├── SUBMISSION.md                    # Submission archive checklist
├── agent_trace_instructions.md      # Coding session trace export guide
├── dataset/                         # Intact challenge inputs (CSVs, 8 SQLite DBs, 30 briefs, media/)
├── code/
│   ├── README.md                    # Self-contained Solution README packaged in code.zip
│   ├── main.py                      # Main CLI entry point (--case-id, --run-sample, --run-all, --benchmark-sample)
│   ├── .env.example                 # Runtime config template (no secrets)
│   ├── requirements.txt             # Python dependencies
│   ├── data_foundation/             # Ingestion, normalization, schema validation, resolvers, evidence builder
│   ├── src/
│   │   ├── config.py                # Settings, multi-key parsing, prompt/pricing loaders
│   │   ├── data/                    # 17 canonical Pydantic models, SQLAlchemy, Pandas, quality & temporal audit
│   │   ├── tools/                   # 83 registered typed tools across 9 domain modules
│   │   ├── llm/                     # NVIDIANIMClient (Gemini + NIM routing), Tenacity retry, TokenUsageLedger
│   │   ├── media/                   # Safe asset loader, video frame/audio extractor, VL analyzer, OCR/ASR, correlation
│   │   ├── analytics/               # Metric calculator, A/B stats, financial calculator, performance analyzer
│   │   ├── decision/                # OR-Tools CP-SAT optimizer, 6-gate validator, repair, strict CSV formatter
│   │   ├── agent/                   # 26-state ExecutionPhase, orchestrator, evidence & trace managers, batch runner
│   │   └── prompts/                 # system_prompt.txt, image/video VL prompts, variants v1..v4
│   ├── evaluation/
│   │   ├── main.py                  # 3-layer whole-agent evaluator & report generator
│   │   ├── benchmark.py             # Sequential benchmark suite (full & gemini3 profiles)
│   │   ├── evaluation.md            # Generated 500-case verdicts & Layer 1-3 summary
│   │   ├── usage_report.md          # Generated 500-case token & cost report
│   │   └── benchmark_comparison.*   # 37-case sample matrix comparison (.md & .json)
│   └── tests/                       # 110 pytest tests across 12 test suites
├── output.csv                       # Generated 500-row campaign allocation CSV (untracked)
├── log.txt                          # Append-only coding session transcript (untracked)
├── code.zip                         # Submission archive (untracked)
└── chat_transcript.zip              # Transcript archive: log.txt + agent-trace.zip (untracked)
```

---

## 14. Installation, Setup & Environment Variables

### Prerequisites
- Python **3.12+**
- Bundled `imageio-ffmpeg` (auto-installed via `requirements.txt`, zero manual FFmpeg setup needed) or system `ffmpeg`
- Optional local OCR fallback: `tesseract` (`TESSERACT_CMD`)

### Setup Steps
```bash
git clone https://github.com/interviewstreet/hackerrank-orchestrate-december26.git
cd hackerrank-orchestrate-december26
python -m pip install -r code/requirements.txt
cp code/.env.example .env
```

Edit `.env` (never commit `.env` or embed real API keys in code/traces):

| Variable | Purpose | Required |
| --- | --- | --- |
| `GEMINI_API_KEY` | Primary Google Gemini API key (`https://generativelanguage.googleapis.com/v1beta/openai/`) | Yes (or `NVIDIA_API_KEY`) |
| `GEMINI_API_KEY1`–`GEMINI_API_KEY3` | Additional Gemini keys for `--workers 4` parallel sharding | Optional |
| `NVIDIA_API_KEY` | NVIDIA NIM API key (`https://integrate.api.nvidia.com/v1`, OCR, ASR, NIM LLM/VL) | Optional (required for NIM OCR/ASR/NIM models) |
| `NVIDIA_MAIN_MODEL` / `NVIDIA_VISION_MODEL` | Default NIM main (`nvidia/nemotron-3.5-lightning-30b-a3b`) & VL (`nvidia/nemotron-3.5-super-vl-120b-a12b`) models | Optional (overridable via CLI) |
| `LANGGRAPH_MAX_TOOL_ITERATIONS` | Tool-calling loop upper bound (default `12`) | Optional |
| `CACHE_DIR` | Incremental SQLite & creative analysis cache directory (default `.data_cache`) | Optional |
| `FFMPEG_PATH` / `TESSERACT_CMD` | Explicit binary paths if overriding auto-detection | Optional |

---

## 15. Reproducing `output.csv`, Evaluations & Submission Packaging

### Single Command to Reproduce the Submitted `output.csv` and Evaluator Reports
```bash
python code/main.py --run-all --mode llm --model gemini-3.5-flash-lite --vision-model gemini-3.5-flash-lite --prompt-version v4 --workers 4 --evaluate
```

*(Use `--workers 1` for a single Gemini API key, or omit `--model` / `--vision-model` to use NVIDIA NIM defaults.)*

### Other Useful CLI Workflows
```bash
# Inspect single case evidence only or full run
python code/main.py --case-id case_01 --evidence-only
python code/main.py --case-id case_01 --mode llm --model gemini-3.5-flash-lite --prompt-version v4

# Evaluate all 37 sample requests
python code/main.py --run-sample --mode llm --model gemini-3.5-flash-lite --vision-model gemini-3.5-flash-lite --prompt-version v4 --workers 4 --evaluate

# Run the 37-case sample benchmark comparison (F baseline + 3 Gemini versions)
python code/main.py --benchmark-sample --benchmark-profile gemini3 --workers 3

# Re-evaluate an existing output.csv without calling LLMs
python code/evaluation/main.py --output output.csv --dataset-split scored
```

### Submission Archives (Keep Untracked Outside Git)
- **`output.csv`**: Exact `500`-row CSV generated directly by `code/main.py --run-all ...` (UTF-8, LF, exact header).
- **`code.zip`**: Clean staging copy containing runnable `code/` (`README.md`, `main.py`, `requirements.txt`, `.env.example`, `data_foundation/`, `src/`, `evaluation/`, `tests/`) plus the `500` scored `.jsonl` traces — excluding `.env`, `__pycache__/`, `.pytest_cache/`, `dataset/`, and SQLite/creative caches.
- **`chat_transcript.zip`**: Root contains `log.txt` and `agent-trace.zip` (scrubbed JSONL coding session traces).

---

## 16. Testing & Code Quality

Verified across **`110` tests (`12` test modules)** plus static linting (`ruff check code`):

```bash
python -m ruff check code
python -m pytest code/tests -v
```

| Test Module | Count | Coverage Scope |
| --- | ---: | --- |
| `test_decision_engine.py` | `21` | OR-Tools CP-SAT optimization, 6-gate validation, repair, `37/37` `sample_output.csv` parity, CSV writer |
| `test_llm_client.py` | `16` | Multi-provider init, retry/backoff, `thought_signature`, JSON recovery, token ledger accuracy, secret redaction |
| `test_orchestrator_e2e.py` | `13` | All 26 states, conditional skipping, `REPAIR` loop, `NEEDS_CLARIFICATION`, CLI flags, `build_default_llm_client` |
| `test_canonical_data_layer.py` | `12` | Config, prompts, 17 Pydantic models, SQLAlchemy/Pandas loaders, temporal & version precedence, 18 quality rules |
| `test_evaluator.py` | `11` | Layer 1–3 metrics, zero-token math, trace temporal leakage detection, benchmark comparison, Markdown reports |
| `test_media_pipeline.py` | `10` | Image resize & path traversal guard, FFmpeg/OpenCV extraction, OCR/ASR retries, SHA-256 disk cache, correlation |
| `test_analytics_engine.py` | `7` | `Decimal` funnel metrics, A/B Fisher/chi-square pooling, financial formulas, rule precedence |
| `test_resolvers_and_quality.py` | `7` | `case_01`/`02`/`62` cutoffs, scope collision, `effective_on` limits, signed reconciliation, pooling |
| `test_normalizer.py` | `6` | Unicode dashes/quotes, age bands, bare language tags, carousel split, exact `Decimal` |
| `test_tool_registry.py` | `4` | All `83` registered tools (`82` spec + startup sync), validation errors, JSONL secret redaction |
| `test_langgraph_pipeline.py` | `2` | Data Foundation LangGraph node execution & graph topology |
| `test_incremental_ingestion.py` | `1` | SHA-256 manifest unchanged-skip vs incremental update |

---

## 17. Known Limitations & Verified Gaps

1. **Conservative `REPAIR` Fallback on `3 / 500` Scored Cases (`case_526`, `case_638`, `case_642`)**:
   - When an LLM proposal violates Gate 1–5 (`case_526`: cap exceed; `case_638`: `not_poolable` ad; `case_642`: `pending` secondary metric), `repair_allocation` clamps or drops infeasible legs conservatively without re-invoking OR-Tools on leftover feasible budget. All constraint, evidence, calculation, and schema checks remain `1.0000`, while Exact Decision Accuracy is `497/500` (`0.9940`). **Next step**: Invoke `solve_optimal_allocation` inside `repair_allocation` when valid capacity remains.
2. **Quota & Latency Limits on Partial NIM Matrix (`A_v1`) and Free-Tier Gemini Benchmark (`G2`, `G3`)**:
   - Cold-cache NVIDIA NIM averaged `151.76s/case` across 9 `A_v1` sample cases, preventing full 9-variant execution within deadline. Free-tier `gemini-3-flash` (`G2`) and `gemini-4-hydrogen` (`G3`) capped at `20` RPD (`5` RPM on `gemini-4-hydrogen`), failing mid-split after daily quota exhaustion. Live NIM/Gemini nondeterminism affects natural-language `rationale` and creative phrasing across re-runs, though allocations remain constrained by deterministic OR-Tools and 6-gate validation.
3. **NVIDIA Parakeet ASR Endpoint (`404`)**:
   - In the final 500-case run, `https://integrate.api.nvidia.com/v1/audio/transcriptions` returned HTTP `404` on call 1; `_UNAVAILABLE_ASR_URLS` fast-cached the 404 to prevent blocking the batch (`audio_transcript_unavailable`), relying on visual keyframe storyboards + OCR + `video_segment_metrics.sqlite` for video decisions.
4. **Unimplemented Optional Server/UI Packages**:
   - `fastapi`, `uvicorn`, and `streamlit` appear in `code/requirements.txt` from the target stack spec but are not implemented (`0` imports); interaction is strictly via CLI (`code/main.py`) and Python API.
5. **Auxiliary LLM Judge Not Run on Final 500 Cases**:
   - Layer 2 deterministic checks ran on all `500` cases (`Evidence = 1.0000`, `Hallucination = 0.0000`), while optional `--llm-judge` was intentionally kept `False`.

---

## 18. Challenge Quick-Reference Links

- [`problem_statement.md`](problem_statement.md) · [`dataset/output_json.md`](dataset/output_json.md) · [`AGENTS.md`](AGENTS.md)
- [`SUBMISSION.md`](SUBMISSION.md) · [`agent_trace_instructions.md`](agent_trace_instructions.md)
- [`code/README.md`](code/README.md) · [`code/evaluation/evaluation.md`](code/evaluation/evaluation.md) · [`code/evaluation/usage_report.md`](code/evaluation/usage_report.md) · [`code/evaluation/benchmark_comparison.md`](code/evaluation/benchmark_comparison.md)
- HackerRank Challenge Portal: <https://www.hackerrank.com/contests/hackerrank-orchestrate-december26/challenges/are-the-campaigns-working>
- HackerRank Orchestrate Help Guide: <https://help.hackerrank.com/articles/3728112689-hackerrank-orchestrate?lang=en#step-3-submit-your-work>
