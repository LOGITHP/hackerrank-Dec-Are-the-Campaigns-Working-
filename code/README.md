# Marketing Campaign Decision Agent — Solution & Technical Reference (`code.zip`)

Self-contained solution documentation for the **HackerRank Orchestrate · December 2026 (*Are the Campaigns Working?*)** challenge. Implements a **26-state LangGraph orchestrator**, **83 typed domain tools**, **deterministic SQLite/Pydantic Data Foundation**, **multimodal image/video/OCR/ASR creative analyzer**, **SciPy/Statsmodels A/B statistical engine**, **Google OR-Tools CP-SAT budget optimizer**, **6-gate deterministic validator**, and **3-layer whole-agent evaluator**.

> **Verified Final Run (`output.csv`)**: `500 / 500` scored requests completed (`0` failed, `0` clarifications), `497 / 500` (`0.9970` Challenge Score, `1.0000` Constraint Compliance / `0` violations, `1.0000` Schema Validity, `1.0000` Evidence Correctness, `0.0000` Hallucination Rate), `3,031,253` total tokens across `871` live API calls (`$0.269119` total estimated cost, `$0.000538`/request). See [Section 8](#8-known-limitations--verified-gaps) for the exact root causes of the 3 `REPAIR` suboptimality cases (`case_526`, `case_638`, `case_642`).

---

## 1. End-to-End Architecture & Execution Flow

### 1.1 Overall Solution Architecture

```mermaid
flowchart TD
    IN["CLI / Python API (main.py / agent_runner.py)"] --> SYNC["Incremental SHA-256 Sync (data_foundation/ingestion.py)"]
    DS[("dataset/ SQLite, CSVs, briefs, media/")] --> SYNC
    SYNC --> DB[(".data_cache/normalized.sqlite + manifest.json")]
    DB --> PKG["CaseEvidencePackage Builder (as_of Cutoff + Snapshot + Pooling)"]
    PKG --> LG["26-State LangGraph Orchestrator (src/agent/orchestrator.py)"]

    subgraph AGENT["LangGraph Core Subsystems"]
        direction TB
        TOOLS["83 Typed Tools (src/tools/)"]
        AB["A/B Statistics Engine (src/analytics/ab_statistics.py)"]
        MM["Multimodal Media Pipeline (src/media/)"]
        FIN["Decimal Financial Calculator (src/analytics/financial_calculator.py)"]
        LLM["Multi-Provider LLM Client (src/llm/llm_client.py)"]
        OPT["OR-Tools CP-SAT Optimizer (src/decision/optimizer.py)"]
        VAL["6-Gate DecisionValidator + Bounded REPAIR (src/decision/validator.py)"]
        TOOLS --> AB --> MM --> FIN --> LLM --> OPT --> VAL
    end

    LG --> AGENT
    AGENT --> TRACES[("traces/*.jsonl")]
    AGENT --> LEDGER["TokenUsageLedger"]
    VAL --> CSV[("output.csv (UTF-8, LF, 8 Columns)")]
    CSV --> EVAL["3-Layer Whole-Agent Evaluator (evaluation/main.py)"]
    TRACES --> EVAL
    LEDGER --> EVAL
    EVAL --> RPT1[("evaluation/evaluation.md")]
    EVAL --> RPT2[("evaluation/usage_report.md")]
```

### 1.2 26-State LangGraph State Machine (`ExecutionPhase`)

Defined verbatim in [`src/agent/execution_state.py`](src/agent/execution_state.py) (`26` states):

```mermaid
flowchart TD
    RECEIVED --> VALIDATING
    VALIDATING -->|Valid| CONTEXT_LOADING
    VALIDATING -->|Invalid| FAILED
    CONTEXT_LOADING --> RULE_EXTRACTION --> SCOPE_RESOLUTION --> DELIVERY_RESOLUTION
    DELIVERY_RESOLUTION --> REPORT_RESOLUTION --> TEMPORAL_VALIDATION --> METRIC_VALIDATION
    METRIC_VALIDATION --> AD_RESOLUTION --> AD_LIMIT_RESOLUTION --> AB_TEST_ANALYSIS
    AB_TEST_ANALYSIS --> MEDIA_RESOLUTION
    MEDIA_RESOLUTION -->|Images Present| IMAGE_ANALYSIS
    MEDIA_RESOLUTION -->|Videos Only| VIDEO_ANALYSIS
    MEDIA_RESOLUTION -->|Text Only| CREATIVE_EVIDENCE_BUILDING
    IMAGE_ANALYSIS -->|Videos Present| VIDEO_ANALYSIS
    IMAGE_ANALYSIS -->|No Videos| CREATIVE_EVIDENCE_BUILDING
    VIDEO_ANALYSIS --> CREATIVE_EVIDENCE_BUILDING --> PERFORMANCE_ANALYSIS --> FINANCIAL_CALCULATION
    FINANCIAL_CALCULATION -->|Critical Input Missing| NEEDS_CLARIFICATION
    FINANCIAL_CALCULATION -->|Ready| CANDIDATE_GENERATION
    CANDIDATE_GENERATION -->|Fatal API Error| FAILED
    CANDIDATE_GENERATION --> ALLOCATION_OPTIMIZATION --> DECISION_VALIDATION
    DECISION_VALIDATION -->|All 6 Gates Pass| OUTPUT_FORMATTING --> COMPLETED
    DECISION_VALIDATION -->|Gate Error & Retries Left| REPAIR --> DECISION_VALIDATION
    DECISION_VALIDATION -->|Exhausted| FAILED
```

### 1.3 Multimodal Creative Pipeline

```mermaid
flowchart LR
    MEDIA["Ad media_path (Carousels Preserved)"] --> GUARD["Path Traversal Check (src/media/asset_loader.py)"]
    GUARD -->|JPG / PNG| IMG["Pillow Resize <=1280px & Base64"]
    GUARD -->|MP4 Video| VID["FFmpeg + OpenCV Frame & WAV Extraction (Max 8 Frames)"]
    IMG --> OCR1["OCR: nemotron-ocr-v2 -> paddleocr -> Tesseract"]
    VID --> OCR2["Keyframes OCR (Capped at 3 Frames)"]
    VID --> ASR["ASR: nvidia/parakeet-tdt-0.6b-v3 (404/405 Cached)"]
    IMG --> VL["Vision LLM (gemini-3.5-flash-lite / nemotron-3.5-super-vl)"]
    VID --> VL
    OCR1 --> CACHE["SHA-256 Disk Cache (.data_cache/creative_cache/)"]
    OCR2 --> CACHE
    ASR --> CACHE
    VL --> CACHE
    CACHE --> CORR["Correlation + video_segment_metrics.sqlite"]
    CORR --> EVID["CreativeEvidence (Subjective Scores Excluded from Weights)"]
```

### 1.4 Canonical SQLite Schema Relationships

```mermaid
erDiagram
    CAMPAIGN_BRIEFS ||--o{ MARKETING_REQUESTS : "campaign_id (30 briefs to 537 requests)"
    CAMPAIGN_BRIEFS ||--o{ ADS : "campaign_id (221)"
    MARKETING_REQUESTS ||--o{ CASE_SCOPES : "case_id (1,239)"
    CASE_SCOPES ||--o{ DELIVERY_REPORT : "scope_id (2,155)"
    ADS ||--o{ DELIVERY_REPORT : "ad_id"
    ADS ||--o{ AD_LIMITS : "ad_id (792)"
    CASE_SCOPES ||--o{ AD_LIMITS : "scope_id"
    DELIVERY_REPORT ||--o{ OUTCOME_REPORTS : "delivery_id (4,571)"
    DELIVERY_REPORT ||--o{ SECONDARY_REPORTS : "delivery_id (2,193)"
    DELIVERY_REPORT ||--o{ AB_TESTS : "delivery_id (210)"
    DELIVERY_REPORT ||--o{ VIDEO_SEGMENT_METRICS : "delivery_id (594)"
```

---

## 2. How Comparisons, Temporal Filtering, Optimization & Validation Work

### 2.1 How the Agent Uses Comparison Results (`comparisons_json`)
- **Completed A/B Comparisons (`status="analyzed"`)**: [`src/analytics/ab_statistics.py`](src/analytics/ab_statistics.py) and [`data_foundation/resolvers.py`](data_foundation/resolvers.py) enforce `reported_on <= as_of`, inspect every `delivery_id` per `arm_id`, verify whether multi-delivery arms are statistically poolable (`metrics_blocked_by_pooling`), compute **Fisher exact** or **chi-square** two-sided significance and lift, and report primary/secondary metric outcomes and limit compliance per arm. Specific creative elements receive credit only when `varied` and `held_fixed` actually isolate that change.
- **Proposed Future Tests (`status="proposed"`)**: When evidence is insufficient or the client asks what to test next, the agent outputs `comparison_id: null`, `arms`, `varied`, `held_fixed`, and a clear `decision_rule` (`primary` and `secondary` thresholds that would flip the rollout). When test prices or result deadlines are supplied in the request, Python calculates `estimated_cost_usd` (`arm1 + arm2 + fees`), checks `fits_budget` against post-rollout `available_for_test_usd == unallocated_budget_usd`, and checks `fits_deadline` against delivery + reporting settlement days. `unallocated_budget_usd` reflects rollout allocations alone.

### 2.2 How the 3-Layer Evaluator Reviews Decisions (`evaluation/main.py`)
1. **Layer 1 — Challenge Benchmark**: Checks the 8-column UTF-8 LF `output.csv` contract (`validate_output_schema`), executes 6 deterministic gates via `DecisionValidator`, verifies arithmetic precision on primary/secondary metrics & budget math (`calculation_accuracy`), and compares allocations/unallocated budget against `sample_output.csv` (sample split) or the OR-Tools oracle (scored split) to compute `challenge_score`.
2. **Layer 2 — Agent Trajectory & Grounding**: Audits `.data_cache/traces/<case_id>.jsonl` (`tool_selection_accuracy`, `tool_argument_accuracy`, `tool_efficiency`, step count, `REPAIR` retries) and verifies every `source_id` in `evidence_refs_json` against `CaseEvidencePackage` and `extract_forbidden_temporal_source_ids` (`hallucination_rate`, `evidence_correctness`). Writes per-case `Evidence | Reasoning | Decision` verdicts in [`evaluation/evaluation.md`](evaluation/evaluation.md). Optional `--llm-judge` is **OFF by default**.
3. **Layer 3 — Efficiency & Cost**: Aggregates actual OpenAI SDK `response.usage` tokens (input, output, cached input, reasoning tokens) and latency from `TokenUsageLedger` into [`evaluation/usage_report.md`](evaluation/usage_report.md) and [`evaluation/benchmark_comparison.md`](evaluation/benchmark_comparison.md).

### 2.3 Creative Evidence Separation & 6 Deterministic Gates
- **Subjective vs Measured**: Vision LLM ratings (`message_clarity`, `cta_visibility`, etc.) inform `creative_recommendations_json` only and are **never** fed as objective weights into `optimizer.py`. Grounded `creative_recommendations[].source_id` fields are validated against verified case IDs (`evidence_manager.py`).
- **6 Validator Gates (`src/decision/validator.py`)**: (1) Scope Eligibility & Poolability, (2) Request Budget, Scope Caps & Unallocated USD Reconciliation, (3) Effective-Dated `ad_limits`, Shared Multi-Ad Caps, Indivisible Blocks, Reservation Limits & Fixed Booking Bundles, (4) Temporal Cutoff (`as_of` / `effective_on`) on cited sources & A/B comparisons, (5) Confirmed Primary Status & Compliant Secondary Limit (`>=`/`<=`/`<`/`>`/`==`), (6) Strict 8-column JSON Contract. Valid suboptimal LLM proposals are automatically upgraded to the OR-Tools CP-SAT optimum before validation (`orchestrator.py`).

---

## 3. Benchmarking, Failure Modes & Version Progression

### 3.1 Prompt Variants Benchmarked (`src/prompts/variants/`)
- `v1_basic.txt` (`924` chars): Minimal role, tool overview, JSON schema.
- `v2_rule_aware.txt` (`1,164` chars): Explicit `scope_id` uniqueness, `as_of`/`effective_on`, snapshot reconciliation, shared/bundle caps.
- `v3_evidence_first.txt` (`834` chars): Strict `CaseEvidencePackage` & `source_id` citation discipline, visual vs outcome separation.
- `v4_compact_optimized.txt` (`568` chars): High-density compressed rules minimizing input token spend and tool turns.

### 3.2 37-Case Sample Benchmark Comparison ([`evaluation/benchmark_comparison.md`](evaluation/benchmark_comparison.md))

| Exp ID | Mode | Model | Prompt | Pass | Challenge Score | Constraint Comp | Halluc Rate | Total Tokens | Cost (USD) | Avg Latency (s) | Cost-Norm Perf | Efficiency Score |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `F` | `deterministic` | `deterministic-python-ortools` | `none` | `37/37` | `1.0000` | `1.0000` | `0.0000` | `0` | `$0.000000` | `3.086` | `0.00` | `0.0000` |
| **`G1_flash_lite_v4`** | **`llm`** | **`gemini-3.5-flash-lite`** | **`v4`** | **`36/37`** | **`0.9730`** | **`0.9730`** | **`0.0000`** | **`867,797`** | **`$0.079614`** | **`17.234`** | **`452.18`** | **`0.0404`** |
| `G2_flash3_v3` | `llm` | `gemini-3-flash-preview` | `v3` | `23/37` | `0.6216` | `0.6216` | `0.0000` | `670,268` | `$0.075498` | `9.135` | `304.64` | `0.0213` |
| `G3_hydrogen_v2` | `llm` | `gemini-4-hydrogen` | `v2` | `4/37` | `0.1081` | `0.1081` | `0.0000` | `594,917` | `$0.118943` | `4.186` | `33.63` | `0.0007` |

- **Why `G1_flash_lite_v4` Won**: Highest accuracy (`36/37`), best Cost-Normalized Performance (`452.18`), best Efficiency Score (`0.0404`), `0.0000` hallucination rate (`F` is excluded from LLM winner selection as reference baseline).
- **Failure Modes Across Benchmarked & Partial Models (Trace-Verified)**:
  - **`G1_flash_lite_v4` (`1` failure: `case_22`)**: Hit HTTP `429 RESOURCE_EXHAUSTED` free-tier RPM limit (`15` RPM, `RetryInfo.retryDelay: 6s` / `6.91s`) prior to commit `0bc5fc4` adding `RetryInfo` delay parsing & `gemini-3.1-flash-lite` quota fallback. Resolved before the 500-case production run (`0` API failures).
  - **`G2_flash3_v3` (`14` failures)** & **`G3_hydrogen_v2` (`33` failures)**: Hit HTTP `429` daily free-tier RPD quotas (`20` RPD limit: `14/14 PerDay` on `gemini-3-flash`; `32 PerDay` + `1 PerMinute` `5`-RPM limit on `gemini-4-hydrogen`).
  - **Partial NVIDIA NIM `A_v1` (`9/9` sample cases completed before deadline pivot)**: `nvidia/nemotron-3.5-lightning-30b-a3b` + `v1` completed `9/9` sample cases (`532` total calls: `76` LLM, `171` VL, `279` OCR, `6` ASR; `1,243,275` total tokens) at **`151.76s/case`** cold-cache latency — proving mathematically sound but too slow for 296 matrix runs + 500 scored cases before submission deadline.

### 3.3 Final 500-Case Scored Run Results ([`evaluation/evaluation.md`](evaluation/evaluation.md) & [`evaluation/usage_report.md`](evaluation/usage_report.md))

- **Completion**: **`500 / 500`** rows generated (`0` failed, `0` clarifications).
- **Layer 1 & 2 Scores**: `497 / 500` PASS (**`Challenge Score 0.9970`**, `Exact Acc 0.9940`, `Calculation Acc 1.0000`, `Constraint Compliance 1.0000` [`0` violations], `Output Schema Validity 1.0000`, `Evidence Correctness 1.0000`, `Tool Selection 1.0000`, `Tool Argument Accuracy 1.0000`, `Tool Efficiency 0.9943`, `Hallucination Rate 0.0000`, `avg 22.06 steps/case`, `4` `REPAIR` retries).
- **Root Cause of the `3` `FAIL` Cases (`case_526`, `case_638`, `case_642`)**: All 3 passed Evidence and Reasoning and passed all 6 validation gates (`0` constraint violations) after 1 `REPAIR` loop. Because the initial LLM candidates failed Gate 2/3 (`case_526`), Gate 1/5 (`case_638`: `not_poolable`), or Gate 5 (`case_642`: `pending` secondary metric), they routed through `repair_allocation`, which conservatively clamped/dropped violating legs instead of re-solving leftover feasible budget with OR-Tools (`0497a1a`'s OR-Tools optimality upgrade ran only on initially *valid* suboptimal LLM proposals).

### 3.4 Token Usage, Costs & Creative Cache (`evaluation/usage_report.md`)

| Provider | Model | Calls | Input Tokens | Output Tokens | Cached Input | Reasoning | Total Tokens | Est. Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Google Gemini API | `gemini-3.1-flash-lite` | `402` | `1,166,150` | `148,684` | `0` | `0` | `1,314,834` | `$0.132073` |
| Google Gemini API | `gemini-3.5-flash-lite` | `422` | `1,679,505` | `36,914` | `416,578` | `0` | `1,716,419` | `$0.137046` |
| NVIDIA NIM | `nvidia/nemotron-ocr-v2` | `46` | `0` | `0` | `0` | `0` | `0` | `$0.000000` |
| NVIDIA NIM | `nvidia/parakeet-tdt-0.6b-v3` | `1` | `0` | `0` | `0` | `0` | `0` | `$0.000000` |
| **TOTAL** | **All Models** | **`871`** | **`2,845,655`** | **`185,598`** | **`416,578`** | **`0`** | **`3,031,253`** | **`$0.269119`** |

- **Per-Request Averages**: `6,062.51` total tokens/request (`5,691.31` input + `371.20` output), **`$0.000538`/request** (`9.1855s` avg latency, `Efficiency Score 0.1640`, `Cost-Norm Perf 1852.33`).
- **Warm Creative Cache Context**: `.data_cache/creative_cache/` held `1,375` SHA-256-keyed creative analyses (`811` images: `361` `gemini-3.5-flash-lite`, `422` `gemini-3.1-flash-lite`, `28` `nvidia/nemotron-3.5-super-vl-120b-a12b`; `564` videos: `289` `gemini-3.5-flash-lite`, `259` `gemini-3.1-flash-lite`, `16` `nvidia/nemotron-3.5-super-vl-120b-a12b`) reused across overlapping campaign assets during the 500-case run.
- **Scored Traces**: `500` sanitized `<case_id>.jsonl` execution traces (`state_transition`, `state_skipped`, `tool_call`, `validation`, `run_summary`) are packaged alongside these reports in `code.zip` (`traces/` / `.data_cache/traces/`).

### 3.5 Version Improvements Summary

- **V0–V1 (`Data Foundation`)**: Incremental SHA-256 ingestion, 17 Pydantic canonical entities, 18 quality rules, temporal & pooling isolation.
- **V2 (`Multimodal + LLM + Analytics`)**: Dual Gemini/NIM SDK client, Pillow/OpenCV/FFmpeg + VL/OCR/ASR + disk cache, SciPy/Statsmodels A/B & `Decimal` calculators.
- **V3–V4 (`Optimizer + 83 Tools + 26-State Orchestrator + Evaluator`)**: OR-Tools CP-SAT solver, 6-gate deterministic validator, LangGraph state machine, 3-layer evaluator, prompt variants `v1..v4`.
- **V5–V6 (`Scaling, Grounding & Optimality`)**: Case-package context cache (`5.26s/case` -> `~0.1s`), 4-key parallel sharding (`151.76s/case` cold NIM -> `9.19s/case` scored), `RetryInfo` + `PerDay` blacklisting, creative `source_id` grounding, valid suboptimal -> OR-Tools upgrade, unified `build_default_llm_client`, ASR thread lock, and `AIza...` redaction.

---

## 4. Technology Stack & Tool Inventory

- **Core Stack**: Python `3.12`, `langgraph>=1.0.0`, `langchain-core>=1.0.0`, `openai>=1.50.0`, `pydantic>=2.0.0`, `pandas>=2.2.0`, `sqlalchemy>=2.0.0`, `ortools>=9.10.0`, `scipy>=1.13.0`, `statsmodels>=0.14.0`, `pillow>=10.0.0`, `opencv-python>=4.9.0`, `imageio-ffmpeg>=0.5.0`, `pytesseract>=0.3.10`, `tenacity>=9.0.0`, `python-dotenv>=1.0.0`, `requests>=2.32.0`, `pytest>=8.0.0`, `ruff`.
- **Note on `requirements.txt`**: `fastapi`, `uvicorn`, and `streamlit` are declared in [`requirements.txt`](requirements.txt) as unimplemented optional dependencies (`0` source imports); all functionality executes via [`main.py`](main.py) / [`evaluation/main.py`](evaluation/main.py) CLI or Python imports.
- **83 Registered Tools (`src/tools/tool_registry.py`)**: `request` (`8`), `scope` (`6`), `delivery` (`4`), `report` (`10`), `advertisement` (`6`), `experiment` (`8`), `media` (`18`), `analytics` (`12`), `decision` (`10`) = `82` spec tools + `1` startup `sync_data_foundation`.

---

## 5. Setup & Installation

Run from the repository root containing `dataset/` and `code/`:

```bash
python -m pip install -r code/requirements.txt
cp code/.env.example .env
# Edit .env and set GEMINI_API_KEY (optional GEMINI_API_KEY1..3) and/or NVIDIA_API_KEY
```

### Environment Variables

| Variable | Default / Purpose | Required |
| --- | --- | --- |
| `GEMINI_API_KEY` | Primary Google Gemini OpenAI-compatible key | Yes (or `NVIDIA_API_KEY`) |
| `GEMINI_API_KEY1`–`GEMINI_API_KEY3` | Parallel worker keys (`--workers 4`) | Optional |
| `NVIDIA_API_KEY` | NVIDIA NIM key (`https://integrate.api.nvidia.com/v1`, OCR, ASR) | Optional |
| `NVIDIA_MAIN_MODEL` / `NVIDIA_VISION_MODEL` | Default NIM models (`nemotron-3.5-lightning-30b-a3b`, `nemotron-3.5-super-vl-120b-a12b`) | Optional |
| `LANGGRAPH_MAX_TOOL_ITERATIONS` | Bounded tool loop iterations (`12`) | Optional |
| `CACHE_DIR` | SQLite & creative cache directory (`.data_cache`) | Optional |
| `FFMPEG_PATH` / `TESSERACT_CMD` | Optional explicit media/OCR binary overrides (`imageio-ffmpeg` auto-resolves by default) | Optional |

---

## 6. Reproducing `output.csv` & Running Benchmarks

### Reproduce Submitted `output.csv` (Single Command)
```bash
python code/main.py --run-all --mode llm --model gemini-3.5-flash-lite --vision-model gemini-3.5-flash-lite --prompt-version v4 --workers 4 --evaluate
```

*(Pass `--workers 1` if using a single Gemini key, or omit `--model`/`--vision-model` to run default NVIDIA NIM models.)*

### Sample, Benchmark & Standalone Evaluation Commands
```bash
# Single case inspection or execution
python code/main.py --case-id case_01 --evidence-only
python code/main.py --case-id case_01 --mode llm --model gemini-3.5-flash-lite --prompt-version v4

# All 37 sample cases
python code/main.py --run-sample --mode llm --model gemini-3.5-flash-lite --vision-model gemini-3.5-flash-lite --prompt-version v4 --workers 4 --evaluate

# 37-case Gemini benchmark comparison (F + G1 + G2 + G3)
python code/main.py --benchmark-sample --benchmark-profile gemini3 --workers 3

# Re-run 3-layer evaluator on an existing output.csv
python code/evaluation/main.py --output output.csv --dataset-split scored
```

---

## 7. Pricing Reference, Reproducibility & Tests

### Model Pricing Reference (`src/llm/llm_client.py`)

| Model ID | Role | Input / 1M | Output / 1M |
| --- | --- | ---: | ---: |
| `gemini-3.5-flash-lite` | Winning main LLM & multimodal VL | $0.075 (shown as `$0.08` in 2-dp table) | $0.30 |
| `gemini-3.1-flash-lite` | Automatic high-quota LLM & VL fallback | $0.075 (shown as `$0.08` in 2-dp table) | $0.30 |
| `gemini-3-flash-preview` | Benchmark comparison candidate (`G2`) | $0.15 | $0.60 |
| `gemini-4-hydrogen` | Benchmark comparison candidate (`G3`) | $0.30 | $1.20 |
| `nvidia/nemotron-3.5-lightning-30b-a3b` | NVIDIA NIM main model / fallback (`A_v1`) | $0.15 | $0.60 |
| `nvidia/nemotron-3.5-super-vl-120b-a12b` | NVIDIA NIM multimodal VL / fallback | $0.60 | $2.40 |
| `nvidia/nemotron-ocr-v2` / `baidu/paddleocr` | Cloud OCR / fallback | $0.10 / $0.05 | $0.10 / $0.05 |
| `nvidia/parakeet-tdt-0.6b-v3` | Cloud video audio ASR | $0.10 | $0.10 |

- **Nondeterminism**: Live LLM phrasing (`rationale`, creative text, proposed test text) and quota-driven fallback timing vary across live API runs; deterministic ingestion, temporal rules, financial arithmetic, OR-Tools optimization, and 6-gate validation keep hard decisions reproducible.
- **Test Suite**: Run `python -m ruff check code && python -m pytest code/tests -v` (`110` tests across `12` files + `ruff` lint checks).

---

## 8. Known Limitations & Verified Gaps

1. **`REPAIR` Path Suboptimality on `3 / 500` Scored Cases (`case_526`, `case_638`, `case_642`)**: Conservative constraint clamping/dropping inside `repair_allocation` yields `Valid=True` (`0` violations) without calling OR-Tools to re-allocate remaining budget (`497/500` exact oracle match, `0.9970` Challenge Score).
2. **Quota/Latency Bounds on `G2`, `G3`, and Partial `A_v1`**: Free-tier `20`-RPD / `5`-RPM limits caused `G2` (`14/37` fails) and `G3` (`33/37` fails) to abort mid-split; cold-cache NIM `A_v1` averaged `151.76s/case` across `9` completed sample cases.
3. **NVIDIA Parakeet ASR `404`**: `integrate.api.nvidia.com/v1/audio/transcriptions` returned `404` on call 1 and was cached in `_UNAVAILABLE_ASR_URLS` (`ocr_and_asr.py`), gracefully degrading to frame storyboards, OCR, and `video_segment_metrics.sqlite`.
4. **Unimplemented UI/HTTP Packages**: `fastapi`, `uvicorn`, and `streamlit` in `requirements.txt` are unused (`0` imports).
5. **Auxiliary LLM Judge**: Intentionally disabled (`--llm-judge` OFF) during the 500-case run; Layer 2 rests on deterministic grounding and trajectory verification (`Evidence = 1.0000`, `Hallucination = 0.0000`).
