# Marketing Campaign Decision Agent (HackerRank Orchestrate · December 2026)

A 26-state LangGraph marketing campaign decision agent with a deterministic SQLite/Pydantic Data Foundation, OR-Tools budget optimization, 6-gate constraint verification, multimodal creative inspection via NVIDIA NIM, and a 3-layer whole-agent evaluator.

---

## 1. Setup & Environment

### Requirements
- Python **3.12+**
- System or bundled `ffmpeg` (`imageio-ffmpeg` is included in `code/requirements.txt` and auto-resolved)
- Optional local OCR fallback: `tesseract` (`TESSERACT_CMD`)

### Install Dependencies
From the repository root:

```bash
python -m pip install -r code/requirements.txt
```

### Configure Environment Variables
Copy `code/.env.example` to `.env` at the repository root and set your API key(s) (never commit `.env` or hardcode keys):

```bash
cp code/.env.example .env
# Edit .env and set GEMINI_API_KEY=<your-gemini-key> and/or NVIDIA_API_KEY=<your-nvidia-nim-key>
```

Key configuration variables:
- `NVIDIA_API_KEY`: API key for NVIDIA NIM (`https://integrate.api.nvidia.com/v1`, OCR `nvidia/nemotron-ocr-v2` / `baidu/paddleocr`, main `nvidia/nemotron-3.5-lightning-30b-a3b`, vision `nvidia/nemotron-3.5-super-vl-120b-a12b`)
- `GEMINI_API_KEY` (and optional `GEMINI_API_KEY1`–`GEMINI_API_KEY3`): Google Gemini OpenAI-compatible keys (`https://generativelanguage.googleapis.com/v1beta/openai/`)
- `LANGGRAPH_MAX_TOOL_ITERATIONS`: tool-loop bound (default `12`)
- `CACHE_DIR`: local incremental cache directory (default `.data_cache`)

---

## 2. Reproducing `output.csv` & Running Benchmarks

### Reproduce Submitted `output.csv` (Single Command)
Run the winning LLM setup (`G1_flash_lite_v4`: `gemini-3.5-flash-lite` with `v4` compact optimized prompt and automatic `gemini-3.1-flash-lite` quota fallback) across all 500 scored requests and execute the 3-layer evaluator (writes `output.csv`, `code/evaluation/evaluation.md`, and `code/evaluation/usage_report.md`):

```bash
python code/main.py --run-all --mode llm --model gemini-3.5-flash-lite --vision-model gemini-3.5-flash-lite --prompt-version v4 --workers 4 --evaluate
```

*(Replace `--workers 4` with `--workers 1` if running with a single API key, or omit `--model`/`--vision-model` to run the default NVIDIA NIM models.)*

### Sample Run & Benchmark Profiles
Run the 37-case sample split, the 3-variant Gemini benchmark (`F`, `G1_flash_lite_v4`, `G2_flash3_v3`, `G3_hydrogen_v2`), or the full 9-variant NIM matrix:

```bash
# Evaluate on the 37 sample requests
python code/main.py --run-sample --evaluate

# Run the 3-variant Gemini benchmark comparison on the sample split
python code/main.py --benchmark-sample --benchmark-profile gemini3 --workers 3

# Run the standalone 3-layer evaluator against an existing output.csv
python code/evaluation/main.py --output output.csv --dataset-split scored
```

### Benchmark Summary (`sample` split = 37 cases; `scored` split = 500 cases)
- **37-Case Sample Comparison** (full table in `code/evaluation/benchmark_comparison.md`):
  - `F` (Python-only baseline, excluded from LLM selection): `37/37` (`Challenge Score 1.0000`, `0` tokens)
  - **`G1_flash_lite_v4`** (`gemini-3.5-flash-lite` + `v4`, **selected LLM winner**): `36/37` (`Challenge Score 0.9730`, `0.0000` hallucination, `$0.0796`, Cost-Norm Perf `452.18`) — single miss was a 6.9s RPM delay subsequently handled via `RetryInfo` parsing.
  - `G2_flash3_v3` (`gemini-3-flash-preview` + `v3`): `23/37` (`Challenge Score 0.6216`, capped at 20 RPD free-tier quota)
  - `G3_hydrogen_v2` (`gemini-4-hydrogen` + `v2`): `4/37` (`Challenge Score 0.1081`, capped at 20 RPD free-tier quota)
  - Partial NVIDIA `A_v1` (`nvidia/nemotron-3.5-lightning-30b-a3b` + `v1`) completed early sample cases cleanly (`~104.7s/case` cold cache) before switching to Gemini under time constraints.
- **Final 500-Case Scored Run (`output.csv`)**: `500/500` rows generated (`497/500` exact oracle match, `Challenge Score 0.9970`, `Constraint Compliance 1.0000` / `0` violations, `Evidence Correctness 1.0000`, `Output Schema Validity 1.0000`, `Hallucination Rate 0.0000`, `3,031,253` total tokens, `$0.269119` est. cost).

---

## 3. Architecture Overview

1. **Deterministic Data Foundation (`code/data_foundation/`)**:
   - Incrementally ingests `dataset/` CSVs, SQLite tables, campaign briefs, and media paths into `.data_cache/normalized.sqlite` with SHA-256 manifest fingerprinting (`manifest.json`).
   - Enforces `as_of` temporal cutoffs, `effective_on` ad-limit gating, superseded report resolution, market/scope collision checks, and A/B delivery poolability rules.
2. **26-State LangGraph Orchestrator (`code/src/agent/orchestrator.py`)**:
   - Executes deterministic phases (`RECEIVED` → `VALIDATING` → `CONTEXT_LOADING` → `RULE_EXTRACTION` → `SCOPE_RESOLUTION` → `DELIVERY_RESOLUTION` → `REPORT_RESOLUTION` → `TEMPORAL_VALIDATION` → `METRIC_VALIDATION` → `AD_RESOLUTION` → `AD_LIMIT_RESOLUTION` → `AB_TEST_ANALYSIS` → `MEDIA_RESOLUTION` → conditional `IMAGE_ANALYSIS`/`VIDEO_ANALYSIS` → `CREATIVE_EVIDENCE_BUILDING` → `PERFORMANCE_ANALYSIS` → `FINANCIAL_CALCULATION` → `CANDIDATE_GENERATION` → `ALLOCATION_OPTIMIZATION` → `DECISION_VALIDATION` → conditional `REPAIR` → `OUTPUT_FORMATTING` → `COMPLETED` / `FAILED` / `NEEDS_CLARIFICATION`).
   - Persists sanitized per-case execution traces (`.data_cache/traces/<case_id>.jsonl`) without chain-of-thought or secret leakage.
3. **Multimodal Creative & A/B Comparison Engine (`code/src/media/`, `code/src/analytics/`)**:
   - Inspects active image creatives and extracted video storyboard keyframes via `nvidia/nemotron-3.5-super-vl-120b-a12b`, OCR (`nvidia/nemotron-ocr-v2` / `baidu/paddleocr`), and ASR (`nvidia/parakeet-tdt-0.6b-v3`), correlated against `video_segment_metrics.sqlite`.
   - Evaluates completed A/B comparisons strictly when arms are poolable and reported by `as_of`, computes exact Fisher/chi-square significance and lifts, and checks proposed test cost and settlement-deadline feasibility against remaining unallocated budget.
4. **OR-Tools Optimization & 6-Gate Deterministic Validator (`code/src/decision/`)**:
   - Solves exact constrained budget allocations using OR-Tools CP-SAT across `cost_per_outcome`, `max_confirmed_outcomes`, and `net_value` objectives (including shared caps, indivisible blocks, and fixed booking bundles).
   - Verifies every candidate across 6 deterministic gates (Eligibility, Scope Capacity & Budget Reconciliation, Ad Limits, Temporal Validity, Financial & Secondary Limits, and Output CSV Schema) with automatic `REPAIR` recovery.
5. **3-Layer Whole-Agent Evaluator & Sequential Benchmark (`code/evaluation/`)**:
   - **Layer 1 (Challenge Benchmark)**: Validates the 8-column UTF-8 LF `output.csv` contract (`null` pending vs numeric `0`), 6-gate business/temporal compliance, calculation accuracy, and reference/oracle decision match.
   - **Layer 2 (Agent Evaluation)**: Verifies `evidence_refs_json` grounding (no future/superseded leakage or fabricated IDs), `tool_selection_accuracy`, `tool_argument_accuracy`, `tool_efficiency`, `hallucination_rate`, and optional auxiliary `--llm-judge` (strictly OFF by default). Generates per-case `Evidence / Reasoning / Decision` verdicts in `code/evaluation/evaluation.md`.
   - **Layer 3 (Efficiency Benchmark)**: Aggregates actual API usage metadata (`TokenUsageLedger`) into `code/evaluation/usage_report.md` and `code/evaluation/benchmark_comparison.md`.

---

## 4. Model Pricing, Caching & Reproducibility

### Reference Pricing Table (`DEFAULT_MODEL_PRICING`, USD per 1M Tokens)

| Model ID | Role | Input / 1M | Output / 1M |
| --- | --- | ---: | ---: |
| `gemini-3.5-flash-lite` | Primary LLM & multimodal vision | $0.075 | $0.30 |
| `gemini-3.1-flash-lite` | Automatic high-quota LLM/vision fallback | $0.075 | $0.30 |
| `gemini-3-flash-preview` | Gemini 3 Flash benchmark variant | $0.15 | $0.60 |
| `gemini-4-hydrogen` | Gemini 4 Hydrogen benchmark variant | $0.30 | $1.20 |
| `nvidia/nemotron-3.5-lightning-30b-a3b` | NVIDIA NIM main model / fallback | $0.15 | $0.60 |
| `thinkingmachines/inkling-2-mini` | Benchmark comparison candidate | $0.05 | $0.20 |
| `nvidia/nemotron-3.5-super-vl-120b-a12b` | NVIDIA NIM multimodal VL / fallback | $0.60 | $2.40 |
| `nvidia/nemotron-ocr-v2` | Creative OCR | $0.10 | $0.10 |
| `baidu/paddleocr` | OCR fallback | $0.05 | $0.05 |
| `nvidia/parakeet-tdt-0.6b-v3` | Video audio ASR | $0.10 | $0.10 |

### Reproducibility & Nondeterminism Notes
- **Deterministic Core**: Data ingestion, temporal filtering, metric computation, OR-Tools CP-SAT solving, and 6-gate validation are 100% deterministic. Any invalid LLM allocation proposal is automatically caught and repaired by Gate 1–6 deterministic guards.
- **LLM Nondeterminism**: Natural-language `rationale`, creative edit wording, and proposed test framing may vary slightly across live NIM API calls even at low temperature.
- **Caching**: Normalized SQLite tables (`.data_cache/normalized.sqlite`), SHA-256-keyed VL/OCR/ASR creative analyses (`.data_cache/creative_cache/`), and sequential benchmark checkpoints (`.data_cache/benchmark/`) ensure fast, resumable execution without redundant API calls.

---

## 5. Tests

```bash
python -m pytest code/tests -v
```
