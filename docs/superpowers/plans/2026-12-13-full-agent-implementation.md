# Full Marketing Campaign Decision Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the complete deterministic + multimodal LangGraph marketing decision agent, full typed tool registry, OR-Tools/SciPy/Statsmodels analytics & allocation engine, evaluator, optional FastAPI/Streamlit surfaces, and full 500-case execution pipeline.

**Architecture:** Deterministic Python modules (`code/data_foundation/` + `code/src/data/`, `analytics/`, `decision/`) handle incremental ingestion, SQLAlchemy/Pandas normalization, temporal cutoffs, `Decimal` financial formulas, A/B statistics, and `OR-Tools` optimization; `code/src/media/` handles Pillow/OpenCV/FFmpeg preprocessing plus NVIDIA NIM OCR/ASR/`Nemotron 3.5 Super VL` creative analysis with SHA-256 caching; `code/src/agent/orchestrator.py` runs a bounded 26-state LangGraph `StateGraph` orchestrated by `Nemotron 3.5 Lightning` over typed tools in `code/src/tools/`.

**Tech Stack:** Python 3.12, LangGraph, LangChain Core, NVIDIA NIM (`nvidia/nemotron-3.5-lightning-30b-a3b`, `nvidia/nemotron-3.5-super-vl-120b-a12b`, `nemotron-ocr-v2`, `parakeet-tdt-0.6b-v3`), OpenAI Python SDK, Pandas, SQLite + SQLAlchemy, Pydantic, Pillow, OpenCV, FFmpeg (`imageio-ffmpeg`), SciPy, Statsmodels, OR-Tools, FastAPI, Streamlit, python-dotenv, Tenacity, Pytest.

**Spec:** `docs/superpowers/specs/2026-12-13-full-agent-architecture-design.md`

---

## Global Constraints

- Never mutate or delete raw files inside `dataset/`; all derived stores and caches live under `.data_cache/`.
- Startup incremental sync (`sync_data_foundation_tool`) runs at graph entry and skips unchanged feeds based on SHA-256 + schema/normalization version.
- Preserve all raw strings alongside normalized matching fields; never infer missing `language`, `ad_copy`, `cta`, or guess region subtags for bare language codes (`en`, `vi`).
- Use `Decimal` (never float) for all USD amounts, caps, fees, rates, and net-value calculations; enforce `reported_on <= as_of` and `effective_on <= as_of` on `ad_limits`.
- Never execute arbitrary LLM-generated SQL or Python; all DB/math/constraint operations go through registered typed tools.
- Never hardcode API keys or secrets; load all runtime credentials via `python-dotenv` from repo-root `.env` and exclude `.env` from `code.zip`.
- Guard all media paths strictly inside `dataset/media/` and load actual image/video bytes rather than guessing from filenames.
- Final `output.csv` must match the exact 8-column contract, UTF-8 LF encoding, compact single-line JSON arrays (`[]` empty, `null` pending, `0` measured zero), and 500 rows matching `dataset/marketing_requests.csv`.

## Review Focus

- **Authoritative snapshot vs late noisy export (`delivery_1061`):** An unreconciled operational dashboard export dated after a signed reconciliation must not overwrite the signed count; pinned by Task 1 `test_report_version_resolver_precedence`.
- **Non-poolable multi-delivery A/B arms (`ab-test_219` vs `ab-test_412`):** Audience-expansion refill blocks must fail comparability/pooling validation while disjoint roster blocks pool cleanly; pinned by Task 4 `test_ab_statistics_pooling_and_small_sample_fisher`.
- **Indivisible blocks, shared multi-ad caps (`case_82`), and mutually exclusive bundles (`case_442`):** OR-Tools solver must reject partial allocations on indivisible blocks, enforce combined spend caps across `ad_ids`, and enforce both combined and per-market secondary limits; pinned by Task 5 `test_optimizer_handles_shared_caps_indivisible_and_bundles`.
- **Unsupported/missing multimodal endpoints or missing `ffmpeg`/`tesseract` binaries on PATH:** Media pipeline must resolve `imageio-ffmpeg` fallback cleanly, degrade missing OCR/ASR endpoints to explicit `unavailable` metadata without crashing non-critical flows, and prevent path traversal; pinned by Task 3 `test_media_pipeline_fallback_and_cache`.
- **Bounded orchestrator loop and invalid allocation repair:** If `Nemotron 3.5 Lightning` proposes an over-cap, ineligible, or budget-mismatched allocation or hits tool-iteration limits, `DecisionValidator` + `repair_allocation` must enforce deterministic repair or return `NEEDS_CLARIFICATION`/`FAILED` cleanly without infinite loops; pinned by Task 7 `test_orchestrator_bounded_loop_and_repair`.

---

### Task 1: Configuration, Exact Prompts, Canonical Entities & SQLAlchemy/Pandas Data Layer

**Files:**
- Create: `code/src/__init__.py`
- Create: `code/src/config.py`
- Create: `code/src/prompts/system_prompt.txt`
- Create: `code/src/prompts/image_analysis_prompt.txt`
- Create: `code/src/prompts/video_analysis_prompt.txt`
- Create: `code/src/data/__init__.py`
- Create: `code/src/data/canonical_models.py`
- Create: `code/src/data/sqlalchemy_models.py`
- Create: `code/src/data/pandas_loader.py`
- Create: `code/src/data/temporal_audit.py`
- Create: `code/src/data/quality_report.py`
- Test: `code/tests/test_canonical_data_layer.py`

**Interfaces:**
- Consumes: `code/data_foundation/{config,models,ingestion,resolvers,quality_and_pooling}.py`, `.data_cache/normalized.sqlite`
- Produces: `Settings` (`get_settings()`), `load_prompt(name: str) -> str`, canonical Pydantic classes (`MarketingRequest`, `CampaignBrief`, `CaseScope`, `Delivery`, `Advertisement`, `MediaAsset`, `OutcomeReport`, `SecondaryMetric`, `AdLimit`, `ABTest`, `ABTestArm`, `VideoSegmentMetric`, `CampaignRule`, `EvidenceRecord`, `Decision`, `Allocation`, `ValidationResult`), `SQLAlchemyRepository`, `PandasAnalyticsLoader`, `ReportVersionResolver`, `build_data_quality_report(cache_dir: Path) -> DataQualityReport`

- [ ] **Step 1: Write the failing test**
  In `code/tests/test_canonical_data_layer.py`, write tests asserting: `get_settings()` resolves `FFMPEG_PATH` via `imageio_ffmpeg` when unset, `load_prompt("system_prompt")` matches required prompt policies, all 17 canonical Pydantic models import and validate sample rows, `SQLAlchemyRepository` reads `case_01` scopes/deliveries cleanly, `ReportVersionResolver` enforces `delivery_1061` signed precedence + per-row inclusion/exclusion reasons (`test_report_version_resolver_precedence`), and `build_data_quality_report()` reports exact counts for duplicate snapshots, future outcomes, future-effective limits, placeholder metrics, scope collisions, carousel ads, and missing CTA/copy/language.
- [ ] **Step 2: Run test to verify it fails**
  Run: `pytest code/tests/test_canonical_data_layer.py -v` -> Expected FAIL (`ModuleNotFoundError: No module named 'src'`).
- [ ] **Step 3: Implement Task 1 modules**
  Create `code/src/config.py` (with `python-dotenv` loading repo-root `.env` and resolving `imageio_ffmpeg`), exact prompt text files under `code/src/prompts/`, all 17 canonical Pydantic models in `canonical_models.py`, SQLAlchemy 2.0 declarative/core mappings in `sqlalchemy_models.py`, Pandas tabular loaders in `pandas_loader.py`, `ReportVersionResolver` in `temporal_audit.py`, and `DataQualityReport` in `quality_report.py`.
- [ ] **Step 4: Run test to verify it passes**
  Run: `pytest code/tests/test_canonical_data_layer.py -v` -> Expected PASS (all assertions green).
- [ ] **Step 5: Commit**
  Run: `git add code/src/__init__.py code/src/config.py code/src/prompts code/src/data code/tests/test_canonical_data_layer.py && git commit -m "feat(data): add canonical models, SQLAlchemy/Pandas loaders, prompts, and quality report"`

---

### Task 2: NVIDIA NIM LLM Client, Retry Handler & Token/Cost Tracker

**Files:**
- Create: `code/src/llm/__init__.py`
- Create: `code/src/llm/retry_handler.py`
- Create: `code/src/llm/llm_client.py`
- Test: `code/tests/test_llm_client.py`

**Interfaces:**
- Consumes: `Settings` (`code/src/config.py`), `tenacity`, `openai.OpenAI`
- Produces: `with_nim_retry`, `TokenUsageLedger`, `LLMResponse` (`content`, `parsed_json`, `tool_calls`, `model`, `prompt_tokens`, `completion_tokens`, `estimated_cost_usd`), `NVIDIANIMClient` (`chat_complete(...)`, `chat_with_tools(...)`, `vision_complete(...)`, `check_model_capabilities(...)`, `get_usage_summary()`)

- [ ] **Step 1: Write the failing test**
  In `code/tests/test_llm_client.py`, write tests with mocked `OpenAI` client verifying: retry backoff on transient 429/503 errors (`Tenacity`), structured JSON parsing and validation error recovery, model fallback routing when primary vision model rejects video/image input, missing API key raises explicit `MissingAPIKeyError` without leaking secrets in logs, and `TokenUsageLedger` accurately accumulates calls, input/output tokens, and per-model cost estimates.
- [ ] **Step 2: Run test to verify it fails**
  Run: `pytest code/tests/test_llm_client.py -v` -> Expected FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement `retry_handler.py` and `llm_client.py`**
  Implement `Tenacity` retry decorators for `RateLimitError`, `APITimeoutError`, `InternalServerError`, and `APIConnectionError`; implement `NVIDIANIMClient` using `OpenAI(base_url=settings.nvidia_base_url, api_key=...)`, timeout handling, capability detection (`/models` lookup cache), JSON extraction, and thread-safe token accounting.
- [ ] **Step 4: Run test to verify it passes**
  Run: `pytest code/tests/test_llm_client.py -v` -> Expected PASS.
- [ ] **Step 5: Commit**
  Run: `git add code/src/llm code/tests/test_llm_client.py && git commit -m "feat(llm): add NVIDIA NIM OpenAI SDK client, Tenacity retries, and token ledger"`

---

### Task 3: Multimodal Media Processing, OCR/ASR, Vision/Video Cache & Creative Correlation

**Files:**
- Create: `code/src/media/__init__.py`
- Create: `code/src/media/asset_loader.py`
- Create: `code/src/media/video_processor.py`
- Create: `code/src/media/ocr_and_asr.py`
- Create: `code/src/media/creative_analyzer.py`
- Create: `code/src/media/correlation_engine.py`
- Test: `code/tests/test_media_pipeline.py`

**Interfaces:**
- Consumes: `Settings`, `NVIDIANIMClient`, `load_prompt`, `MediaAsset`, `VideoSegmentMetric`, `Delivery`
- Produces: `ImageAnalysisOutput`, `VideoStoryboardOutput`, `CreativeCorrelationRecord`, `load_and_prepare_image(...)`, `extract_video_frames_and_audio(...)`, `run_ocr_on_image(...)`, `transcribe_audio_file(...)`, `analyze_image_creative(...)`, `analyze_video_creative(...)`, `correlate_creative_with_performance(...)`

- [ ] **Step 1: Write the failing test**
  In `code/tests/test_media_pipeline.py`, test against real files in `dataset/media/`: Pillow image loading/resizing (`<= MAX_IMAGE_EDGE_PX`) and path-traversal rejection; OpenCV + `imageio-ffmpeg` frame extraction (`<= MAX_VIDEO_FRAMES` including `t=0`, mid keyframes, end frame) and WAV audio extraction on a real `.mp4` (e.g. `media/starbucks/scheduled-pickup-1094349916323568.mp4`); mocked NVIDIA OCR & ASR plus graceful degradation (`audio_transcript_unavailable` / `ocr_unavailable`) when binaries/endpoints are unavailable (`test_media_pipeline_fallback_and_cache`); SHA-256 creative cache hit skipping duplicate LLM calls; and `CreativeCorrelationRecord` keeping subjective LLM scores distinct from measured outcomes.
- [ ] **Step 2: Run test to verify it fails**
  Run: `pytest code/tests/test_media_pipeline.py -v` -> Expected FAIL.
- [ ] **Step 3: Implement `code/src/media/` modules**
  Implement safe image preprocessing (`Pillow` + `OpenCV`), scene-change/uniform keyframe extractor + FFmpeg audio extractor (`video_processor.py`), NVIDIA OCR (`nemotron-ocr-v2` / `paddleocr` / optional `pytesseract`) and NVIDIA Parakeet ASR (`ocr_and_asr.py`), `Nemotron 3.5 Super VL` analyzer with disk cache in `.data_cache/creative_cache/` (`creative_analyzer.py`), and `correlation_engine.py`.
- [ ] **Step 4: Run test to verify it passes**
  Run: `pytest code/tests/test_media_pipeline.py -v` -> Expected PASS.
- [ ] **Step 5: Commit**
  Run: `git add code/src/media code/tests/test_media_pipeline.py && git commit -m "feat(media): add FFmpeg/OpenCV/Pillow media pipeline, OCR/ASR, VL cache, and correlation"`

---

### Task 4: Performance Analytics, Safe Financial Calculator & SciPy/Statsmodels A/B Engine

**Files:**
- Create: `code/src/analytics/__init__.py`
- Create: `code/src/analytics/metric_calculator.py`
- Create: `code/src/analytics/ab_statistics.py`
- Create: `code/src/analytics/financial_calculator.py`
- Create: `code/src/analytics/performance_analyzer.py`
- Test: `code/tests/test_analytics_engine.py`

**Interfaces:**
- Consumes: `CaseEvidencePackage`, `ABComparisonRecord`, `CampaignRule`, `scipy`, `statsmodels`, `pandas`
- Produces: `ABStatisticalResult`, `FinancialEvaluationResult`, `PerformanceSummary`, `analyze_ab_comparison_stats(...)`, `evaluate_campaign_financials(...)`, `analyze_ad_and_scope_performance(...)`

- [ ] **Step 1: Write the failing test**
  In `code/tests/test_analytics_engine.py`, test: `Decimal` CPO/conversion/secondary rate calculations matching `case_01`, `case_03`, `case_12`, `case_27`; `ab_statistics.py` computing Wilson CIs, two-proportion z-test (`statsmodels`), Fisher exact (`scipy`) for small samples, rate-ratio tests for CPO/outcomes-per-dollar, and blocking confounded tests (`ab-test_219` `test_ab_statistics_pooling_and_small_sample_fisher`) while pooling valid blocks (`ab-test_412`); and `financial_calculator.py` evaluating `case_59` (`floor` reservation net value after `incentive_cost_usd`), `case_36` (`per_ad_unit_value_usd`), and `case_50`/`case_433` test cost & delivery-day schedule checks.
- [ ] **Step 2: Run test to verify it fails**
  Run: `pytest code/tests/test_analytics_engine.py -v` -> Expected FAIL.
- [ ] **Step 3: Implement `code/src/analytics/` modules**
  Implement safe `Decimal` calculators and `SciPy`/`Statsmodels` hypothesis tests with explicit assumption/sample-size checks.
- [ ] **Step 4: Run test to verify it passes**
  Run: `pytest code/tests/test_analytics_engine.py -v` -> Expected PASS.
- [ ] **Step 5: Commit**
  Run: `git add code/src/analytics code/tests/test_analytics_engine.py && git commit -m "feat(analytics): add SciPy/Statsmodels A/B engine, financial calculator, and metrics"`

---

### Task 5: OR-Tools Deterministic Allocation Optimizer, 6-Gate Validator, Repair & Output Formatter

**Files:**
- Create: `code/src/decision/__init__.py`
- Create: `code/src/decision/optimizer.py`
- Create: `code/src/decision/validator.py`
- Create: `code/src/decision/repair.py`
- Create: `code/src/decision/output_formatter.py`
- Test: `code/tests/test_decision_engine.py`

**Interfaces:**
- Consumes: `CaseEvidencePackage`, `PerformanceSummary`, `FinancialEvaluationResult`, `ortools.linear_solver` / `ortools.sat.python.cp_model` / `scipy.optimize`
- Produces: `optimize_campaign_allocation(...) -> list[Allocation]`, `validate_decision_constraints(...) -> ValidationResult`, `repair_invalid_decision(...) -> Decision`, `format_challenge_row(...) -> dict[str, str]`, `write_output_csv(rows: list[dict[str, str]], path: Path) -> None`

- [ ] **Step 1: Write the failing test**
  In `code/tests/test_decision_engine.py`, test: OR-Tools solver matching `sample_output.csv` allocations across `case_01` (`ad_12` `$55` + `ad_13` `$110`), `case_02` (`$77` + `$77`), `case_03` (`$73`), `case_12` (`$75` + `$50`), `case_13` (`[]`), `case_27` (`$84` + `$86`), `case_34` (`[]`), `case_636`/`case_637`; `test_optimizer_handles_shared_caps_indivisible_and_bundles` verifying `case_82` (shared `$110` cap across `ad_135`/`ad_136`), `case_63` (indivisible `$131` block), `case_293` vs `case_442` (bundle vs standalone under combined vs per-market secondary cap); 6-gate `DecisionValidator` catching over-budget, ineligible scope, exceeded `ad_limit`, future-leaked source IDs, and schema violations; `repair_allocation` clamping/dropping invalid placements; and `write_output_csv` producing UTF-8 LF compact JSON matching `dataset/output.csv` headers.
- [ ] **Step 2: Run test to verify it fails**
  Run: `pytest code/tests/test_decision_engine.py -v` -> Expected FAIL.
- [ ] **Step 3: Implement `code/src/decision/` modules**
  Implement OR-Tools CP-SAT/MILP allocation solver (exact integer-cent/dollar scaling), 6-gate validator, deterministic repair engine, and strict CSV output formatter.
- [ ] **Step 4: Run test to verify it passes**
  Run: `pytest code/tests/test_decision_engine.py -v` -> Expected PASS.
- [ ] **Step 5: Commit**
  Run: `git add code/src/decision code/tests/test_decision_engine.py && git commit -m "feat(decision): add OR-Tools allocation optimizer, 6-gate validator, repair, and CSV formatter"`

---

### Task 6: Complete Typed Tool Registry (All 9 Tool Categories)

**Files:**
- Create: `code/src/tools/__init__.py`
- Create: `code/src/tools/tool_registry.py`
- Create: `code/src/tools/request_tools.py`
- Create: `code/src/tools/scope_tools.py`
- Create: `code/src/tools/delivery_tools.py`
- Create: `code/src/tools/report_tools.py`
- Create: `code/src/tools/ad_tools.py`
- Create: `code/src/tools/experiment_tools.py`
- Create: `code/src/tools/media_tools.py`
- Create: `code/src/tools/analytics_tools.py`
- Create: `code/src/tools/decision_tools.py`
- Test: `code/tests/test_tool_registry.py`

**Interfaces:**
- Consumes: `code/data_foundation/`, `code/src/{data,media,analytics,decision}/`
- Produces: `ToolRegistry`, `RegisteredTool` (name, description, `input_schema`, `output_schema`, `error_schema`, structured JSONL execution logging, provenance), and every named tool across Request (8), Scope (6), Delivery (4), Report (10), Advertisement (6), Experiment (8), Media (18), Analytics (12), and Decision (10) categories wrapped as LangChain `@tool` callables.

- [ ] **Step 1: Write the failing test**
  In `code/tests/test_tool_registry.py`, verify that every single named tool from Section 7 of the spec is registered in `ToolRegistry`, has valid Pydantic input/output/error schemas, writes structured JSONL execution logs + provenance IDs, rejects malformed inputs cleanly via its `ErrorSchema`, and executes end-to-end on `case_01` and `case_32`.
- [ ] **Step 2: Run test to verify it fails**
  Run: `pytest code/tests/test_tool_registry.py -v` -> Expected FAIL.
- [ ] **Step 3: Implement `ToolRegistry` and all 9 tool modules**
  Wrap underlying deterministic `data`, `media`, `analytics`, and `decision` implementations cleanly (avoiding duplicated logic; each tool delegates to the canonical core module and emits uniform provenance + execution logs via a shared `@registered_tool` decorator).
- [ ] **Step 4: Run test to verify it passes**
  Run: `pytest code/tests/test_tool_registry.py -v` -> Expected PASS.
- [ ] **Step 5: Commit**
  Run: `git add code/src/tools code/tests/test_tool_registry.py && git commit -m "feat(tools): register all typed Request, Scope, Delivery, Report, Ad, Experiment, Media, Analytics, and Decision tools"`

---

### Task 7: LangGraph 26-State Orchestrator, Evidence/Trace Managers & Batch Runner

**Files:**
- Create: `code/src/agent/__init__.py`
- Create: `code/src/agent/execution_state.py`
- Create: `code/src/agent/evidence_manager.py`
- Create: `code/src/agent/trace_manager.py`
- Create: `code/src/agent/orchestrator.py`
- Create: `code/src/agent/agent_runner.py`
- Modify: `code/main.py`
- Test: `code/tests/test_orchestrator_e2e.py`

**Interfaces:**
- Consumes: `ToolRegistry`, `NVIDIANIMClient`, `data_foundation.sync_data_foundation_tool`, `prompts/system_prompt.txt`
- Produces: `ExecutionPhase` (all 26 named states), `OrchestratorState`, `EvidenceManager`, `TraceManager`, `build_full_agent_graph()`, `run_case(...) -> CaseRunResult`, `run_batch(...)`

- [ ] **Step 1: Write the failing test**
  In `code/tests/test_orchestrator_e2e.py`, test with mocked `NVIDIANIMClient` responses: state transitions trace cleanly through `RECEIVED` → ... → `COMPLETED` (and conditional skip of `VIDEO_ANALYSIS` when a case has no `.mp4` assets); `test_orchestrator_bounded_loop_and_repair` verifies an initially invalid candidate allocation enters `REPAIR` and recovers to `COMPLETED` without exceeding `LANGGRAPH_MAX_TOOL_ITERATIONS`; trace JSONL + token ledger record full tool/LLM provenance without exposing chain-of-thought.
- [ ] **Step 2: Run test to verify it fails**
  Run: `pytest code/tests/test_orchestrator_e2e.py -v` -> Expected FAIL.
- [ ] **Step 3: Implement `code/src/agent/` and wire `code/main.py`**
  Implement `execution_state.py` (all 26 states), `evidence_manager.py`, `trace_manager.py`, LangGraph `StateGraph` in `orchestrator.py` (startup `sync_data_foundation_tool`, deterministic dependency pre-resolution, conditional multimodal analysis, bounded `Nemotron 3.5 Lightning` interpretation & recommendation generation, `OR-Tools` optimization, 6-gate validation, bounded `REPAIR` edge, `COMPLETED`/`FAILED`/`NEEDS_CLARIFICATION`), and `agent_runner.py` + `code/main.py` (`--run-sample`, `--run-all`, `--case-id`, `--evaluate`).
- [ ] **Step 4: Run test to verify it passes**
  Run: `pytest code/tests/test_orchestrator_e2e.py -v` -> Expected PASS.
- [ ] **Step 5: Commit**
  Run: `git add code/src/agent code/main.py code/tests/test_orchestrator_e2e.py && git commit -m "feat(agent): implement 26-state LangGraph orchestrator, evidence/trace managers, and runner"`

---

### Task 8: Whole-Agent Evaluator, Usage Report Generator & Solution README

**Files:**
- Modify: `code/evaluation/main.py`
- Create: `code/README.md`
- Test: `code/tests/test_evaluator.py`

**Interfaces:**
- Consumes: `output.csv`, `dataset/{marketing_requests,sample_marketing_requests,sample_output}.csv`, `.data_cache/traces/`, `TokenUsageLedger`
- Produces: `evaluate_run(...)`, `write_evaluation_report(path: Path)`, `write_usage_report(path: Path)` writing `code/evaluation/evaluation.md` (1 verdict per scored `case_id` across Evidence, Reasoning, Decision) and `code/evaluation/usage_report.md`

- [ ] **Step 1: Write the failing test**
  In `code/tests/test_evaluator.py`, test evaluator checking `dataset/sample_output.csv` against `dataset/sample_marketing_requests.csv` (37/37 PASS verdicts across Evidence, Reasoning, Decision) AND test catching injected failure cases (budget mismatch, ineligible scope allocation, future-dated citation, pending count not `null`), plus verifying `usage_report.md` renders per-model breakdowns and per-request averages accurately.
- [ ] **Step 2: Run test to verify it fails**
  Run: `pytest code/tests/test_evaluator.py -v` -> Expected FAIL.
- [ ] **Step 3: Implement `code/evaluation/main.py` and `code/README.md`**
  Build deterministic Evidence/Reasoning/Decision evaluation checks, Markdown report generators (`evaluation.md`, `usage_report.md`), and concise setup/reproduction docs in `code/README.md`.
- [ ] **Step 4: Run test to verify it passes**
  Run: `pytest code/tests/test_evaluator.py -v` -> Expected PASS.
- [ ] **Step 5: Commit**
  Run: `git add code/evaluation/main.py code/README.md code/tests/test_evaluator.py && git commit -m "feat(eval): add whole-agent evaluator, usage report generator, and solution README"`

---

### Task 9: Optional FastAPI Service & Streamlit Inspection Dashboard [SKIPPED PER USER]

> **Status:** Skipped per user direction (keep submission focused on Python CLI, NVIDIA LLM integration, analytics/optimization, output formatting, automated evaluator, and tests).

---

### Task 10: Live NVIDIA API Verification, Sample-37 & Full-500 Execution, and Packaging Verification

**Files:**
- Outputs generated (not hand-edited): `output.csv`, `code/evaluation/evaluation.md`, `code/evaluation/usage_report.md`, `.data_cache/creative_cache/`, `.data_cache/traces/`

- [ ] **Step 1: Verify `NVIDIA_API_KEY` and probe live NVIDIA NIM endpoints**
  Run live capability probe checking `Nemotron 3.5 Lightning`, `Nemotron 3.5 Super VL`, `nemotron-ocr-v2`, and ASR availability; confirm model IDs and fallback behavior.
- [ ] **Step 2: Run sample 37-case benchmark & check against `sample_output.csv`**
  Run: `python code/main.py --run-sample` and run evaluator on sample outputs; verify high parity across allocations, metrics, comparisons, creative recs, and schema.
- [ ] **Step 3: Run full 500-case pipeline + evaluator**
  Run: `python code/main.py --run-all --evaluate` to generate `output.csv` (500 rows), `code/evaluation/evaluation.md` (500 verdicts), and `code/evaluation/usage_report.md`.
- [ ] **Step 4: Run full pytest suite & verify packaging**
  Run: `pytest code/tests -v` -> Expected ALL PASS; verify `code.zip` staging excludes `.env`, `.data_cache`, `__pycache__`, and passes extraction check.
