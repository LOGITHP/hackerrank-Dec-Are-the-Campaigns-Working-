# Full Marketing Campaign Decision Agent — Architecture Design Spec

**Date:** 2026-12-13
**Challenge:** HackerRank Orchestrate · December 2026 (*Are the Campaigns Working?*)
**Approach:** Deterministic Data/Analytics/Optimization Core + Multimodal NVIDIA NIM Pipeline + LangGraph StateGraph Orchestrator

---

## 1. Goals & Architectural Separation of Concerns

1. **Deterministic Python owns truth, joins, math, and constraints:** All ingestion, schema checks, raw/normalized dual storage, temporal cutoffs (`as_of`, `effective_on`), snapshot resolution, pooling validation, statistical A/B tests, `Decimal` monetary math, `OR-Tools` / `SciPy` optimization, constraint validation, and output serialization execute deterministically inside registered Python tools.
2. **Main LLM (`Nemotron 3.5 Lightning`) owns orchestration and evidence interpretation:** Selects/verifies tool usage, interprets campaign nuances, synthesizes creative recommendations, proposes A/B designs, writes concise rationales, and repairs candidate decisions when deterministic validation flags violations—never executing arbitrary SQL/Python or fabricating numbers.
3. **Multimodal LLM (`Nemotron 3.5 Super VL`) + Media Tools own visual/audio understanding:** Loads actual `.jpg`/`.mp4` assets from `dataset/media/`, extracts scene-sampled frames and audio/OCR cues, produces structured creative observations, and correlates features with measured metrics without equating visual polish to conversions.
4. **Challenge Contract Compliance:** Keep `dataset/` untouched; place all runnable code, prompts, config template, and evaluator under `code/`; cache derived normalized DBs and creative analyses under `.data_cache/`; output the 500-row `output.csv` at repository root and reports at `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`.

---

## 2. Target Package Layout (`code/`)

```text
code/
├── main.py                                   # Unified CLI entrypoint (--sync-only, --case-id, --run-sample, --run-all, --evaluate)
├── requirements.txt                          # Complete dependency manifest
├── .env.example                              # Credential-free runtime configuration template for code.zip
├── data_foundation/                          # Existing verified incremental ingestion & normalization layer (preserved & bridged)
├── src/
│   ├── __init__.py
│   ├── config.py                             # python-dotenv Settings loader (NVIDIA API, paths, limits, cache dirs)
│   ├── prompts/
│   │   ├── system_prompt.txt                 # Exact Main Orchestrator System Prompt
│   │   ├── image_analysis_prompt.txt         # Exact Image Vision Prompt
│   │   └── video_analysis_prompt.txt         # Exact Video Storyboard Prompt
│   ├── data/
│   │   ├── canonical_models.py               # All 17 canonical Pydantic models (MarketingRequest..ValidationResult)
│   │   ├── sqlalchemy_models.py              # SQLAlchemy 2.0 ORM/Core tables over normalized.sqlite + read helpers
│   │   ├── pandas_loader.py                  # Pandas CSV/SQLite cleaning & tabular aggregation helpers
│   │   ├── quality_report.py                 # Structured DataQualityReport generator across all 18 anomaly classes
│   │   └── temporal_audit.py                 # ReportVersionResolver & per-row temporal inclusion/exclusion provenance
│   ├── llm/
│   │   ├── retry_handler.py                  # Tenacity retry policy (rate limits, transient 5xx, timeouts)
│   │   └── llm_client.py                     # OpenAI SDK -> NVIDIA NIM client (Lightning, Super VL, OCR, ASR, token/cost tracker)
│   ├── media/
│   │   ├── asset_loader.py                   # Pillow/OpenCV/FFmpeg metadata, path safety, resize/compress
│   │   ├── video_processor.py                # Scene-based keyframe sampling & audio extraction via imageio-ffmpeg/FFmpeg
│   │   ├── ocr_and_asr.py                    # NVIDIA nemotron-ocr-v2 / paddleocr / optional Tesseract + NVIDIA Parakeet ASR
│   │   ├── creative_analyzer.py              # Nemotron 3.5 Super VL structured image & video storyboard analysis + SHA-256 cache
│   │   └── correlation_engine.py             # CreativeEvidence correlation (descriptive, grouped, A/B, confounding checks)
│   ├── analytics/
│   │   ├── metric_calculator.py              # Decimal primary/secondary metrics, rate & unit conversions
│   │   ├── ab_statistics.py                  # SciPy + Statsmodels statistical testing (proportions z-test, Fisher exact, Wilson CI, rate ratios)
│   │   ├── financial_calculator.py           # Safe formula evaluator (net_value, per-ad terms, reservation floor, fees, rounding)
│   │   └── performance_analyzer.py           # Ad, scope, campaign, and creative performance summaries
│   ├── decision/
│   │   ├── optimizer.py                      # OR-Tools (CP-SAT / MILP) + SciPy allocation solver (caps, indivisible blocks, shared caps, bundles)
│   │   ├── validator.py                      # 6-gate DecisionValidator (Eligibility, Capacity, Ad Limit, Temporal, Financial, Schema)
│   │   ├── repair.py                         # Deterministic repair & fallback recalculation loop
│   │   └── output_formatter.py               # Challenge CSV adapter (UTF-8, LF, compact JSON, null pending vs 0 confirmed)
│   ├── tools/
│   │   ├── request_tools.py                  # 8 Request tools
│   │   ├── scope_tools.py                    # 6 Scope tools
│   │   ├── delivery_tools.py                 # 4 Delivery tools
│   │   ├── report_tools.py                   # 10 Report tools
│   │   ├── ad_tools.py                       # 6 Advertisement tools
│   │   ├── experiment_tools.py               # 8 Experiment tools
│   │   ├── media_tools.py                    # 18 Media & correlation tools
│   │   ├── analytics_tools.py                # 12 Analytics tools
│   │   ├── decision_tools.py                 # 10 Decision & output tools
│   │   └── tool_registry.py                  # Unified registry with typed input/output/error schemas, logging & provenance
│   ├── agent/
│   │   ├── execution_state.py                # 26-state ExecutionState enum + LangGraph state machine tracking
│   │   ├── evidence_manager.py               # EvidenceStore & source_id provenance tracking
│   │   ├── trace_manager.py                  # Bounded JSONL execution trace & token usage collector
│   │   ├── orchestrator.py                   # LangGraph StateGraph orchestrator with bounded Nemotron 3.5 Lightning loop + repair edge
│   │   └── agent_runner.py                   # Single-case, sample-37, and full-500 batch runner
│   ├── api/
│   │   └── app.py                            # Optional FastAPI service (/health, /sync, /cases/{id}/evidence, /cases/{id}/run)
│   └── ui/
│       └── dashboard.py                      # Optional Streamlit campaign inspection & audit dashboard
├── evaluation/
│   ├── main.py                               # Full evaluator (Evidence, Reasoning, Decision checks -> evaluation.md + usage_report.md)
│   ├── evaluation.md                         # Generated per-case verdicts (500 scored cases)
│   └── usage_report.md                       # Generated token/cost breakdown from final run
└── tests/                                    # Pytest unit, integration, and end-to-end suites
```

---

## 3. Data Layer & Canonical Entities

All 17 canonical Pydantic models (`MarketingRequest`, `CampaignBrief`, `CaseScope`, `Delivery`, `Advertisement`, `MediaAsset`, `OutcomeReport`, `SecondaryMetric`, `AdLimit`, `ABTest`, `ABTestArm`, `VideoSegmentMetric`, `CampaignRule`, `EvidenceRecord`, `Decision`, `Allocation`, `ValidationResult`) live in `code/src/data/canonical_models.py`, backed by SQLAlchemy models in `code/src/data/sqlalchemy_models.py` querying `.data_cache/normalized.sqlite` (populated incrementally by `code/data_foundation/ingestion.py`). Every record preserves raw strings alongside normalized matching fields (`DualValue`/explicit raw+norm fields) and records temporal inclusion/exclusion reasons in `temporal_audit.py` plus a dataset-wide `DataQualityReport` in `quality_report.py`.

---

## 4. Multimodal Media Subsystem & Caching

* **Asset Resolution & Safety:** Uses `ad_media` (already path-traversal-guarded and carousel-split). Converts non-standard formats via Pillow (`RGB`), downscales longest edge to `MAX_IMAGE_EDGE_PX` (`1280`), and compresses JPEG for API efficiency.
* **Video Processing:** Resolves `FFMPEG_PATH` (defaulting to `imageio_ffmpeg.get_ffmpeg_exe()` when system `ffmpeg` is absent). Uses OpenCV scene-change / uniform keyframe sampling capped at `MAX_VIDEO_FRAMES` (`8` frames including opening `t=0`, mid keyframes, and closing frame) + extracts mono 16 kHz WAV audio when audio track exists.
* **OCR & Speech-to-Text:** Calls NVIDIA `nemotron-ocr-v2` (fallback `baidu/paddleocr`; optional `pytesseract` only if `TESSERACT_CMD` exists) and NVIDIA ASR (`parakeet-tdt-0.6b-v3`, degrading cleanly with an explicit `audio_transcript_unavailable` flag if the audio endpoint is unsupported on the key tier).
* **Vision & Storyboard LLMs:** Calls `nvidia/nemotron-3.5-super-vl-120b-a12b` with `image_analysis_prompt.txt` and `video_analysis_prompt.txt` using JSON schema constraints, caching results keyed by `(asset_sha256, model_id, prompt_hash)` under `.data_cache/creative_cache/` so the 88 assets are analyzed at most once across all 500 requests.
* **Creative Correlation:** Links creative observations to measured outcomes/secondary metrics and `video_segment_metrics` (`correlate_creative_features_with_performance`), marking subjective LLM scores separate from measured performance and blocking causal overclaiming.

---

## 5. Statistical, Financial, & OR-Tools Decision Engine

* **A/B Statistics (`SciPy + Statsmodels`):** Computes `proportion_confint` (Wilson CI), two-proportion z-test (`proportions_ztest`) for rate metrics, Fisher exact (`scipy.stats.fisher_exact`) for small counts (`n < 30` or expected `< 5`), and exact Poisson/rate confidence intervals for count-per-spend metrics—never assuming every test is a simple binomial conversion.
* **Safe Financial Engine:** Evaluates campaign-specific formulas (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value`, per-ad contribution terms, reservation `floor(budget * outcomes / spend) * (contrib - incentive) - budget`, and test costs `2 * media_per_arm + setup_fee`) strictly in `Decimal`—no `eval()` or LLM-generated Python.
* **Deterministic Optimization (`OR-Tools` CP-SAT / MILP):** Models each case allocation as a constrained optimization over eligible `(scope_id, ad_id)` candidates:
  * Respects `eligible == 1`, `scope_max_spend_usd`, active `ad_limit.max_spend_usd`, `remaining_capacity`, and `shared_ad_cap` across multi-ad groups (`case_82`, `case_143`, etc.).
  * Handles `is_indivisible_block` binary variables (`0` or exact `block_price_usd`) and mutually exclusive `FixedBookingOption` bundles (`case_293`, `case_442`) with per-market and combined secondary rate constraints.
  * Optimizes the exact request objective (`min cost_per_outcome` / `max confirmed outcomes` / `max net_value`) while respecting secondary limits (`<=` or `>=`).
* **6-Gate DecisionValidator + Repair Loop:** Validates Eligibility, Scope Capacity, Ad Limits, Temporal Validity, Financial & Budget Reconciliation, and Output CSV/JSON Schema before returning; routes invalid candidates through `repair_allocation` (bounded retries) before final formatting.

---

## 6. LangGraph Execution State Machine & Bounded Orchestrator

`orchestrator.py` compiles a LangGraph `StateGraph` implementing all 26 execution states (`RECEIVED` → `VALIDATING` → `CONTEXT_LOADING` → `RULE_EXTRACTION` → `SCOPE_RESOLUTION` → ... → `DECISION_VALIDATION` → `REPAIR` → `OUTPUT_FORMATTING` → `COMPLETED` / `FAILED` / `NEEDS_CLARIFICATION`), starting with incremental `sync_data_foundation_tool`, skipping video/A/B tools conditionally when absent, enforcing `LANGGRAPH_MAX_TOOL_ITERATIONS` (`12`) to prevent infinite loops, and recording full traces + token usage via `trace_manager.py`.

---

## 7. Verification Strategy

1. Unit tests per layer (`data/`, `llm/`, `tools/`, `media/`, `analytics/`, `decision/`, `agent/`, `evaluation/`) with mocked NVIDIA API payloads for CI/offline determinism + live API smoke tests when `NVIDIA_API_KEY` is populated in `.env`.
2. Sample 37-case validation against `dataset/sample_output.csv` (budget reconciliation, eligibility, metrics, comparisons, creative recommendations, schema compliance).
3. Full 500-case execution generating root `output.csv`, `code/evaluation/evaluation.md`, and `code/evaluation/usage_report.md`.
