"""Sequential Model & Prompt Experiment Matrix Benchmark Runner (Task 8)."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, Mapping

from pydantic import BaseModel, Field

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from evaluation.main import evaluate_run  # noqa: E402
from src.agent.agent_runner import run_batch  # noqa: E402
from src.llm.retry_handler import redact_secrets  # noqa: E402
from src.tools.tool_registry import resolve_settings  # noqa: E402

NEMOTRON_LIGHTNING = "nvidia/nemotron-3.5-lightning-30b-a3b"
INKLING_MINI = "thinkingmachines/inkling-2-mini"
GEMINI_FLASH_LITE = "gemini-3.5-flash-lite"
GEMINI_FLASH_3 = "gemini-3-flash-preview"
GEMINI_HYDROGEN = "gemini-4-hydrogen"


class ExperimentSpec(BaseModel):
    """Single experiment definition in the sequential model/prompt matrix."""

    experiment_id: str
    label: str
    mode: Literal["llm", "llm_reasoning_only", "deterministic"]
    model: str
    vision_model: str | None = None
    prompt_version: str
    max_tool_iterations: int | None = None
    is_llm: bool = True


class ExperimentResult(BaseModel):
    """Evaluated Layer 1/2/3 summary for one sequential benchmark experiment."""

    experiment_id: str
    label: str
    mode: str
    model: str
    prompt_version: str
    max_tool_iterations: int | None = None
    is_llm: bool = True
    resumed_from_checkpoint: bool = False
    total_cases: int = 0
    passed_cases: int = 0
    failed_cases: int = 0
    challenge_score: float = 0.0
    exact_decision_accuracy: float = 0.0
    calculation_accuracy: float = 0.0
    constraint_compliance: float = 0.0
    output_validity: float = 0.0
    total_constraint_violations: int = 0
    evidence_correctness: float = 0.0
    tool_selection_accuracy: float = 0.0
    tool_argument_accuracy: float = 0.0
    tool_efficiency: float = 0.0
    hallucination_rate: float = 0.0
    avg_step_count: float = 0.0
    total_retries: int = 0
    total_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cached_input_tokens: int = 0
    total_reasoning_tokens: int = 0
    total_tokens: int = 0
    total_api_cost_usd: float = 0.0
    avg_cost_per_request_usd: float = 0.0
    avg_latency_seconds: float = 0.0
    avg_tokens_per_successful_request: float = 0.0
    success_per_1k_tokens: float = 0.0
    cost_per_successful_decision: float = 0.0
    cost_normalized_challenge_performance: float = 0.0
    efficiency_score: float = 0.0
    layer1: dict[str, Any] = Field(default_factory=dict)
    layer2: dict[str, Any] = Field(default_factory=dict)
    layer3: dict[str, Any] = Field(default_factory=dict)


def _ranking_key(res: ExperimentResult) -> tuple[float, float, float, float, float]:
    """Rank candidates by Challenge Score -> Constraint Compliance -> Exact Accuracy -> Lower Cost -> Lower Tokens."""
    return (
        float(res.challenge_score),
        float(res.constraint_compliance),
        float(res.exact_decision_accuracy),
        -float(res.avg_cost_per_request_usd),
        -float(res.total_tokens),
    )


def _checkpoint_matches(
    payload: Mapping[str, Any],
    *,
    spec: ExperimentSpec,
    dataset_split: str,
    dataset_dir: Path,
    limit: int | None,
    llm_judge: bool,
) -> bool:
    meta = payload.get("_checkpoint_meta")
    if not isinstance(meta, dict):
        return False
    return (
        meta.get("experiment_id") == spec.experiment_id
        and meta.get("dataset_split") == dataset_split
        and meta.get("dataset_dir") == str(dataset_dir.resolve())
        and meta.get("limit") == limit
        and meta.get("llm_judge") == bool(llm_judge)
        and meta.get("mode") == spec.mode
        and meta.get("model") == spec.model
        and meta.get("vision_model") == spec.vision_model
        and meta.get("prompt_version") == spec.prompt_version
        and meta.get("max_tool_iterations") == spec.max_tool_iterations
    )


def _execute_one_experiment(
    spec: ExperimentSpec,
    *,
    dataset_split: Literal["scored", "sample", "all"],
    dataset_dir: Path,
    cache_dir: Path,
    benchmark_dir: Path,
    limit: int | None,
    resume: bool,
    llm_judge: bool,
    gemini_api_key: str | None = None,
) -> ExperimentResult:
    ckpt_path = benchmark_dir / f"{spec.experiment_id}.json"
    if resume and ckpt_path.is_file():
        try:
            cached = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and _checkpoint_matches(
                cached,
                spec=spec,
                dataset_split=dataset_split,
                dataset_dir=dataset_dir,
                limit=limit,
                llm_judge=llm_judge,
            ):
                loaded = ExperimentResult.model_validate(
                    {k: v for k, v in cached.items() if k != "_checkpoint_meta"}
                )
                return loaded.model_copy(update={"resumed_from_checkpoint": True})
        except Exception:
            pass

    print(
        f"[benchmark] Starting {spec.experiment_id}: {spec.label} (split={dataset_split}, mode={spec.mode})",
        file=sys.stderr,
        flush=True,
    )
    exp_out_csv = benchmark_dir / f"{spec.experiment_id}_output.csv"
    exp_traces_dir = benchmark_dir / "traces" / spec.experiment_id
    exp_settings = None
    if gemini_api_key and spec.mode != "deterministic":
        base_cfg = resolve_settings(dataset_dir=dataset_dir, cache_dir=cache_dir)
        exp_settings = base_cfg.model_copy(
            update={"gemini_api_key": gemini_api_key, "gemini_api_keys": (gemini_api_key,)}
        )
    batch_summary = run_batch(
        dataset_split=dataset_split,
        dataset_dir=dataset_dir,
        cache_dir=cache_dir,
        output_path=exp_out_csv,
        traces_dir=exp_traces_dir,
        settings=exp_settings,
        mode=spec.mode,
        model=None if spec.mode == "deterministic" else spec.model,
        vision_model=None if spec.mode == "deterministic" else spec.vision_model,
        prompt_version="default" if spec.mode == "deterministic" else spec.prompt_version,
        max_tool_iterations=spec.max_tool_iterations,
        force_sync=False,
        limit=limit,
    )

    eval_report = evaluate_run(
        output_csv=exp_out_csv,
        dataset_dir=dataset_dir,
        cache_dir=cache_dir,
        traces_dir=exp_traces_dir,
        dataset_split=dataset_split,
        require_complete_split=(limit is None),
        usage_summary=batch_summary.get("token_usage"),
        batch_results=batch_summary.get("results"),
        llm_judge=llm_judge,
        write_reports=False,
    )

    l1 = eval_report.get("layer1", {})
    l2 = eval_report.get("layer2", {})
    l3 = eval_report.get("layer3", {})
    result = ExperimentResult(
        experiment_id=spec.experiment_id,
        label=spec.label,
        mode=spec.mode,
        model=spec.model,
        prompt_version=spec.prompt_version,
        max_tool_iterations=spec.max_tool_iterations,
        is_llm=spec.is_llm,
        resumed_from_checkpoint=False,
        total_cases=int(eval_report.get("total_cases", 0)),
        passed_cases=int(eval_report.get("passed_cases", 0)),
        failed_cases=int(eval_report.get("failed_cases", 0)),
        challenge_score=float(l1.get("challenge_score", 0.0)),
        exact_decision_accuracy=float(l1.get("exact_decision_accuracy", 0.0)),
        calculation_accuracy=float(l1.get("calculation_accuracy", 0.0)),
        constraint_compliance=float(l1.get("constraint_compliance", 0.0)),
        output_validity=float(l1.get("output_validity", 0.0)),
        total_constraint_violations=int(l1.get("total_constraint_violations", 0)),
        evidence_correctness=float(l2.get("evidence_correctness", 0.0)),
        tool_selection_accuracy=float(l2.get("tool_selection_accuracy", 0.0)),
        tool_argument_accuracy=float(l2.get("tool_argument_accuracy", 0.0)),
        tool_efficiency=float(l2.get("tool_efficiency", 0.0)),
        hallucination_rate=float(l2.get("hallucination_rate", 0.0)),
        avg_step_count=float(l2.get("avg_step_count", 0.0)),
        total_retries=int(l2.get("total_retries", 0)),
        total_calls=int(l3.get("total_calls", 0)),
        total_input_tokens=int(l3.get("total_input_tokens", 0)),
        total_output_tokens=int(l3.get("total_output_tokens", 0)),
        total_cached_input_tokens=int(l3.get("total_cached_input_tokens", 0)),
        total_reasoning_tokens=int(l3.get("total_reasoning_tokens", 0)),
        total_tokens=int(l3.get("total_tokens", 0)),
        total_api_cost_usd=float(l3.get("total_api_cost_usd", 0.0)),
        avg_cost_per_request_usd=float(l3.get("avg_cost_per_request_usd", 0.0)),
        avg_latency_seconds=float(l3.get("avg_latency_seconds", 0.0)),
        avg_tokens_per_successful_request=float(l3.get("avg_tokens_per_successful_request", 0.0)),
        success_per_1k_tokens=float(l3.get("success_per_1k_tokens", 0.0)),
        cost_per_successful_decision=float(l3.get("cost_per_successful_decision", 0.0)),
        cost_normalized_challenge_performance=float(
            l3.get("cost_normalized_challenge_performance", 0.0)
        ),
        efficiency_score=float(l3.get("efficiency_score", 0.0)),
        layer1=l1,
        layer2=l2,
        layer3=l3,
    )

    ckpt_payload = result.model_dump(mode="json")
    ckpt_payload["_checkpoint_meta"] = {
        "experiment_id": spec.experiment_id,
        "dataset_split": dataset_split,
        "dataset_dir": str(dataset_dir.resolve()),
        "limit": limit,
        "llm_judge": bool(llm_judge),
        "mode": spec.mode,
        "model": spec.model,
        "vision_model": spec.vision_model,
        "prompt_version": spec.prompt_version,
        "max_tool_iterations": spec.max_tool_iterations,
    }
    ckpt_path.write_text(
        redact_secrets(json.dumps(ckpt_payload, indent=2, default=str) + "\n"),
        encoding="utf-8",
    )
    return result


def write_benchmark_comparison(
    report: Mapping[str, Any],
    *,
    md_path: Path,
    json_path: Path,
) -> None:
    """Write benchmark_comparison.md and benchmark_comparison.json across all variants."""
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    json_path.write_text(
        redact_secrets(json.dumps(report, indent=2, default=str) + "\n"),
        encoding="utf-8",
    )

    winner = report.get("winner", {})
    v_best = report.get("v_best", "v4")
    experiments = report.get("experiments", [])

    lines: list[str] = [
        "# Sequential Model & Prompt Benchmark Comparison",
        "",
        f"- **Dataset Split**: `{report.get('dataset_split', 'sample')}`",
        f"- **Selected `V_best` Prompt (from `A_v1..A_v4`)**: `{v_best}`",
        (
            f"- **Winning LLM Configuration (excluding Python-only `F`)**: "
            f"`{winner.get('experiment_id', 'N/A')}` (`{winner.get('model', 'N/A')}`, "
            f"`prompt={winner.get('prompt_version', 'N/A')}`, `mode={winner.get('mode', 'N/A')}`)"
        ),
        "",
        "## Experiment Matrix Results (Layer 1 + Layer 2 + Layer 3)",
        "",
        "| Exp | Mode | Model | Prompt | Max Iters | Pass | Challenge Score | Exact Acc | Constraint Comp | Evidence | Tool Sel | Halluc Rate | Total Tokens | Cost (USD) | Avg Latency (s) | Success/1k Tok | Cost/Decision | Cost-Norm Perf | Efficiency Score |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for exp in experiments:
        max_it = exp.get("max_tool_iterations")
        it_txt = str(max_it) if max_it is not None else "default"
        pass_txt = f"{exp.get('passed_cases', 0)}/{exp.get('total_cases', 0)}"
        lines.append(
            f"| `{exp.get('experiment_id')}` | `{exp.get('mode')}` | `{exp.get('model')}` | "
            f"`{exp.get('prompt_version')}` | {it_txt} | {pass_txt} | "
            f"{exp.get('challenge_score', 0.0):.4f} | {exp.get('exact_decision_accuracy', 0.0):.4f} | "
            f"{exp.get('constraint_compliance', 0.0):.4f} | {exp.get('evidence_correctness', 0.0):.4f} | "
            f"{exp.get('tool_selection_accuracy', 0.0):.4f} | {exp.get('hallucination_rate', 0.0):.4f} | "
            f"{exp.get('total_tokens', 0):,} | ${exp.get('total_api_cost_usd', 0.0):.6f} | "
            f"{exp.get('avg_latency_seconds', 0.0):.3f} | {exp.get('success_per_1k_tokens', 0.0):.4f} | "
            f"${exp.get('cost_per_successful_decision', 0.0):.6f} | "
            f"{exp.get('cost_normalized_challenge_performance', 0.0):.2f} | "
            f"{exp.get('efficiency_score', 0.0):.4f} |"
        )

    lines.extend(
        [
            "",
            "## Winner Selection Policy & Efficiency Formulas",
            "",
            "- **Baseline Exclusion**: Experiment `F` (`deterministic`) is evaluated strictly as the Python-only reference baseline and excluded from winning LLM selection.",
            "- **LLM Ranking Priority**: `(challenge_score, constraint_compliance, exact_decision_accuracy, -avg_cost_per_request_usd, -total_tokens)`.",
            "- **Raw & Normalized Metrics Reported Separately**: `challenge_score`, `total_constraint_violations`, `total_api_cost_usd`, `avg_latency_seconds`, `avg_tokens_per_successful_request`, `success_per_1k_tokens`, `cost_per_successful_decision`, `cost_normalized_challenge_performance`.",
            "- **Proposed Internal Metric**: `efficiency_score = (accuracy * constraint_compliance) / token_cost_ratio`, where `token_cost_ratio = (total_tokens / max(total_requests, 1)) / 1000.0` (`0.0` when 0 LLM tokens are used).",
        ]
    )

    md_path.write_text(redact_secrets("\n".join(lines) + "\n"), encoding="utf-8", newline="\n")


def run_sequential_benchmark(
    *,
    dataset_split: Literal["scored", "sample", "all"] = "sample",
    dataset_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    comparison_md_path: str | Path | None = None,
    comparison_json_path: str | Path | None = None,
    limit: int | None = None,
    resume: bool = True,
    llm_judge: bool = False,
    benchmark_profile: Literal["full", "gemini3"] = "full",
    workers: int = 1,
) -> dict[str, Any]:
    """Run benchmark matrix strictly sequentially with resumable checkpoints.

    Supports ``full`` (F, A_v1..A_v4, C, B, E, D) and ``gemini3`` (F baseline +
    3 fast Gemini API model/prompt versions sequentially).
    """
    cfg = resolve_settings(dataset_dir=dataset_dir, cache_dir=cache_dir)
    benchmark_dir = cfg.cache_dir / "benchmark"
    benchmark_dir.mkdir(parents=True, exist_ok=True)

    results: list[ExperimentResult] = []

    # Step 1: Baseline F (Python-only deterministic)
    baseline_spec = ExperimentSpec(
        experiment_id="F",
        label="Python-only deterministic baseline",
        mode="deterministic",
        model="deterministic-python-ortools",
        prompt_version="none",
        max_tool_iterations=None,
        is_llm=False,
    )
    results.append(
        _execute_one_experiment(
            baseline_spec,
            dataset_split=dataset_split,
            dataset_dir=cfg.dataset_dir,
            cache_dir=cfg.cache_dir,
            benchmark_dir=benchmark_dir,
            limit=limit,
            resume=resume,
            llm_judge=llm_judge,
        )
    )

    if benchmark_profile == "gemini3":
        gemini_specs = [
            ExperimentSpec(
                experiment_id="G1_flash_lite_v4",
                label="Gemini 3.5 Flash-Lite + v4 compact prompt + tools",
                mode="llm",
                model=GEMINI_FLASH_LITE,
                vision_model=GEMINI_FLASH_LITE,
                prompt_version="v4",
                max_tool_iterations=None,
                is_llm=True,
            ),
            ExperimentSpec(
                experiment_id="G2_flash3_v3",
                label="Gemini 3 Flash Preview + v3 evidence-first prompt + tools",
                mode="llm",
                model=GEMINI_FLASH_3,
                vision_model=GEMINI_FLASH_LITE,
                prompt_version="v3",
                max_tool_iterations=None,
                is_llm=True,
            ),
            ExperimentSpec(
                experiment_id="G3_hydrogen_v2",
                label="Gemini 4 Hydrogen + v2 rule-aware prompt + tools",
                mode="llm",
                model=GEMINI_HYDROGEN,
                vision_model=GEMINI_FLASH_LITE,
                prompt_version="v2",
                max_tool_iterations=None,
                is_llm=True,
            ),
        ]
        eff_workers = max(1, int(workers))
        keys = list(cfg.gemini_api_keys)
        if eff_workers > 1:
            with ThreadPoolExecutor(max_workers=min(eff_workers, len(gemini_specs))) as pool:
                futs = [
                    pool.submit(
                        _execute_one_experiment,
                        spec,
                        dataset_split=dataset_split,
                        dataset_dir=cfg.dataset_dir,
                        cache_dir=cfg.cache_dir,
                        benchmark_dir=benchmark_dir,
                        limit=limit,
                        resume=resume,
                        llm_judge=llm_judge,
                        gemini_api_key=(keys[idx % len(keys)] if keys else None),
                    )
                    for idx, spec in enumerate(gemini_specs)
                ]
                for fut in futs:
                    results.append(fut.result())
        else:
            for spec in gemini_specs:
                results.append(
                    _execute_one_experiment(
                        spec,
                        dataset_split=dataset_split,
                        dataset_dir=cfg.dataset_dir,
                        cache_dir=cfg.cache_dir,
                        benchmark_dir=benchmark_dir,
                        limit=limit,
                        resume=resume,
                        llm_judge=llm_judge,
                    )
                )
        llm_candidates = [r for r in results if r.is_llm and r.mode != "deterministic"]
        winner = max(llm_candidates, key=_ranking_key)
        v_best = winner.prompt_version
        baseline_f = results[0]
        eval_dir = Path(__file__).resolve().parent
        md_dest = Path(comparison_md_path) if comparison_md_path else (eval_dir / "benchmark_comparison.md")
        json_dest = Path(comparison_json_path) if comparison_json_path else (eval_dir / "benchmark_comparison.json")
        report: dict[str, Any] = {
            "dataset_split": dataset_split,
            "limit": limit,
            "benchmark_profile": benchmark_profile,
            "v_best": v_best,
            "baseline": baseline_f.model_dump(mode="json"),
            "winner": winner.model_dump(mode="json"),
            "experiments": [r.model_dump(mode="json") for r in results],
            "comparison_md_path": str(md_dest),
            "comparison_json_path": str(json_dest),
        }
        write_benchmark_comparison(report, md_path=md_dest, json_path=json_dest)
        return report

    # Step 2: Prompt tuning A_v1..A_v4 on Nemotron 3.5 Lightning (strictly sequential)
    a_results: list[ExperimentResult] = []
    for pv in ("v1", "v2", "v3", "v4"):
        spec = ExperimentSpec(
            experiment_id=f"A_{pv}",
            label=f"Nemotron 3.5 Lightning + {pv} + tools",
            mode="llm",
            model=NEMOTRON_LIGHTNING,
            prompt_version=pv,
            max_tool_iterations=None,
            is_llm=True,
        )
        res = _execute_one_experiment(
            spec,
            dataset_split=dataset_split,
            dataset_dir=cfg.dataset_dir,
            cache_dir=cfg.cache_dir,
            benchmark_dir=benchmark_dir,
            limit=limit,
            resume=resume,
            llm_judge=llm_judge,
        )
        results.append(res)
        a_results.append(res)

    best_a = max(a_results, key=_ranking_key)
    v_best = best_a.prompt_version

    # Step 3-6: C, B, E, D strictly one at a time
    followup_specs = [
        ExperimentSpec(
            experiment_id="C",
            label="Inkling 2 Mini + v1 minimal prompt + tools",
            mode="llm",
            model=INKLING_MINI,
            prompt_version="v1",
            max_tool_iterations=None,
            is_llm=True,
        ),
        ExperimentSpec(
            experiment_id="B",
            label=f"Inkling 2 Mini + {v_best} optimized prompt + tools",
            mode="llm",
            model=INKLING_MINI,
            prompt_version=v_best,
            max_tool_iterations=None,
            is_llm=True,
        ),
        ExperimentSpec(
            experiment_id="E",
            label=f"Inkling 2 Mini + {v_best} + Python calc + LLM reasoning only",
            mode="llm_reasoning_only",
            model=INKLING_MINI,
            prompt_version=v_best,
            max_tool_iterations=None,
            is_llm=True,
        ),
        ExperimentSpec(
            experiment_id="D",
            label=f"Nemotron 3.5 Lightning + {v_best} + fewer turns (max_iters=4)",
            mode="llm",
            model=NEMOTRON_LIGHTNING,
            prompt_version=v_best,
            max_tool_iterations=4,
            is_llm=True,
        ),
    ]
    for spec in followup_specs:
        results.append(
            _execute_one_experiment(
                spec,
                dataset_split=dataset_split,
                dataset_dir=cfg.dataset_dir,
                cache_dir=cfg.cache_dir,
                benchmark_dir=benchmark_dir,
                limit=limit,
                resume=resume,
                llm_judge=llm_judge,
            )
        )

    # Strictly exclude F when choosing winning LLM configuration
    llm_candidates = [r for r in results if r.is_llm and r.mode != "deterministic"]
    winner = max(llm_candidates, key=_ranking_key)
    baseline_f = next((r for r in results if r.experiment_id == "F"), results[0])

    eval_dir = Path(__file__).resolve().parent
    md_dest = Path(comparison_md_path) if comparison_md_path else (eval_dir / "benchmark_comparison.md")
    json_dest = Path(comparison_json_path) if comparison_json_path else (eval_dir / "benchmark_comparison.json")

    report: dict[str, Any] = {
        "dataset_split": dataset_split,
        "limit": limit,
        "v_best": v_best,
        "baseline": baseline_f.model_dump(mode="json"),
        "winner": winner.model_dump(mode="json"),
        "experiments": [r.model_dump(mode="json") for r in results],
        "comparison_md_path": str(md_dest),
        "comparison_json_path": str(json_dest),
    }
    write_benchmark_comparison(report, md_path=md_dest, json_path=json_dest)
    return report
