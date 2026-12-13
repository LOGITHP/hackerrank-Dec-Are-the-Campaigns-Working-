"""CLI entry point for the 26-state Marketing Campaign Decision Agent & Data Foundation."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_foundation.graph import run_data_foundation_graph  # noqa: E402
from data_foundation.tools import list_cases_tool, sync_data_foundation_tool  # noqa: E402
from src.agent import run_batch, run_case  # noqa: E402
from src.tools import get_default_registry  # noqa: E402
from src.tools.tool_registry import resolve_settings  # noqa: E402


def _run_evaluation_hook(
    output_csv: Path,
    *,
    dataset_dir: Path,
    cache_dir: Path,
    dataset_split: str | None = None,
    require_complete_split: bool | None = None,
    llm_judge: bool = False,
    batch_results: list[dict[str, Any]] | None = None,
    usage_summary: dict[str, Any] | None = None,
    traces_dir: Path | None = None,
    write_reports: bool = True,
    evaluation_md_path: Path | None = None,
    usage_md_path: Path | None = None,
) -> dict[str, Any]:
    """Invoke the 3-layer whole-agent evaluator in evaluation.main."""
    eval_note: str | None = None
    try:
        eval_mod = importlib.import_module("evaluation.main")
        eval_fn = getattr(eval_mod, "evaluate_run", None)
        if callable(eval_fn):
            res = eval_fn(
                output_csv=output_csv,
                dataset_dir=dataset_dir,
                cache_dir=cache_dir,
                traces_dir=traces_dir,
                dataset_split=dataset_split,
                require_complete_split=require_complete_split,
                usage_summary=usage_summary,
                batch_results=batch_results,
                llm_judge=llm_judge,
                write_reports=write_reports,
                evaluation_md_path=evaluation_md_path,
                usage_md_path=usage_md_path,
            )
            compact = {k: v for k, v in res.items() if k not in {"per_request", "case_verdicts"}}
            return {
                "evaluator": "evaluation.main.evaluate_run",
                "result": compact,
                "valid": bool(res.get("valid", False)),
            }
        for fn_name in ("run_evaluation", "evaluate", "main"):
            fn = getattr(eval_mod, fn_name, None)
            if callable(fn):
                res = fn()
                return {
                    "evaluator": f"evaluation.main.{fn_name}",
                    "result": res,
                    "valid": bool(res.get("valid", True)) if isinstance(res, dict) else True,
                }
    except Exception as exc:
        eval_note = str(exc)

    if not output_csv.is_file():
        out: dict[str, Any] = {
            "evaluator": "builtin",
            "output_csv": str(output_csv),
            "exists": False,
            "valid": False,
        }
        if eval_note:
            out["evaluation_main_note"] = eval_note
        return out

    reg = get_default_registry()
    with output_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    schema_failures: list[dict[str, Any]] = []
    for row in rows:
        res_out = reg.invoke(
            "validate_output_schema",
            {"row": row, "dataset_dir": str(dataset_dir), "cache_dir": str(cache_dir)},
        )
        if not res_out.get("valid"):
            schema_failures.append({"case_id": row.get("case_id"), "errors": res_out.get("errors", [])})

    result: dict[str, Any] = {
        "evaluator": "builtin",
        "output_csv": str(output_csv),
        "rows_checked": len(rows),
        "schema_failures": len(schema_failures),
        "valid": len(schema_failures) == 0,
        "failure_details": schema_failures[:10],
    }
    if eval_note:
        result["evaluation_main_note"] = eval_note
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the 26-state LangGraph Marketing Campaign Decision Agent and Data Foundation."
    )
    parser.add_argument(
        "--case-id",
        type=str,
        default=None,
        help="Run the full 26-state orchestrator (or --evidence-only) for a specific case_id.",
    )
    parser.add_argument(
        "--evidence-only",
        action="store_true",
        help="When combined with --case-id, build and print only CaseEvidencePackage JSON.",
    )
    parser.add_argument(
        "--force-sync",
        action="store_true",
        help="Force full cache rebuild ignoring unchanged manifest fingerprints.",
    )
    parser.add_argument(
        "--verify-all",
        action="store_true",
        help="Build CaseEvidencePackage via LangGraph across all scored and sample cases.",
    )
    parser.add_argument(
        "--run-sample",
        action="store_true",
        help="Run the agent across the 37 sample cases and write output.csv.",
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run the agent across all scored cases (500 cases) and write output.csv.",
    )
    parser.add_argument(
        "--dataset-split",
        type=str,
        choices=["scored", "sample", "all"],
        default=None,
        help="Explicit dataset split override for batch execution.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV path (defaults to repo root output.csv).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["llm", "llm_reasoning_only", "deterministic"],
        default="llm",
        help="Execution mode: 'llm', 'llm_reasoning_only', or 'deterministic'.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override main LLM model ID (e.g. 'gemini-3.5-flash-lite' or 'nvidia/nemotron-3.5-lightning-30b-a3b').",
    )
    parser.add_argument(
        "--vision-model",
        type=str,
        default=None,
        help="Override multimodal vision model ID (e.g. 'gemini-3.5-flash-lite').",
    )
    parser.add_argument(
        "--prompt-version",
        type=str,
        default="default",
        help="Prompt variant ('default', 'v1', 'v2', 'v3', 'v4').",
    )
    parser.add_argument(
        "--max-tool-iterations",
        type=int,
        default=None,
        help="Override LANGGRAPH_MAX_TOOL_ITERATIONS bound for the tool-calling loop.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of cases for batch smoke runs.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run 3-layer whole-agent evaluator against the generated output.csv.",
    )
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="Enable optional auxiliary qualitative LLM judge during --evaluate (OFF by default).",
    )
    parser.add_argument(
        "--benchmark-sample",
        "--run-benchmark",
        dest="benchmark_sample",
        action="store_true",
        help="Run the sequential model/prompt benchmark matrix (F, A_v1..A_v4, C, B, E, D) on the sample split.",
    )
    parser.add_argument(
        "--benchmark-profile",
        type=str,
        choices=["full", "gemini3"],
        default="full",
        help="Benchmark profile: 'full' (9 experiments) or 'gemini3' (F baseline + 3 fast Gemini LLM versions).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel worker count when multiple Gemini API keys are configured.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable checkpoint resume when running --benchmark-sample.",
    )
    args = parser.parse_args(argv)

    cfg = resolve_settings()
    sync_report = sync_data_foundation_tool.invoke({"force_rebuild": args.force_sync})
    output_summary: dict[str, Any] = {"startup_sync": sync_report}
    exit_code = 0

    if args.case_id:
        if args.evidence_only:
            pkg = run_data_foundation_graph(args.case_id)
            print(pkg.model_dump_json(indent=2))
            return 0
        res = run_case(
            args.case_id,
            dataset_dir=cfg.dataset_dir,
            cache_dir=cfg.cache_dir,
            mode=args.mode,
            model=args.model,
            vision_model=args.vision_model,
            prompt_version=args.prompt_version,
            max_tool_iterations=args.max_tool_iterations,
            force_sync=False,
        )
        print(
            json.dumps(
                {"startup_sync": sync_report, "case_result": res.model_dump(mode="json")},
                indent=2,
                default=str,
            )
        )
        return 0 if res.status != "FAILED" else 1

    if args.verify_all:
        cases = list_cases_tool.invoke({"dataset_split": "all"})
        warnings_count = 0
        for row in cases:
            pkg = run_data_foundation_graph(row["case_id"])
            warnings_count += len(pkg.instructions.extraction_warnings)
        output_summary["verify_all"] = {
            "verified_cases": len(cases),
            "extraction_warnings": warnings_count,
        }

    if args.benchmark_sample:
        from evaluation.benchmark import run_sequential_benchmark

        bench_split = args.dataset_split or "sample"
        bench_report = run_sequential_benchmark(
            dataset_split=bench_split,
            dataset_dir=cfg.dataset_dir,
            cache_dir=cfg.cache_dir,
            limit=args.limit,
            resume=not args.no_resume,
            llm_judge=args.llm_judge,
            benchmark_profile=args.benchmark_profile,
            workers=args.workers,
        )
        output_summary["benchmark"] = {
            k: v for k, v in bench_report.items() if k != "experiments"
        }
        output_summary["benchmark"]["experiment_ids"] = [
            e["experiment_id"] for e in bench_report.get("experiments", [])
        ]

    out_path = Path(args.output).resolve() if args.output else cfg.output_csv_path
    batch_summary: dict[str, Any] | None = None
    eff_split: str | None = args.dataset_split
    if args.run_sample or args.run_all or args.dataset_split:
        split = args.dataset_split or ("sample" if args.run_sample else "scored")
        eff_split = split
        batch_summary = run_batch(
            dataset_split=split,
            dataset_dir=cfg.dataset_dir,
            cache_dir=cfg.cache_dir,
            output_path=out_path,
            mode=args.mode,
            model=args.model,
            vision_model=args.vision_model,
            prompt_version=args.prompt_version,
            max_tool_iterations=args.max_tool_iterations,
            force_sync=False,
            limit=args.limit,
            max_workers=args.workers,
        )
        compact_batch = {k: v for k, v in batch_summary.items() if k != "results"}
        output_summary["batch_run"] = compact_batch
        if batch_summary.get("failed_cases", 0) > 0:
            exit_code = 1

    if args.evaluate:
        is_default_out = out_path == cfg.output_csv_path.resolve()
        eval_md_dest = (
            (CODE_DIR / "evaluation" / "evaluation.md")
            if is_default_out
            else (out_path.parent / "evaluation.md")
        )
        usage_md_dest = (
            (CODE_DIR / "evaluation" / "usage_report.md")
            if is_default_out
            else (out_path.parent / "usage_report.md")
        )
        req_complete = False if args.limit is not None else (True if eff_split in {"sample", "scored"} else None)
        eval_res = _run_evaluation_hook(
            out_path,
            dataset_dir=cfg.dataset_dir,
            cache_dir=cfg.cache_dir,
            dataset_split=eff_split,
            require_complete_split=req_complete,
            llm_judge=args.llm_judge,
            batch_results=batch_summary.get("results") if batch_summary else None,
            usage_summary=batch_summary.get("token_usage") if batch_summary else None,
            traces_dir=Path(batch_summary["traces_dir"]) if batch_summary and batch_summary.get("traces_dir") else None,
            write_reports=True,
            evaluation_md_path=eval_md_dest,
            usage_md_path=usage_md_dest,
        )
        output_summary["evaluation"] = eval_res
        if eval_res.get("valid") is False:
            exit_code = 1

    print(json.dumps(output_summary, indent=2, default=str))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
