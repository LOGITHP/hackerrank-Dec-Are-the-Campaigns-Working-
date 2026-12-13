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


def _run_evaluation_hook(output_csv: Path, *, dataset_dir: Path, cache_dir: Path) -> dict[str, Any]:
    """Invoke evaluation.main when populated (Task 8), else run built-in schema/gate verification."""
    eval_note: str | None = None
    try:
        eval_mod = importlib.import_module("evaluation.main")
        for fn_name in ("run_evaluation", "evaluate", "main"):
            fn = getattr(eval_mod, fn_name, None)
            if callable(fn):
                res = fn()
                return {"evaluator": f"evaluation.main.{fn_name}", "result": res, "valid": True}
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
        help="Override NVIDIA NIM main model ID (e.g. 'nvidia/nemotron-3.5-lightning-30b-a3b').",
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
        help="Run evaluator / schema validation against the generated output.csv.",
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

    out_path = Path(args.output).resolve() if args.output else cfg.output_csv_path
    if args.run_sample or args.run_all or args.dataset_split:
        split = args.dataset_split or ("sample" if args.run_sample else "scored")
        batch_summary = run_batch(
            dataset_split=split,
            dataset_dir=cfg.dataset_dir,
            cache_dir=cfg.cache_dir,
            output_path=out_path,
            mode=args.mode,
            model=args.model,
            prompt_version=args.prompt_version,
            max_tool_iterations=args.max_tool_iterations,
            force_sync=False,
            limit=args.limit,
        )
        compact_batch = {k: v for k, v in batch_summary.items() if k != "results"}
        output_summary["batch_run"] = compact_batch
        if batch_summary.get("failed_cases", 0) > 0:
            exit_code = 1

    if args.evaluate:
        eval_res = _run_evaluation_hook(
            out_path, dataset_dir=cfg.dataset_dir, cache_dir=cfg.cache_dir
        )
        output_summary["evaluation"] = eval_res
        if eval_res.get("valid") is False:
            exit_code = 1

    print(json.dumps(output_summary, indent=2, default=str))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
