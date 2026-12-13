"""Entry point for running and inspecting the deterministic LangGraph Data Foundation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_foundation.graph import run_data_foundation_graph  # noqa: E402
from data_foundation.tools import list_cases_tool, sync_data_foundation_tool  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the incremental Data Foundation sync and LangGraph evidence builder."
    )
    parser.add_argument(
        "--case-id",
        type=str,
        default=None,
        help="Build and print a structured CaseEvidencePackage JSON for a specific case_id.",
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
    args = parser.parse_args()

    sync_report = sync_data_foundation_tool.invoke({"force_rebuild": args.force_sync})
    print(json.dumps({"startup_sync": sync_report}, indent=2))

    if args.case_id:
        pkg = run_data_foundation_graph(args.case_id)
        print(pkg.model_dump_json(indent=2))
        return 0

    if args.verify_all:
        cases = list_cases_tool.invoke({"dataset_split": "all"})
        warnings_count = 0
        for row in cases:
            pkg = run_data_foundation_graph(row["case_id"])
            warnings_count += len(pkg.instructions.extraction_warnings)
        print(
            json.dumps(
                {
                    "verified_cases": len(cases),
                    "extraction_warnings": warnings_count,
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
