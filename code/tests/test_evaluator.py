"""TDD tests for Task 8: 3-Layer Whole-Agent Evaluator, Sequential Benchmark, and Usage Reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from data_foundation.config import DATASET_DIR
from data_foundation.evidence_builder import build_case_evidence_package_direct
from src.decision.validator import extract_forbidden_temporal_source_ids
from src.llm import LLMResponse, TokenUsageLedger


def _load_sample_rows() -> list[dict[str, str]]:
    with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def test_evaluate_sample_output_passes_all_37_cases_and_writes_evaluation_md(
    tmp_path: Path,
) -> None:
    from evaluation.main import evaluate_run, write_evaluation_report

    cache_dir = tmp_path / ".data_cache"
    eval_md = tmp_path / "evaluation.md"

    report = evaluate_run(
        output_csv=DATASET_DIR / "sample_output.csv",
        dataset_dir=DATASET_DIR,
        cache_dir=cache_dir,
        dataset_split="sample",
    )

    assert report["valid"] is True
    assert report["total_cases"] == 37
    assert report["passed_cases"] == 37
    assert report["failed_cases"] == 0
    assert report["layer1"]["output_validity"] == pytest.approx(1.0)
    assert report["layer1"]["constraint_compliance"] == pytest.approx(1.0)
    assert report["layer1"]["exact_decision_accuracy"] == pytest.approx(1.0)
    assert report["layer1"]["challenge_score"] == pytest.approx(1.0)

    verdicts = {v["case_id"]: v for v in report["case_verdicts"]}
    assert len(verdicts) == 37
    for cid, v in verdicts.items():
        assert v["evidence_verdict"] == "PASS", f"{cid} evidence failed: {v}"
        assert v["reasoning_verdict"] == "PASS", f"{cid} reasoning failed: {v}"
        assert v["decision_verdict"] == "PASS", f"{cid} decision failed: {v}"
        assert v["overall_verdict"] == "PASS", f"{cid} overall failed: {v}"

    write_evaluation_report(report, eval_md)
    assert eval_md.is_file()
    md_text = eval_md.read_text(encoding="utf-8")
    assert "37 / 37" in md_text or "37/37" in md_text
    for cid in verdicts:
        assert cid in md_text
    assert "Evidence" in md_text
    assert "Reasoning" in md_text
    assert "Decision" in md_text


def test_evaluator_catches_injected_layer1_and_layer2_failures(tmp_path: Path) -> None:
    from evaluation.main import evaluate_run

    sample_rows = _load_sample_rows()
    fieldnames = list(sample_rows[0].keys())
    by_id = {r["case_id"]: dict(r) for r in sample_rows}

    # 1. Budget / unallocated_budget_usd mismatch on case_01
    bad_budget = dict(by_id["case_01"])
    bad_budget["unallocated_budget_usd"] = "999"
    csv_budget = tmp_path / "bad_budget.csv"
    _write_csv(csv_budget, fieldnames, [bad_budget])
    rep_budget = evaluate_run(
        output_csv=csv_budget,
        dataset_dir=DATASET_DIR,
        cache_dir=tmp_path / "cache1",
    )
    assert rep_budget["valid"] is False
    assert rep_budget["case_verdicts"][0]["decision_verdict"] == "FAIL"
    assert rep_budget["per_request"][0]["constraint_violations"] > 0

    # 2. Ineligible scope allocation on case_02
    pkg_02 = build_case_evidence_package_direct("case_02", dataset_dir=DATASET_DIR, cache_dir=tmp_path / "cache2")
    assert pkg_02.ineligible_scopes, "case_02 must have ineligible_scopes for test"
    inelig_scope = pkg_02.ineligible_scopes[0].scope_id
    bad_scope = dict(by_id["case_02"])
    bad_scope["allocations_json"] = json.dumps(
        [{"ad_variant_id": "ad_05", "scope": {"scope_id": inelig_scope}, "allocation_usd": 50}]
    )
    bad_scope["unallocated_budget_usd"] = str(int(pkg_02.request.budget_usd) - 50)
    csv_scope = tmp_path / "bad_scope.csv"
    _write_csv(csv_scope, fieldnames, [bad_scope])
    rep_scope = evaluate_run(
        output_csv=csv_scope,
        dataset_dir=DATASET_DIR,
        cache_dir=tmp_path / "cache2",
    )
    assert rep_scope["valid"] is False
    assert rep_scope["case_verdicts"][0]["decision_verdict"] == "FAIL"
    assert rep_scope["case_verdicts"][0]["evidence_verdict"] == "FAIL"

    # 3. Future-dated citation & hallucinated non-existent entity ID
    pkg_01 = build_case_evidence_package_direct("case_01", dataset_dir=DATASET_DIR, cache_dir=tmp_path / "cache3")
    forbidden_ids = sorted(extract_forbidden_temporal_source_ids(pkg_01))
    bad_cite = dict(by_id["case_01"])
    refs = json.loads(bad_cite["evidence_refs_json"])
    if forbidden_ids:
        refs.append({"source_id": forbidden_ids[0], "detail": "Future leaked record"})
    refs.append({"source_id": "outcome-report_999999", "detail": "Fabricated nonexistent report"})
    bad_cite["evidence_refs_json"] = json.dumps(refs)
    csv_cite = tmp_path / "bad_cite.csv"
    _write_csv(csv_cite, fieldnames, [bad_cite])
    rep_cite = evaluate_run(
        output_csv=csv_cite,
        dataset_dir=DATASET_DIR,
        cache_dir=tmp_path / "cache3",
    )
    assert rep_cite["valid"] is False
    assert rep_cite["case_verdicts"][0]["evidence_verdict"] == "FAIL"
    assert rep_cite["per_request"][0]["layer2"]["hallucination_rate"] > 0.0

    # 4. Pending metric value 0 instead of JSON null
    bad_null = dict(by_id["case_01"])
    dms = json.loads(bad_null["decision_metrics_json"])
    pending_fixed = False
    for dm in dms:
        if dm["secondary"]["status"] == "pending":
            dm["secondary"]["value"] = 0
            pending_fixed = True
            break
    assert pending_fixed, "case_01 must have a pending secondary metric"
    bad_null["decision_metrics_json"] = json.dumps(dms)
    csv_null = tmp_path / "bad_null.csv"
    _write_csv(csv_null, fieldnames, [bad_null])
    rep_null = evaluate_run(
        output_csv=csv_null,
        dataset_dir=DATASET_DIR,
        cache_dir=tmp_path / "cache4",
    )
    assert rep_null["valid"] is False
    assert rep_null["per_request"][0]["output_valid"] is False
    assert rep_null["case_verdicts"][0]["decision_verdict"] == "FAIL"

    # 5. Missing required tools + wrong case_id arg + redundant spam in trace JSONL
    traces_dir = tmp_path / "traces_bad"
    traces_dir.mkdir(parents=True, exist_ok=True)
    trace_events = [
        {
            "event_type": "tool_call",
            "case_id": "case_01",
            "tool_name": "calculate_ad_performance",
            "category": "analytics",
            "status": "success",
            "arguments": {"case_id": "case_999"},
            "source_ids": ["case_999"],
            "summary": "Wrong case_id argument",
        },
        *[
            {
                "event_type": "tool_call",
                "case_id": "case_01",
                "tool_name": "calculate_ad_performance",
                "category": "analytics",
                "status": "success",
                "arguments": {"case_id": "case_01"},
                "source_ids": ["case_01"],
                "summary": "Duplicate spam",
            }
            for _ in range(5)
        ],
        {
            "event_type": "run_summary",
            "case_id": "case_01",
            "final_state": "COMPLETED",
            "completed_states": ["RECEIVED", "COMPLETED"],
            "tool_calls_count": 6,
            "retry_count": 0,
            "execution_duration_ms": 150.0,
            "model_used": "nvidia/nemotron-3.5-lightning-30b-a3b",
            "prompt_version": "v3",
        },
    ]
    (traces_dir / "case_01.jsonl").write_text(
        "\n".join(json.dumps(e) for e in trace_events) + "\n",
        encoding="utf-8",
    )
    csv_ok = tmp_path / "case01_ok.csv"
    _write_csv(csv_ok, fieldnames, [by_id["case_01"]])
    rep_trace = evaluate_run(
        output_csv=csv_ok,
        dataset_dir=DATASET_DIR,
        cache_dir=tmp_path / "cache5",
        traces_dir=traces_dir,
    )
    l2 = rep_trace["per_request"][0]["layer2"]
    assert l2["tool_selection_accuracy"] < 1.0
    assert l2["tool_argument_accuracy"] < 1.0
    assert l2["tool_efficiency"] < 1.0
    assert rep_trace["case_verdicts"][0]["reasoning_verdict"] == "FAIL"


def test_layer3_efficiency_formulas_and_usage_report_per_model_breakdown(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from evaluation.main import evaluate_run, write_usage_report

    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-SUPER-SECRET-SHOULD-NEVER-PRINT")
    sample_rows = _load_sample_rows()[:2]
    fieldnames = list(sample_rows[0].keys())
    csv_path = tmp_path / "two_cases.csv"
    _write_csv(csv_path, fieldnames, sample_rows)

    ledger = TokenUsageLedger()
    ledger.record_call(
        model="nvidia/nemotron-3.5-lightning-30b-a3b",
        prompt_tokens=1000,
        completion_tokens=400,
        cached_input_tokens=200,
        reasoning_tokens=100,
        latency_ms=500.0,
        request_id="case_01",
    )
    ledger.record_call(
        model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        prompt_tokens=500,
        completion_tokens=100,
        cached_input_tokens=50,
        reasoning_tokens=0,
        latency_ms=700.0,
        request_id="case_02",
    )
    usage_summary = ledger.get_summary(request_count=2)

    report = evaluate_run(
        output_csv=csv_path,
        dataset_dir=DATASET_DIR,
        cache_dir=tmp_path / "cache",
        usage_summary=usage_summary,
    )
    l3 = report["layer3"]
    assert l3["total_requests"] == 2
    assert l3["successful_requests"] == 2
    assert l3["successful_decisions"] == 2
    assert l3["total_tokens"] == 2000
    assert l3["total_input_tokens"] == 1500
    assert l3["total_output_tokens"] == 500
    assert l3["total_cached_input_tokens"] == 250
    assert l3["total_reasoning_tokens"] == 100
    assert l3["avg_tokens_per_successful_request"] == pytest.approx(1000.0)
    assert l3["success_per_1k_tokens"] == pytest.approx(1.0)

    expected_cost = float(usage_summary.total_estimated_cost_usd)
    assert l3["total_api_cost_usd"] == pytest.approx(expected_cost)
    assert l3["cost_per_successful_decision"] == pytest.approx(expected_cost / 2.0)
    assert l3["cost_normalized_challenge_performance"] == pytest.approx(
        1.0 / (expected_cost / 2.0)
    )
    # token_cost_ratio = avg_tokens_per_request / 1000.0 = 1.0 -> efficiency_score = (1.0 * 1.0) / 1.0 = 1.0
    assert l3["efficiency_score"] == pytest.approx(1.0)

    usage_md = tmp_path / "usage_report.md"
    write_usage_report(report, usage_md)
    text = usage_md.read_text(encoding="utf-8")
    assert "nvidia/nemotron-3.5-lightning-30b-a3b" in text
    assert "nvidia/nemotron-3.5-super-vl-120b-a12b" in text
    assert "2,000" in text or "2000" in text
    assert "250" in text
    assert "100" in text
    assert "nvapi-SUPER-SECRET" not in text


def test_evaluator_optional_llm_judge(tmp_path: Path) -> None:
    from evaluation.main import evaluate_run

    sample_rows = _load_sample_rows()[:1]
    fieldnames = list(sample_rows[0].keys())
    bad_budget = dict(sample_rows[0])
    bad_budget["unallocated_budget_usd"] = "999"
    csv_path = tmp_path / "judge_case.csv"
    _write_csv(csv_path, fieldnames, [bad_budget])

    class _MockJudge:
        def __init__(self) -> None:
            self.calls = 0

        def chat_complete(self, messages, **kwargs) -> LLMResponse:
            del messages, kwargs
            self.calls += 1
            payload = {"score": 0.9, "notes": "Clear creative explanation."}
            return LLMResponse(
                content=json.dumps(payload),
                parsed_json=payload,
                model="nvidia/nemotron-3.5-lightning-30b-a3b",
                prompt_tokens=50,
                completion_tokens=20,
                total_tokens=70,
            )

    judge = _MockJudge()
    rep_off = evaluate_run(
        output_csv=csv_path,
        dataset_dir=DATASET_DIR,
        cache_dir=tmp_path / "c_off",
        llm_judge=False,
        llm_client=judge,
    )
    assert judge.calls == 0
    assert rep_off["per_request"][0]["layer2"]["llm_judge_score"] is None

    rep_on = evaluate_run(
        output_csv=csv_path,
        dataset_dir=DATASET_DIR,
        cache_dir=tmp_path / "c_on",
        llm_judge=True,
        llm_client=judge,
    )
    assert judge.calls == 1
    assert rep_on["per_request"][0]["layer2"]["llm_judge_score"] == pytest.approx(0.9)
    # Auxiliary judge NEVER overrides deterministic constraint failure
    assert rep_on["valid"] is False
    assert rep_on["case_verdicts"][0]["decision_verdict"] == "FAIL"


def test_sequential_benchmark_runner_and_winner_selection(tmp_path: Path) -> None:
    from evaluation.benchmark import run_sequential_benchmark

    sample_rows = _load_sample_rows()[:2]
    fieldnames = list(sample_rows[0].keys())

    active_calls = 0
    max_concurrent = 0
    call_order: list[tuple[str, str, str, int | None]] = []

    def _fake_run_batch(
        *,
        dataset_split="sample",
        output_path=None,
        traces_dir=None,
        mode="llm",
        model=None,
        prompt_version="default",
        max_tool_iterations=None,
        limit=None,
        **kwargs,
    ):
        nonlocal active_calls, max_concurrent
        del dataset_split, limit, kwargs
        active_calls += 1
        max_concurrent = max(max_concurrent, active_calls)
        try:
            eff_model = model or ("deterministic" if mode == "deterministic" else "nvidia/nemotron-3.5-lightning-30b-a3b")
            call_order.append((mode, eff_model, prompt_version, max_tool_iterations))

            # Make A_v1 fail 1 case, A_v3 get 100% with low cost so V_best == "v3"
            rows_to_write = [dict(r) for r in sample_rows]
            if eff_model == "nvidia/nemotron-3.5-lightning-30b-a3b" and prompt_version == "v1":
                rows_to_write[0]["unallocated_budget_usd"] = "999"
            elif eff_model == "thinkingmachines/inkling-2-mini" and prompt_version == "v1":
                rows_to_write[0]["unallocated_budget_usd"] = "999"

            _write_csv(Path(output_path), fieldnames, rows_to_write)
            Path(traces_dir).mkdir(parents=True, exist_ok=True)

            if mode == "deterministic":
                usage = {
                    "total_calls": 0,
                    "total_prompt_tokens": 0,
                    "total_completion_tokens": 0,
                    "total_cached_input_tokens": 0,
                    "total_reasoning_tokens": 0,
                    "total_tokens": 0,
                    "total_estimated_cost_usd": "0.000000",
                    "request_count": len(rows_to_write),
                    "by_model": {},
                }
            else:
                tok_map = {
                    ("nvidia/nemotron-3.5-lightning-30b-a3b", "v3", None): (400, 100, "0.000120"),
                    ("nvidia/nemotron-3.5-lightning-30b-a3b", "v3", 4): (350, 90, "0.000107"),
                    ("thinkingmachines/inkling-2-mini", "v3", None): (420, 110, "0.000043"),
                }
                p_tok, c_tok, cost_s = tok_map.get(
                    (eff_model, prompt_version, max_tool_iterations),
                    (600, 200, "0.000300"),
                )
                usage = {
                    "total_calls": 2,
                    "total_prompt_tokens": p_tok,
                    "total_completion_tokens": c_tok,
                    "total_cached_input_tokens": 20,
                    "total_reasoning_tokens": 10,
                    "total_tokens": p_tok + c_tok,
                    "total_estimated_cost_usd": cost_s,
                    "request_count": len(rows_to_write),
                    "by_model": {
                        eff_model: {
                            "model": eff_model,
                            "calls": 2,
                            "successful_calls": 2,
                            "failed_calls": 0,
                            "retries": 0,
                            "errors": 0,
                            "validation_errors": 0,
                            "prompt_tokens": p_tok,
                            "completion_tokens": c_tok,
                            "cached_input_tokens": 20,
                            "reasoning_tokens": 10,
                            "total_tokens": p_tok + c_tok,
                            "total_latency_ms": 100.0,
                            "avg_latency_ms": 50.0,
                            "estimated_cost_usd": cost_s,
                        }
                    },
                }

            return {
                "dataset_split": "sample",
                "mode": mode,
                "model_used": eff_model,
                "prompt_version": prompt_version,
                "total_cases": len(rows_to_write),
                "completed_cases": len(rows_to_write),
                "clarification_cases": 0,
                "failed_cases": 0,
                "output_csv_path": str(output_path),
                "token_usage": usage,
                "results": [
                    {
                        "case_id": r["case_id"],
                        "status": "COMPLETED",
                        "retry_count": 0,
                        "tool_calls_count": 10,
                        "llm_calls_count": 0 if mode == "deterministic" else 1,
                        "execution_duration_ms": 40.0,
                        "model_used": eff_model,
                        "prompt_version": prompt_version,
                    }
                    for r in rows_to_write
                ],
            }
        finally:
            active_calls -= 1

    comp_md = tmp_path / "benchmark_comparison.md"
    comp_json = tmp_path / "benchmark_comparison.json"
    with patch("evaluation.benchmark.run_batch", side_effect=_fake_run_batch):
        bench = run_sequential_benchmark(
            dataset_dir=DATASET_DIR,
            cache_dir=tmp_path / ".data_cache",
            comparison_md_path=comp_md,
            comparison_json_path=comp_json,
            limit=2,
            resume=False,
        )

    assert max_concurrent == 1
    exp_ids = [e["experiment_id"] for e in bench["experiments"]]
    assert exp_ids == ["F", "A_v1", "A_v2", "A_v3", "A_v4", "C", "B", "E", "D"]
    assert bench["v_best"] == "v3"
    # Verify B, E, D inherited V_best == "v3"
    by_exp = {e["experiment_id"]: e for e in bench["experiments"]}
    assert by_exp["B"]["prompt_version"] == "v3"
    assert by_exp["E"]["prompt_version"] == "v3"
    assert by_exp["E"]["mode"] == "llm_reasoning_only"
    assert by_exp["D"]["prompt_version"] == "v3"
    assert by_exp["D"]["max_tool_iterations"] == 4

    # Winner MUST be an LLM experiment, never Python-only F
    assert bench["winner"]["experiment_id"] != "F"
    assert bench["winner"]["mode"] != "deterministic"
    assert bench["winner"]["experiment_id"] == "B"

    # Checkpoints persisted
    for eid in exp_ids:
        assert (tmp_path / ".data_cache" / "benchmark" / f"{eid}.json").is_file()

    assert comp_md.is_file()
    assert comp_json.is_file()
    md_text = comp_md.read_text(encoding="utf-8")
    for eid in exp_ids:
        assert eid in md_text
    assert "efficiency_score" in md_text


def test_cli_evaluate_integration_end_to_end(tmp_path: Path, capsys) -> None:
    import main as cli_main

    out_csv = tmp_path / "cli_eval_out.csv"
    rc = cli_main.main(
        [
            "--run-sample",
            "--limit",
            "2",
            "--mode",
            "deterministic",
            "--output",
            str(out_csv),
            "--evaluate",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["evaluation"]["valid"] is True
    assert payload["evaluation"]["evaluator"].startswith("evaluation.main")
    assert payload["evaluation"]["result"]["total_cases"] == 2
    assert payload["evaluation"]["result"]["passed_cases"] == 2


def test_cumulative_delta_with_zero_token_clarification_cases(tmp_path: Path) -> None:
    from evaluation.main import evaluate_run

    sample_rows = _load_sample_rows()[:4]
    fieldnames = list(sample_rows[0].keys())
    csv_path = tmp_path / "mixed_batch.csv"
    _write_csv(csv_path, fieldnames, sample_rows)

    # Batch order: [case_01 (400 tok), case_02 (0 tok NEEDS_CLARIFICATION), case_03 (+600=1000 tok), case_04 (0 tok NEEDS_CLARIFICATION)]
    batch_results = [
        {
            "case_id": sample_rows[0]["case_id"],
            "status": "COMPLETED",
            "model_used": "nvidia/nemotron-3.5-lightning-30b-a3b",
            "prompt_version": "v4",
            "llm_calls_count": 2,
            "token_usage": {
                "total_calls": 2,
                "total_prompt_tokens": 300,
                "total_completion_tokens": 100,
                "total_cached_input_tokens": 20,
                "total_reasoning_tokens": 10,
                "total_tokens": 400,
            },
        },
        {
            "case_id": sample_rows[1]["case_id"],
            "status": "NEEDS_CLARIFICATION",
            "model_used": "nvidia/nemotron-3.5-lightning-30b-a3b",
            "prompt_version": "v4",
            "llm_calls_count": 0,
            "token_usage": {
                "total_calls": 0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_cached_input_tokens": 0,
                "total_reasoning_tokens": 0,
                "total_tokens": 0,
            },
        },
        {
            "case_id": sample_rows[2]["case_id"],
            "status": "COMPLETED",
            "model_used": "nvidia/nemotron-3.5-lightning-30b-a3b",
            "prompt_version": "v4",
            "llm_calls_count": 5,
            "token_usage": {
                "total_calls": 5,
                "total_prompt_tokens": 750,
                "total_completion_tokens": 250,
                "total_cached_input_tokens": 50,
                "total_reasoning_tokens": 30,
                "total_tokens": 1000,
            },
        },
        {
            "case_id": sample_rows[3]["case_id"],
            "status": "NEEDS_CLARIFICATION",
            "model_used": "nvidia/nemotron-3.5-lightning-30b-a3b",
            "prompt_version": "v4",
            "llm_calls_count": 0,
            "token_usage": {
                "total_calls": 0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_cached_input_tokens": 0,
                "total_reasoning_tokens": 0,
                "total_tokens": 0,
            },
        },
    ]
    auth_usage = {
        "total_calls": 5,
        "total_prompt_tokens": 750,
        "total_completion_tokens": 250,
        "total_cached_input_tokens": 50,
        "total_reasoning_tokens": 30,
        "total_tokens": 1000,
        "total_estimated_cost_usd": "0.000263",
        "request_count": 4,
        "by_model": {},
    }

    report = evaluate_run(
        output_csv=csv_path,
        dataset_dir=DATASET_DIR,
        cache_dir=tmp_path / "cache",
        batch_results=batch_results,
        usage_summary=auth_usage,
    )
    by_cid = {r["case_id"]: r for r in report["per_request"]}
    assert by_cid[sample_rows[0]["case_id"]]["total_tokens"] == 400
    assert by_cid[sample_rows[0]["case_id"]]["llm_calls"] == 2
    assert by_cid[sample_rows[1]["case_id"]]["total_tokens"] == 0
    assert by_cid[sample_rows[1]["case_id"]]["llm_calls"] == 0
    # Must subtract prev=(400, ...), NOT reset to 0 after zero-token case_02!
    assert by_cid[sample_rows[2]["case_id"]]["total_tokens"] == 600
    assert by_cid[sample_rows[2]["case_id"]]["input_tokens"] == 450
    assert by_cid[sample_rows[2]["case_id"]]["output_tokens"] == 150
    assert by_cid[sample_rows[2]["case_id"]]["llm_calls"] == 3
    assert by_cid[sample_rows[3]["case_id"]]["total_tokens"] == 0
    assert by_cid[sample_rows[3]["case_id"]]["llm_calls"] == 0


def test_needs_clarification_trace_scoped_tools_pass_reasoning_verdict(tmp_path: Path) -> None:
    from evaluation.main import evaluate_run

    sample_rows = _load_sample_rows()
    fieldnames = list(sample_rows[0].keys())
    csv_path = tmp_path / "clar_case.csv"
    _write_csv(csv_path, fieldnames, [sample_rows[0]])

    traces_dir = tmp_path / "traces_clar"
    traces_dir.mkdir(parents=True, exist_ok=True)
    clar_events = [
        {
            "event_type": "tool_call",
            "case_id": "case_01",
            "tool_name": tname,
            "category": "data",
            "status": "success",
            "source_ids": ["case_01"],
            "summary": f"Ran {tname}",
        }
        for tname in (
            "validate_request",
            "load_campaign_brief",
            "build_evidence_package",
            "extract_campaign_objective",
        )
    ] + [
        {
            "event_type": "run_summary",
            "case_id": "case_01",
            "final_state": "NEEDS_CLARIFICATION",
            "completed_states": ["RECEIVED", "VALIDATING", "CONTEXT_LOADING", "RULE_EXTRACTION", "NEEDS_CLARIFICATION"],
            "tool_calls_count": 4,
            "retry_count": 0,
            "execution_duration_ms": 25.0,
        }
    ]
    (traces_dir / "case_01.jsonl").write_text(
        "\n".join(json.dumps(e) for e in clar_events) + "\n",
        encoding="utf-8",
    )

    rep = evaluate_run(
        output_csv=csv_path,
        dataset_dir=DATASET_DIR,
        cache_dir=tmp_path / "cache_clar",
        traces_dir=traces_dir,
    )
    l2 = rep["per_request"][0]["layer2"]
    assert l2["tool_selection_accuracy"] == pytest.approx(1.0)
    assert l2["tool_argument_accuracy"] == pytest.approx(1.0)
    assert rep["case_verdicts"][0]["evidence_verdict"] == "PASS"
    assert rep["case_verdicts"][0]["reasoning_verdict"] == "PASS"


def test_proposed_test_uses_planned_rollout_spend_and_catches_status_mismatch(
    tmp_path: Path,
) -> None:
    from decimal import Decimal
    from evaluation.main import evaluate_run
    from src.analytics import analyze_ad_and_scope_performance
    from src.agent.evidence_manager import EvidenceManager
    from src.decision import optimize_campaign_allocation
    from src.decision.output_formatter import OUTPUT_CSV_COLUMNS, format_challenge_row
    from src.data.canonical_models import Decision

    # 1. Multi-slot case_138: test available_for_test_usd evaluated at planned_rollout_spend_usd=spent
    pkg_138 = build_case_evidence_package_direct("case_138", dataset_dir=DATASET_DIR, cache_dir=tmp_path / "c138")
    perf_base = analyze_ad_and_scope_performance(pkg_138)
    allocs_138 = optimize_campaign_allocation(pkg_138, perf_base)
    spent_138 = sum((a.allocation_usd for a in allocs_138), Decimal("0"))
    perf_spent = analyze_ad_and_scope_performance(pkg_138, planned_rollout_spend_usd=spent_138)
    slot = perf_spent.financial_evaluation.recommended_test_slot or perf_spent.financial_evaluation.test_slot_evaluations[0]

    mgr = EvidenceManager(case_id="case_138")
    dec_138 = Decision(
        case_id="case_138",
        allocations=allocs_138,
        unallocated_budget_usd=max(Decimal("0"), pkg_138.request.budget_usd - spent_138),
        decision_metrics=mgr.build_decision_metrics(pkg_138, perf_spent),
        creative_recommendations=[],
        comparisons=mgr.build_comparisons(pkg_138, perf_spent),
        evidence_refs=mgr.build_evidence_refs(pkg_138, allocs_138),
        rationale="Grounded rollout and multi-slot test evaluation for case_138.",
    )
    row_ok = format_challenge_row(dec_138)
    csv_ok = tmp_path / "case138_ok.csv"
    _write_csv(csv_ok, list(OUTPUT_CSV_COLUMNS), [row_ok])
    rep_ok = evaluate_run(output_csv=csv_ok, dataset_dir=DATASET_DIR, cache_dir=tmp_path / "c138")
    assert rep_ok["valid"] is True
    assert rep_ok["case_verdicts"][0]["reasoning_verdict"] == "PASS"

    # Inject wrong available_for_test_usd (failing planned_rollout_spend_usd check)
    bad_cmp = json.loads(row_ok["comparisons_json"])
    for item in bad_cmp:
        if item.get("status") == "proposed":
            item["available_for_test_usd"] = float(slot.available_for_test_usd) + 500.0
    row_bad_slot = dict(row_ok)
    row_bad_slot["comparisons_json"] = json.dumps(bad_cmp)
    csv_bad_slot = tmp_path / "case138_bad_slot.csv"
    _write_csv(csv_bad_slot, list(OUTPUT_CSV_COLUMNS), [row_bad_slot])
    rep_bad_slot = evaluate_run(output_csv=csv_bad_slot, dataset_dir=DATASET_DIR, cache_dir=tmp_path / "c138")
    assert rep_bad_slot["valid"] is False
    assert rep_bad_slot["case_verdicts"][0]["reasoning_verdict"] == "FAIL"

    # 2. Flag confirmed vs pending status mismatch in decision_metrics_json
    sample_rows = _load_sample_rows()
    bad_status = dict(sample_rows[0])
    dms = json.loads(bad_status["decision_metrics_json"])
    flipped = False
    for dm in dms:
        if dm["secondary"]["status"] == "confirmed":
            dm["secondary"]["status"] = "pending"
            dm["secondary"]["value"] = None
            dm["secondary"]["meets_limit"] = None
            flipped = True
            break
    assert flipped
    bad_status["decision_metrics_json"] = json.dumps(dms)
    csv_status = tmp_path / "bad_status.csv"
    _write_csv(csv_status, list(sample_rows[0].keys()), [bad_status])
    rep_status = evaluate_run(output_csv=csv_status, dataset_dir=DATASET_DIR, cache_dir=tmp_path / "c_stat")
    assert rep_status["valid"] is False
    assert rep_status["case_verdicts"][0]["reasoning_verdict"] == "FAIL"


def test_standalone_cli_scored_split_enforces_completeness(tmp_path: Path, capsys) -> None:
    from evaluation.main import main as eval_cli_main
    from src.agent import run_batch

    out_csv = tmp_path / "partial_scored.csv"
    run_batch(
        dataset_split="scored",
        limit=1,
        mode="deterministic",
        dataset_dir=DATASET_DIR,
        cache_dir=tmp_path / "c_scored",
        output_path=out_csv,
    )

    rc_fail = eval_cli_main(
        [
            "--output",
            str(out_csv),
            "--dataset-split",
            "scored",
            "--evaluation-md",
            str(tmp_path / "eval_fail.md"),
            "--usage-md",
            str(tmp_path / "usage_fail.md"),
        ]
    )
    assert rc_fail == 1
    out_payload = json.loads(capsys.readouterr().out)
    assert out_payload["valid"] is False
    assert out_payload["total_cases"] == 500
    assert out_payload["failed_cases"] >= 499

    rc_partial = eval_cli_main(
        [
            "--output",
            str(out_csv),
            "--dataset-split",
            "scored",
            "--allow-partial",
            "--evaluation-md",
            str(tmp_path / "eval_part.md"),
            "--usage-md",
            str(tmp_path / "usage_part.md"),
        ]
    )
    assert rc_partial == 0
    partial_payload = json.loads(capsys.readouterr().out)
    assert partial_payload["valid"] is True
    assert partial_payload["total_cases"] == 1


def test_oracle_tied_optimal_allocation_equivalence(tmp_path: Path) -> None:
    from decimal import Decimal
    from evaluation.main import evaluate_run
    from src.analytics import analyze_ad_and_scope_performance
    from src.agent.evidence_manager import EvidenceManager
    from src.data.canonical_models import Allocation, Decision
    from src.decision.output_formatter import OUTPUT_CSV_COLUMNS, format_challenge_row

    # Build a clean cost_per_outcome scored case with two fundable variants forced to equal efficiency rate & cap
    pkg = build_case_evidence_package_direct("case_38", dataset_dir=DATASET_DIR, cache_dir=tmp_path / "c_tie")
    perf = analyze_ad_and_scope_performance(pkg)
    fundable = [v for v in perf.variant_metrics if v.eligible_scope and v.bookable and v.secondary_meets_limit is True]
    assert len(fundable) >= 2, "case_38 must have >= 2 fundable variants for tie test"
    v_a, v_b = fundable[0], fundable[1]
    tied_variants = []
    for v in perf.variant_metrics:
        if (v.scope_id, v.ad_id) in {(v_a.scope_id, v_a.ad_id), (v_b.scope_id, v_b.ad_id)}:
            tied_variants.append(
                v.model_copy(
                    update={
                        "total_spend_usd": Decimal("50"),
                        "total_qualifying_outcomes": 10,
                        "primary_metric_value": Decimal("5.00"),
                        "effective_max_spend_usd": pkg.request.budget_usd,
                    }
                )
            )
        else:
            tied_variants.append(v.model_copy(update={"bookable": False}))
    tied_perf = perf.model_copy(update={"variant_metrics": tied_variants})

    mgr = EvidenceManager(case_id="case_38")
    # Pick v_b at full budget (tied with v_a, while OR-Tools tie-breaks deterministically to v_a)
    alt_allocs = [
        Allocation(
            ad_variant_id=v_b.ad_id,
            scope_id=v_b.scope_id,
            allocation_usd=pkg.request.budget_usd,
        )
    ]
    dec_tie = Decision(
        case_id="case_38",
        allocations=alt_allocs,
        unallocated_budget_usd=Decimal("0"),
        decision_metrics=mgr.build_decision_metrics(pkg, tied_perf),
        creative_recommendations=[],
        comparisons=[],
        evidence_refs=mgr.build_evidence_refs(pkg, alt_allocs),
        rationale="Tied optimal variant selection with equal CPO and full compliance.",
    )
    csv_tie = tmp_path / "tied_opt.csv"
    _write_csv(csv_tie, list(OUTPUT_CSV_COLUMNS), [format_challenge_row(dec_tie)])

    with patch("evaluation.main.analyze_ad_and_scope_performance", return_value=tied_perf):
        rep_tie = evaluate_run(
            output_csv=csv_tie,
            dataset_dir=DATASET_DIR,
            cache_dir=tmp_path / "c_tie",
        )
    assert rep_tie["valid"] is True
    assert rep_tie["case_verdicts"][0]["decision_verdict"] == "PASS"
    assert rep_tie["per_request"][0]["layer1"]["decision_correct"] is True

    # Suboptimal allocation (under-spending budget when equal-rate capacity remains) must still fail
    sub_allocs = [
        Allocation(
            ad_variant_id=v_b.ad_id,
            scope_id=v_b.scope_id,
            allocation_usd=Decimal("50"),
        )
    ]
    dec_sub = Decision(
        case_id="case_38",
        allocations=sub_allocs,
        unallocated_budget_usd=pkg.request.budget_usd - Decimal("50"),
        decision_metrics=mgr.build_decision_metrics(pkg, tied_perf),
        creative_recommendations=[],
        comparisons=[],
        evidence_refs=mgr.build_evidence_refs(pkg, sub_allocs),
        rationale="Suboptimal under-allocation leaving budget unused.",
    )
    csv_sub = tmp_path / "sub_opt.csv"
    _write_csv(csv_sub, list(OUTPUT_CSV_COLUMNS), [format_challenge_row(dec_sub)])
    with patch("evaluation.main.analyze_ad_and_scope_performance", return_value=tied_perf):
        rep_sub = evaluate_run(
            output_csv=csv_sub,
            dataset_dir=DATASET_DIR,
            cache_dir=tmp_path / "c_tie",
        )
    assert rep_sub["valid"] is False
    assert rep_sub["case_verdicts"][0]["decision_verdict"] == "FAIL"
    assert rep_sub["per_request"][0]["layer1"]["decision_correct"] is False
