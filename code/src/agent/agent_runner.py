"""Single-case and batch runner executing the 26-state orchestrator and writing output.csv."""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal, Sequence

from data_foundation.tools import list_cases_tool, sync_data_foundation_tool
from src.agent.execution_state import ExecutionPhase, create_initial_state
from src.agent.orchestrator import CaseRunResult, build_full_agent_graph
from src.config import Settings
from src.decision.output_formatter import write_output_csv
from src.llm.llm_client import NVIDIANIMClient, TokenUsageLedger
from src.llm.retry_handler import RetryConfig
from src.tools.tool_registry import ToolRegistry, resolve_settings, use_case_package_cache


def _result_from_final_state(final_state: dict[str, Any]) -> CaseRunResult:
    final_phase_raw = final_state.get("current_state", ExecutionPhase.FAILED)
    final_phase = (
        final_phase_raw
        if isinstance(final_phase_raw, ExecutionPhase)
        else ExecutionPhase(str(final_phase_raw))
    )
    if final_phase == ExecutionPhase.COMPLETED:
        status: Literal["COMPLETED", "NEEDS_CLARIFICATION", "FAILED"] = "COMPLETED"
    elif final_phase == ExecutionPhase.NEEDS_CLARIFICATION:
        status = "NEEDS_CLARIFICATION"
    else:
        status = "FAILED"

    decision = final_state.get("decision_draft")
    csv_row = final_state.get("output_row")
    trace_raw = final_state.get("trace_path")
    output_json_str = json.dumps(decision, ensure_ascii=False) if decision else ""
    allocs = list(final_state.get("optimized_allocations", []))
    unalloc = (
        str(decision.get("unallocated_budget_usd", "0"))
        if isinstance(decision, dict)
        else "0"
    )
    token_usage = dict(final_state.get("token_usage", {}))
    dur_ms = float(final_state.get("execution_duration_ms", 0.0))

    return CaseRunResult(
        case_id=str(final_state.get("case_id", "")),
        final_state=final_phase,
        status=status,
        allocations=allocs,
        unallocated_budget_usd=unalloc,
        decision=decision if isinstance(decision, dict) else None,
        output_json_str=output_json_str,
        csv_row=csv_row if isinstance(csv_row, dict) else None,
        trace_path=Path(trace_raw) if trace_raw else None,
        evidence_refs=list(final_state.get("evidence_references", [])),
        validation_result=dict(final_state.get("validation_result", {})),
        validation_failures=list(final_state.get("validation_failures", [])),
        completed_states=list(final_state.get("completed_states", [])),
        skipped_states=list(final_state.get("skipped_states", [])),
        retry_count=int(final_state.get("retry_count", 0)),
        tool_iteration_count=int(final_state.get("tool_iteration_count", 0)),
        tool_calls_count=len(final_state.get("tool_calls", [])),
        llm_calls_count=int(final_state.get("llm_calls_count", token_usage.get("total_calls", 0))),
        token_usage=token_usage,
        reasoning_tokens=int(final_state.get("reasoning_tokens", token_usage.get("total_reasoning_tokens", 0))),
        cached_input_tokens=int(final_state.get("cached_input_tokens", token_usage.get("total_cached_input_tokens", 0))),
        duration_ms=dur_ms,
        execution_duration_ms=dur_ms,
        dataset_version=str(final_state.get("dataset_version", "unknown")),
        model_used=str(final_state.get("model_used", "")),
        prompt_version=str(final_state.get("prompt_version", "default")),
        clarification_reason=final_state.get("clarification_reason"),
        failure_reason=final_state.get("failure_reason"),
        failure_category=final_state.get("failure_category"),
    )


def run_case(
    case_id: str,
    *,
    dataset_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    registry: ToolRegistry | None = None,
    llm_client: Any | None = None,
    settings: Settings | None = None,
    mode: Literal["llm", "llm_reasoning_only", "deterministic"] = "llm",
    model: str | None = None,
    vision_model: str | None = None,
    prompt_version: str = "default",
    force_sync: bool = False,
    max_retries: int = 3,
    max_tool_iterations: int | None = None,
    traces_dir: Path | None = None,
    compiled_graph: Any | None = None,
) -> CaseRunResult:
    """Execute the 26-state orchestrator for one case_id and return CaseRunResult."""
    cfg = settings or resolve_settings(dataset_dir=dataset_dir, cache_dir=cache_dir)
    updates: dict[str, Any] = {}
    if model and model.strip():
        updates["nvidia_main_model"] = model.strip()
    if vision_model and vision_model.strip():
        updates["nvidia_vision_model"] = vision_model.strip()
    if updates:
        cfg = cfg.model_copy(update=updates)
    effective_max_iters = (
        max_tool_iterations
        if max_tool_iterations is not None
        else cfg.langgraph_max_tool_iterations
    )
    graph = compiled_graph or build_full_agent_graph(
        registry=registry,
        llm_client=llm_client,
        settings=cfg,
        mode=mode,
        model=cfg.nvidia_main_model,
        prompt_version=prompt_version,
        traces_dir=traces_dir,
    )
    initial_state = create_initial_state(
        case_id,
        dataset_dir=str(cfg.dataset_dir),
        cache_dir=str(cfg.cache_dir),
        mode=mode,
        prompt_version=prompt_version,
        force_sync=force_sync,
        max_retries=max_retries,
        max_tool_iterations=effective_max_iters,
        model_used=cfg.nvidia_main_model,
    )
    recursion_limit = max(60, 35 + max(0, int(max_retries)) * 5)
    with use_case_package_cache():
        final_state = graph.invoke(initial_state, config={"recursion_limit": recursion_limit})
    return _result_from_final_state(final_state)


def run_batch(
    *,
    dataset_split: Literal["scored", "sample", "all"] = "scored",
    case_ids: Sequence[str] | None = None,
    dataset_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    output_path: str | Path | None = None,
    registry: ToolRegistry | None = None,
    llm_client: Any | None = None,
    settings: Settings | None = None,
    mode: Literal["llm", "llm_reasoning_only", "deterministic"] = "llm",
    model: str | None = None,
    vision_model: str | None = None,
    prompt_version: str = "default",
    force_sync: bool = False,
    max_retries: int = 3,
    max_tool_iterations: int | None = None,
    traces_dir: Path | None = None,
    limit: int | None = None,
    max_workers: int = 1,
    gemini_api_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run the orchestrator across a dataset split or explicit case_ids and write output.csv."""
    t0 = time.perf_counter()
    cfg = settings or resolve_settings(dataset_dir=dataset_dir, cache_dir=cache_dir)
    updates: dict[str, Any] = {}
    if model and model.strip():
        updates["nvidia_main_model"] = model.strip()
    if vision_model and vision_model.strip():
        updates["nvidia_vision_model"] = vision_model.strip()
    if updates:
        cfg = cfg.model_copy(update=updates)
    out_csv = Path(output_path) if output_path is not None else cfg.output_csv_path

    sync_report = sync_data_foundation_tool.invoke(
        {
            "dataset_dir": str(cfg.dataset_dir),
            "cache_dir": str(cfg.cache_dir),
            "force_rebuild": force_sync,
        }
    )

    if case_ids is not None:
        target_ids = [str(c) for c in case_ids]
    else:
        listed = list_cases_tool.invoke(
            {
                "dataset_split": dataset_split,
                "dataset_dir": str(cfg.dataset_dir),
                "cache_dir": str(cfg.cache_dir),
            }
        )
        target_ids = [row["case_id"] for row in listed]
    if limit is not None and limit > 0:
        target_ids = target_ids[:limit]

    effective_client = llm_client
    key_pool: tuple[str, ...] = tuple(
        k.strip()
        for k in (gemini_api_keys if gemini_api_keys is not None else cfg.gemini_api_keys)
        if k and k.strip()
    )
    if not key_pool and cfg.gemini_api_key.strip():
        key_pool = (cfg.gemini_api_key.strip(),)

    eff_workers = max(1, int(max_workers))
    use_parallel_pool = (
        llm_client is None
        and eff_workers > 1
        and mode != "deterministic"
        and len(target_ids) > 1
    )

    total_cases = len(target_ids)
    results: list[CaseRunResult] = []
    csv_rows: list[dict[str, str]] = []
    completed_cases = 0
    clarification_cases = 0
    failed_cases = 0
    merged_ledger = TokenUsageLedger()

    if use_parallel_pool:
        actual_workers = min(eff_workers, len(target_ids))
        worker_cfgs: list[Settings] = []
        worker_clients: list[NVIDIANIMClient | None] = []
        worker_graphs: list[Any] = []
        for w_idx in range(actual_workers):
            w_cfg = cfg
            if key_pool:
                assigned_key = key_pool[w_idx % len(key_pool)]
                w_cfg = cfg.model_copy(
                    update={"gemini_api_key": assigned_key, "gemini_api_keys": (assigned_key,)}
                )
            chat_fbs = (
                [
                    m
                    for m in (
                        "gemini-3.5-flash-lite",
                        "gemini-3.1-flash-lite",
                        *(
                            ["minimaxai/minimax-m3.1-flash", "nvidia/nemotron-3.5-lightning-30b-a3b"]
                            if w_cfg.nvidia_api_key.strip()
                            else []
                        ),
                    )
                    if m != w_cfg.nvidia_main_model
                ]
                if w_cfg.nvidia_main_model.lower().startswith(("gemini-", "gemma-"))
                else []
            )
            vis_fbs = (
                [
                    "gemini-3.1-flash-lite",
                    *(
                        ["nvidia/nemotron-3.5-super-vl-120b-a12b"]
                        if w_cfg.nvidia_api_key.strip()
                        else []
                    ),
                ]
                if w_cfg.nvidia_vision_model.lower().startswith(("gemini-", "gemma-"))
                else []
            )
            w_client = (
                NVIDIANIMClient(
                    settings=w_cfg,
                    ledger=TokenUsageLedger(),
                    fallback_chat_models=chat_fbs,
                    fallback_vision_models=vis_fbs,
                    retry_config=RetryConfig(
                        max_retries=max(w_cfg.llm_max_retries, 4),
                        max_wait_seconds=35.0,
                    ),
                )
                if (w_cfg.nvidia_api_key.strip() or w_cfg.gemini_api_key.strip())
                else None
            )
            w_graph = build_full_agent_graph(
                registry=registry,
                llm_client=w_client,
                settings=w_cfg,
                mode=mode,
                model=w_cfg.nvidia_main_model,
                prompt_version=prompt_version,
                traces_dir=traces_dir,
            )
            worker_cfgs.append(w_cfg)
            worker_clients.append(w_client)
            worker_graphs.append(w_graph)

        ordered_results: dict[int, CaseRunResult] = {}

        def _run_shard(worker_slot: int, indexed_items: list[tuple[int, str]]) -> list[tuple[int, CaseRunResult]]:
            w_cfg = worker_cfgs[worker_slot]
            w_client = worker_clients[worker_slot]
            w_graph = worker_graphs[worker_slot]
            shard_out: list[tuple[int, CaseRunResult]] = []
            with use_case_package_cache():
                for idx, cid in indexed_items:
                    if w_client is not None and hasattr(w_client, "ledger") and hasattr(w_client.ledger, "reset"):
                        w_client.ledger.reset()
                    res = run_case(
                        cid,
                        dataset_dir=w_cfg.dataset_dir,
                        cache_dir=w_cfg.cache_dir,
                        registry=registry,
                        llm_client=w_client,
                        settings=w_cfg,
                        mode=mode,
                        model=w_cfg.nvidia_main_model,
                        vision_model=w_cfg.nvidia_vision_model,
                        prompt_version=prompt_version,
                        force_sync=False,
                        max_retries=max_retries,
                        max_tool_iterations=max_tool_iterations,
                        traces_dir=traces_dir,
                        compiled_graph=w_graph,
                    )
                    if w_client is not None and hasattr(w_client, "ledger"):
                        merged_ledger.merge(w_client.ledger)
                    shard_out.append((idx, res))
                    print(
                        f"[{dataset_split}:{mode}:{prompt_version} w{worker_slot + 1} {idx}/{total_cases}] "
                        f"{cid} -> {res.status} ({res.duration_ms:.0f}ms, tokens={res.token_usage.get('total_tokens', 0)})",
                        file=sys.stderr,
                        flush=True,
                    )
            return shard_out

        shards: list[list[tuple[int, str]]] = [[] for _ in range(actual_workers)]
        for idx, cid in enumerate(target_ids, start=1):
            shards[(idx - 1) % actual_workers].append((idx, cid))

        with ThreadPoolExecutor(max_workers=actual_workers) as pool:
            futs = [pool.submit(_run_shard, w_idx, shard) for w_idx, shard in enumerate(shards) if shard]
            for fut in as_completed(futs):
                for idx, res in fut.result():
                    ordered_results[idx] = res

        for idx in range(1, total_cases + 1):
            res = ordered_results[idx]
            results.append(res)
            if res.status == "COMPLETED":
                completed_cases += 1
            elif res.status == "NEEDS_CLARIFICATION":
                clarification_cases += 1
            else:
                failed_cases += 1
            if res.csv_row is not None and res.status != "FAILED":
                csv_rows.append(res.csv_row)
    else:
        if (
            effective_client is None
            and mode in ("llm", "llm_reasoning_only")
            and (cfg.nvidia_api_key.strip() or cfg.gemini_api_key.strip())
        ):
            effective_client = NVIDIANIMClient(settings=cfg, ledger=TokenUsageLedger())

        compiled_graph = build_full_agent_graph(
            registry=registry,
            llm_client=effective_client,
            settings=cfg,
            mode=mode,
            model=cfg.nvidia_main_model,
            prompt_version=prompt_version,
            traces_dir=traces_dir,
        )

        with use_case_package_cache():
            for idx, cid in enumerate(target_ids, start=1):
                res = run_case(
                    cid,
                    dataset_dir=cfg.dataset_dir,
                    cache_dir=cfg.cache_dir,
                    registry=registry,
                    llm_client=effective_client,
                    settings=cfg,
                    mode=mode,
                    model=cfg.nvidia_main_model,
                    vision_model=cfg.nvidia_vision_model,
                    prompt_version=prompt_version,
                    force_sync=False,
                    max_retries=max_retries,
                    max_tool_iterations=max_tool_iterations,
                    traces_dir=traces_dir,
                    compiled_graph=compiled_graph,
                )
                results.append(res)
                if res.status == "COMPLETED":
                    completed_cases += 1
                elif res.status == "NEEDS_CLARIFICATION":
                    clarification_cases += 1
                else:
                    failed_cases += 1

                if res.csv_row is not None and res.status != "FAILED":
                    csv_rows.append(res.csv_row)
                print(
                    f"[{dataset_split}:{mode}:{prompt_version} {idx}/{total_cases}] "
                    f"{cid} -> {res.status} ({res.duration_ms:.0f}ms, tokens={res.token_usage.get('total_tokens', 0)})",
                    file=sys.stderr,
                    flush=True,
                )

    # Always write output.csv (even if empty -> header only) so stale files never remain.
    write_output_csv(csv_rows, out_csv)

    ledger = merged_ledger if use_parallel_pool else getattr(effective_client, "ledger", None)
    if ledger is not None and hasattr(ledger, "get_summary") and mode != "deterministic":
        usage_summary = ledger.get_summary(request_count=len(target_ids)).model_dump(mode="json")
    else:
        usage_summary = {
            "total_calls": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_cached_input_tokens": 0,
            "total_reasoning_tokens": 0,
            "total_tokens": 0,
            "total_estimated_cost_usd": "0.000000",
            "request_count": len(target_ids),
        }

    usage_report_path = cfg.cache_dir / "token_usage_summary.json"
    usage_report_path.parent.mkdir(parents=True, exist_ok=True)
    usage_report_path.write_text(
        json.dumps(usage_summary, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "dataset_split": dataset_split,
        "mode": mode,
        "model_used": cfg.nvidia_main_model,
        "prompt_version": prompt_version,
        "total_cases": len(target_ids),
        "completed_cases": completed_cases,
        "clarification_cases": clarification_cases,
        "failed_cases": failed_cases,
        "output_csv_path": str(out_csv),
        "rows_written": len(csv_rows),
        "traces_dir": str(traces_dir or cfg.traces_dir),
        "token_usage_summary_path": str(usage_report_path),
        "token_usage": usage_summary,
        "sync_status": sync_report.get("status"),
        "duration_ms": duration_ms,
        "results": [r.model_dump(mode="json") for r in results],
    }
