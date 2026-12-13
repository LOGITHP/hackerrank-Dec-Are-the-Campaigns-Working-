"""Category 1: Request & Campaign Brief tools (8 tools)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator

from data_foundation.normalizer import is_valid_iso_date, normalize_matching_text
from data_foundation.question_extractor import extract_question_instructions
from data_foundation.schema_validator import (
    VALID_OBJECTIVES,
    VALID_OPERATORS,
    validate_request_row,
)
from src.analytics.financial_calculator import _resolve_test_result_deadline
from src.data.canonical_models import MarketingRequest
from src.tools.tool_registry import (
    CaseToolInput,
    ToolOutputBase,
    dedupe_source_ids,
    load_case_package,
    open_repository,
    registered_tool,
)


class ValidateRequestInput(BaseModel):
    case_id: str | None = None
    request_row: dict[str, Any] | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None

    @model_validator(mode="after")
    def _require_case_or_row(self) -> ValidateRequestInput:
        if (not self.case_id or not self.case_id.strip()) and not self.request_row:
            raise ValueError("Either 'case_id' or 'request_row' must be provided.")
        return self


class ValidateRequestOutput(ToolOutputBase):
    valid: bool
    case_id: str | None = None
    errors: list[str] = Field(default_factory=list)
    request: dict[str, Any] | None = None


class ParseRequestInput(BaseModel):
    case_id: str | None = None
    raw_request: dict[str, Any] | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None

    @model_validator(mode="after")
    def _require_case_or_raw(self) -> ParseRequestInput:
        if (not self.case_id or not self.case_id.strip()) and not self.raw_request:
            raise ValueError("Either 'case_id' or 'raw_request' must be provided.")
        return self


class ParseRequestOutput(ToolOutputBase):
    request: dict[str, Any]


class LoadCampaignBriefInput(BaseModel):
    campaign_id: str | None = None
    case_id: str | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None

    @model_validator(mode="after")
    def _require_campaign_or_case(self) -> LoadCampaignBriefInput:
        if (not self.campaign_id or not self.campaign_id.strip()) and (
            not self.case_id or not self.case_id.strip()
        ):
            raise ValueError("Either 'campaign_id' or 'case_id' must be provided.")
        return self


class LoadCampaignBriefOutput(ToolOutputBase):
    brief: dict[str, Any]


class ExtractQuestionRulesOutput(ToolOutputBase):
    case_id: str
    instructions: dict[str, Any]
    audit_events: list[dict[str, Any]] = Field(default_factory=list)


class ExtractCampaignObjectiveOutput(ToolOutputBase):
    case_id: str
    campaign_id: str
    objective: str
    success_event: str
    min_confirmed_outcomes_required: int | None = None
    is_reservation_alternative_mode: bool = False
    primary_metric_text: str
    qualifying_outcome_text: str


class ExtractMetricRequirementsOutput(ToolOutputBase):
    case_id: str
    objective: str
    success_event: str
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: str
    per_market_secondary_cap_pct: str | None = None
    min_confirmed_outcomes_required: int | None = None


class ExtractFinancialFormulaOutput(ToolOutputBase):
    case_id: str
    budget_usd: str
    objective: str
    outcome_value_usd: str | None = None
    incentive_cost_usd: str | None = None
    per_ad_unit_value_usd: dict[str, str] = Field(default_factory=dict)
    signed_contribution_per_order_usd: dict[str, str] = Field(default_factory=dict)
    signed_terms_effective_on: str | None = None
    shared_ad_cap: dict[str, Any] | None = None
    fixed_booking_options: list[dict[str, Any]] = Field(default_factory=list)
    is_reservation_alternative_mode: bool = False
    reservation_rounding_rule: str | None = None
    estimated_test_cost_usd: str | None = None
    test_media_per_arm_usd: str | None = None
    test_setup_fee_usd: str | None = None


class ExtractTimingRulesOutput(ToolOutputBase):
    case_id: str
    campaign_id: str
    as_of: str
    decision_deadline: str
    result_deadline: str
    decision_deadline_text: str
    signed_terms_effective_on: str | None = None
    test_slot_specs: list[dict[str, Any]] = Field(default_factory=list)


@registered_tool(
    name="validate_request",
    category="request",
    description="Validate a marketing request row or canonical case_id against schema, date, and enum contracts.",
    input_schema=ValidateRequestInput,
    output_schema=ValidateRequestOutput,
)
def validate_request(params: ValidateRequestInput) -> ValidateRequestOutput:
    errors: list[str] = []
    cid = params.case_id.strip() if params.case_id else None
    req_dict: dict[str, Any] | None = None

    if params.request_row is not None:
        cid = str(params.request_row.get("case_id") or cid or "").strip() or None
        try:
            row_strs = {
                str(k): ("" if v is None else str(v)) for k, v in params.request_row.items()
            }
            validate_request_row(row_strs, "marketing_requests.csv")
            req_dict = MarketingRequest.model_validate(params.request_row).model_dump(mode="json")
        except Exception as exc:
            errors.append(str(exc))
    else:
        assert cid is not None
        with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
            req = repo.get_request(cid)
        req_dict = req.model_dump(mode="json")
        if not is_valid_iso_date(req.as_of) or not is_valid_iso_date(req.decision_deadline):
            errors.append(f"Invalid ISO date for {cid}")
        if req.decision_deadline < req.as_of:
            errors.append(f"decision_deadline ({req.decision_deadline}) < as_of ({req.as_of})")
        if req.objective not in VALID_OBJECTIVES:
            errors.append(f"Invalid objective {req.objective!r}")
        if req.secondary_operator not in VALID_OPERATORS:
            errors.append(f"Invalid secondary_operator {req.secondary_operator!r}")
        if req.budget_usd < 0 or req.secondary_limit_pct < 0:
            errors.append("Negative budget_usd or secondary_limit_pct")

    return ValidateRequestOutput(
        valid=len(errors) == 0,
        case_id=cid,
        errors=errors,
        request=req_dict,
        source_ids=dedupe_source_ids(cid),
    )


@registered_tool(
    name="parse_request",
    category="request",
    description="Parse and normalize a marketing request preserving raw_question and norm_question.",
    input_schema=ParseRequestInput,
    output_schema=ParseRequestOutput,
)
def parse_request(params: ParseRequestInput) -> ParseRequestOutput:
    if params.raw_request is not None:
        raw_payload = dict(params.raw_request)
        if "raw_question" not in raw_payload and "question" in raw_payload:
            raw_payload["raw_question"] = raw_payload["question"]
        if "norm_question" not in raw_payload and "raw_question" in raw_payload:
            raw_payload["norm_question"] = normalize_matching_text(str(raw_payload["raw_question"])) or ""
        req = MarketingRequest.model_validate(raw_payload)
    else:
        assert params.case_id is not None
        with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
            req = repo.get_request(params.case_id)
    return ParseRequestOutput(
        request=req.model_dump(mode="json"),
        source_ids=dedupe_source_ids(req.case_id, req.campaign_id),
    )


@registered_tool(
    name="load_campaign_brief",
    category="request",
    description="Load parsed campaign brief Markdown metadata by campaign_id or case_id.",
    input_schema=LoadCampaignBriefInput,
    output_schema=LoadCampaignBriefOutput,
)
def load_campaign_brief(params: LoadCampaignBriefInput) -> LoadCampaignBriefOutput:
    with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
        cid = params.case_id.strip() if params.case_id else None
        camp_id = params.campaign_id.strip() if params.campaign_id else None
        if not camp_id and cid:
            req = repo.get_request(cid)
            camp_id = req.campaign_id
        assert camp_id is not None
        brief = repo.get_campaign_brief(camp_id)
    return LoadCampaignBriefOutput(
        brief=brief.model_dump(mode="json"),
        source_ids=dedupe_source_ids(cid, brief.campaign_id, brief.brief_file),
    )


@registered_tool(
    name="extract_question_rules",
    category="request",
    description="Extract structured QuestionInstructions, test slots, shared caps, and fixed options for a case.",
    input_schema=CaseToolInput,
    output_schema=ExtractQuestionRulesOutput,
)
def extract_question_rules(params: CaseToolInput) -> ExtractQuestionRulesOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    active_limits = [d.active_ad_limit for d in pkg.deliveries if d.active_ad_limit is not None]
    instructions, audits = extract_question_instructions(
        raw_question=pkg.request.raw_question,
        norm_question=pkg.request.norm_question,
        as_of=pkg.request.as_of,
        decision_deadline=pkg.request.decision_deadline,
        active_limits=active_limits,
    )
    return ExtractQuestionRulesOutput(
        case_id=pkg.case_id,
        instructions=instructions.model_dump(mode="json"),
        audit_events=[a.model_dump(mode="json") for a in audits],
        source_ids=dedupe_source_ids(
            pkg.case_id,
            [lim.limit_id for lim in active_limits],
            instructions.referenced_delivery_ids,
            instructions.referenced_ad_ids,
        ),
        warnings=list(instructions.extraction_warnings),
    )


@registered_tool(
    name="extract_campaign_objective",
    category="request",
    description="Extract the primary campaign objective, qualifying outcome event, and brief metric text.",
    input_schema=CaseToolInput,
    output_schema=ExtractCampaignObjectiveOutput,
)
def extract_campaign_objective(params: CaseToolInput) -> ExtractCampaignObjectiveOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    return ExtractCampaignObjectiveOutput(
        case_id=pkg.case_id,
        campaign_id=pkg.request.campaign_id,
        objective=pkg.request.objective,
        success_event=pkg.request.success_event,
        min_confirmed_outcomes_required=pkg.instructions.min_confirmed_outcomes_required,
        is_reservation_alternative_mode=pkg.instructions.is_reservation_alternative_mode,
        primary_metric_text=pkg.campaign_brief.primary_metric_text,
        qualifying_outcome_text=pkg.campaign_brief.qualifying_outcome_text,
        source_ids=dedupe_source_ids(pkg.case_id, pkg.request.campaign_id),
    )


@registered_tool(
    name="extract_metric_requirements",
    category="request",
    description="Extract primary event, secondary guardrail metric, operator, limit, and per-market caps.",
    input_schema=CaseToolInput,
    output_schema=ExtractMetricRequirementsOutput,
)
def extract_metric_requirements(params: CaseToolInput) -> ExtractMetricRequirementsOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    per_mkt = pkg.instructions.per_market_secondary_cap_pct
    return ExtractMetricRequirementsOutput(
        case_id=pkg.case_id,
        objective=pkg.request.objective,
        success_event=pkg.request.success_event,
        secondary_metric=pkg.request.secondary_metric,
        secondary_operator=pkg.request.secondary_operator,
        secondary_limit_pct=str(pkg.request.secondary_limit_pct),
        per_market_secondary_cap_pct=str(per_mkt) if per_mkt is not None else None,
        min_confirmed_outcomes_required=pkg.instructions.min_confirmed_outcomes_required,
        source_ids=dedupe_source_ids(pkg.case_id, pkg.request.campaign_id),
    )


@registered_tool(
    name="extract_financial_formula",
    category="request",
    description="Extract budget, unit values, signed contributions, shared caps, and fixed booking terms.",
    input_schema=CaseToolInput,
    output_schema=ExtractFinancialFormulaOutput,
)
def extract_financial_formula(params: CaseToolInput) -> ExtractFinancialFormulaOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    instr = pkg.instructions
    active_limit_ids = [
        d.active_ad_limit.limit_id for d in pkg.deliveries if d.active_ad_limit is not None
    ]
    return ExtractFinancialFormulaOutput(
        case_id=pkg.case_id,
        budget_usd=str(pkg.request.budget_usd),
        objective=pkg.request.objective,
        outcome_value_usd=str(pkg.request.outcome_value_usd)
        if pkg.request.outcome_value_usd is not None
        else None,
        incentive_cost_usd=str(pkg.request.incentive_cost_usd)
        if pkg.request.incentive_cost_usd is not None
        else None,
        per_ad_unit_value_usd={k: str(v) for k, v in instr.per_ad_unit_value_usd.items()},
        signed_contribution_per_order_usd={
            k: str(v) for k, v in instr.signed_contribution_per_order_usd.items()
        },
        signed_terms_effective_on=instr.signed_terms_effective_on,
        shared_ad_cap=instr.shared_ad_cap.model_dump(mode="json") if instr.shared_ad_cap else None,
        fixed_booking_options=[o.model_dump(mode="json") for o in instr.fixed_booking_options],
        is_reservation_alternative_mode=instr.is_reservation_alternative_mode,
        reservation_rounding_rule=instr.reservation_rounding_rule,
        estimated_test_cost_usd=str(instr.estimated_test_cost_usd)
        if instr.estimated_test_cost_usd is not None
        else None,
        test_media_per_arm_usd=str(instr.test_media_per_arm_usd)
        if instr.test_media_per_arm_usd is not None
        else None,
        test_setup_fee_usd=str(instr.test_setup_fee_usd)
        if instr.test_setup_fee_usd is not None
        else None,
        source_ids=dedupe_source_ids(pkg.case_id, active_limit_ids),
    )


@registered_tool(
    name="extract_timing_rules",
    category="request",
    description="Extract as_of cutoff, decision_deadline, test result deadline, and test slot timelines.",
    input_schema=CaseToolInput,
    output_schema=ExtractTimingRulesOutput,
)
def extract_timing_rules(params: CaseToolInput) -> ExtractTimingRulesOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    result_deadline = _resolve_test_result_deadline(pkg.request)
    slot_ids = [s.source_limit_id for s in pkg.instructions.test_slot_specs]
    return ExtractTimingRulesOutput(
        case_id=pkg.case_id,
        campaign_id=pkg.request.campaign_id,
        as_of=pkg.request.as_of,
        decision_deadline=pkg.request.decision_deadline,
        result_deadline=result_deadline,
        decision_deadline_text=pkg.campaign_brief.decision_deadline_text,
        signed_terms_effective_on=pkg.instructions.signed_terms_effective_on,
        test_slot_specs=[s.model_dump(mode="json") for s in pkg.instructions.test_slot_specs],
        source_ids=dedupe_source_ids(pkg.case_id, pkg.request.campaign_id, slot_ids),
    )
