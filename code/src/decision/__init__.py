"""Deterministic OR-Tools allocation optimizer, 6-gate validator, repair, and CSV formatter."""

from src.decision.optimizer import (
    cents_to_decimal,
    is_variant_fundable,
    optimize_campaign_allocation,
    resolve_fixed_option_scope_id,
    to_cents,
)
from src.decision.output_formatter import (
    OUTPUT_CSV_COLUMNS,
    format_challenge_row,
    to_compact_json,
    write_output_csv,
)
from src.decision.repair import repair_allocation, repair_invalid_decision
from src.decision.validator import (
    DecisionValidator,
    compute_allocation_objective_value,
    extract_forbidden_temporal_source_ids,
    validate_decision_constraints,
)

__all__ = [
    "DecisionValidator",
    "OUTPUT_CSV_COLUMNS",
    "cents_to_decimal",
    "compute_allocation_objective_value",
    "extract_forbidden_temporal_source_ids",
    "format_challenge_row",
    "is_variant_fundable",
    "optimize_campaign_allocation",
    "repair_allocation",
    "repair_invalid_decision",
    "resolve_fixed_option_scope_id",
    "to_cents",
    "to_compact_json",
    "validate_decision_constraints",
    "write_output_csv",
]
