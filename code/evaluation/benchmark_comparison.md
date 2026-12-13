# Sequential Model & Prompt Benchmark Comparison

- **Dataset Split**: `sample`
- **Selected `V_best` Prompt (from `A_v1..A_v4`)**: `v4`
- **Winning LLM Configuration (excluding Python-only `F`)**: `G1_flash_lite_v4` (`gemini-3.5-flash-lite`, `prompt=v4`, `mode=llm`)

## Experiment Matrix Results (Layer 1 + Layer 2 + Layer 3)

| Exp | Mode | Model | Prompt | Max Iters | Pass | Challenge Score | Exact Acc | Constraint Comp | Evidence | Tool Sel | Halluc Rate | Total Tokens | Cost (USD) | Avg Latency (s) | Success/1k Tok | Cost/Decision | Cost-Norm Perf | Efficiency Score |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `F` | `deterministic` | `deterministic-python-ortools` | `none` | default | 37/37 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0 | $0.000000 | 3.086 | 0.0000 | $0.000000 | 0.00 | 0.0000 |
| `G1_flash_lite_v4` | `llm` | `gemini-3.5-flash-lite` | `v4` | default | 36/37 | 0.9730 | 0.9730 | 0.9730 | 0.9730 | 1.0000 | 0.0000 | 867,797 | $0.079614 | 17.234 | 0.0415 | $0.002211 | 452.18 | 0.0404 |
| `G2_flash3_v3` | `llm` | `gemini-3-flash-preview` | `v3` | default | 23/37 | 0.6216 | 0.6216 | 0.6216 | 0.6216 | 1.0000 | 0.0000 | 670,268 | $0.075498 | 9.135 | 0.0343 | $0.003283 | 304.64 | 0.0213 |
| `G3_hydrogen_v2` | `llm` | `gemini-4-hydrogen` | `v2` | default | 4/37 | 0.1081 | 0.1081 | 0.1081 | 0.1081 | 1.0000 | 0.0000 | 594,917 | $0.118943 | 4.186 | 0.0067 | $0.029736 | 33.63 | 0.0007 |

## Winner Selection Policy & Efficiency Formulas

- **Baseline Exclusion**: Experiment `F` (`deterministic`) is evaluated strictly as the Python-only reference baseline and excluded from winning LLM selection.
- **LLM Ranking Priority**: `(challenge_score, constraint_compliance, exact_decision_accuracy, -avg_cost_per_request_usd, -total_tokens)`.
- **Raw & Normalized Metrics Reported Separately**: `challenge_score`, `total_constraint_violations`, `total_api_cost_usd`, `avg_latency_seconds`, `avg_tokens_per_successful_request`, `success_per_1k_tokens`, `cost_per_successful_decision`, `cost_normalized_challenge_performance`.
- **Proposed Internal Metric**: `efficiency_score = (accuracy * constraint_compliance) / token_cost_ratio`, where `token_cost_ratio = (total_tokens / max(total_requests, 1)) / 1000.0` (`0.0` when 0 LLM tokens are used).
