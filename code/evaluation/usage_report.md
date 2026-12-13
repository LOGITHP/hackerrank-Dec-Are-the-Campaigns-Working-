# Token Usage and Cost Analysis

## Run Summary

- **Providers**: Google Gemini API, NVIDIA NIM
- **Models Used**: `gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`, `nvidia/nemotron-ocr-v2`, `nvidia/parakeet-tdt-0.6b-v3`
- **Requests in Run**: 500
- **Total Model Calls**: 871
- **Input (Prompt) Tokens**: 2,845,655
- **Output (Completion) Tokens**: 185,598
- **Cached Input Tokens**: 416,578
- **Reasoning Tokens**: 0
- **Total Tokens**: 3,031,253
- **Average Tokens per Request**: 6,062.51 (input=5,691.31, output=371.20)
- **Estimated Total Cost (USD)**: $0.269119
- **Estimated Cost per Request (USD)**: $0.000538

## Per-Model Breakdown

| Provider | Model | Calls | Input Tokens | Output Tokens | Cached Input | Reasoning | Total Tokens | Estimated Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Google Gemini API | `gemini-3.1-flash-lite` | 402 | 1,166,150 | 148,684 | 0 | 0 | 1,314,834 | $0.132073 |
| Google Gemini API | `gemini-3.5-flash-lite` | 422 | 1,679,505 | 36,914 | 416,578 | 0 | 1,716,419 | $0.137046 |
| NVIDIA NIM | `nvidia/nemotron-ocr-v2` | 46 | 0 | 0 | 0 | 0 | 0 | $0.000000 |
| NVIDIA NIM | `nvidia/parakeet-tdt-0.6b-v3` | 1 | 0 | 0 | 0 | 0 | 0 | $0.000000 |
| **TOTAL** | **All Models** | **871** | **2,845,655** | **185,598** | **416,578** | **0** | **3,031,253** | **$0.269119** |

## Pricing Reference (USD per 1M Tokens)

| Model | Input / 1M | Output / 1M |
| --- | ---: | ---: |
| `gemini-3.1-flash-lite` | $0.08 | $0.30 |
| `gemini-3.5-flash-lite` | $0.08 | $0.30 |
| `nvidia/nemotron-ocr-v2` | $0.10 | $0.10 |
| `nvidia/parakeet-tdt-0.6b-v3` | $0.10 | $0.10 |
