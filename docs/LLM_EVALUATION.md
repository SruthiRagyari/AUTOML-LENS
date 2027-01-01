# LLM vs Fallback Empirical Evaluation (Fold-Safe)

> **Source file:** [`docs/llm_vs_fallback_results_foldsafe.json`](llm_vs_fallback_results_foldsafe.json)
> **Fold-safe preprocessing:** `true` (every CV fold refits feature engineering and preprocessing; ID columns such as `CustomerID` are excluded).
> **Gemini verification:** All 6 `gemini` runs were answered by real **Google Gemini** (`is_fallback: false`, `plan_is_fallback: false`, 0 fallbacks).

## Key Finding

**Gemini and deterministic fallback produced identical scores in all 6 paired runs** across both datasets (`classification` and `winequality-red`) and all 3 seeds (`42`, `43`, `44`). There is **no consistent LLM accuracy gain** in this evaluation.

Why they matched: the backend trains the same registry-validated `fast_demo` candidate set under the same random seed, and strict validation only executes safe, approved operations.

## Per-Seed Results

| Dataset | Seed | Requested | Analyze Provider | Plan Provider | Winner | CV F1 | Holdout F1 | Holdout ROC-AUC |
|---|---:|---|---|---|---|---:|---:|---:|
| `classification` | 42 | `fallback` | Fallback (Deterministic) | n/a | HistGradientBoosting | 0.9375 | 0.7984 | 0.8900 |
| `classification` | 43 | `fallback` | Fallback (Deterministic) | n/a | HistGradientBoosting | 0.8865 | 0.9164 | 0.9861 |
| `classification` | 44 | `fallback` | Fallback (Deterministic) | n/a | Random Forest | 0.9168 | 0.8992 | 0.9340 |
| `classification` | 42 | `gemini` | Google Gemini | Google Gemini | HistGradientBoosting | 0.9375 | 0.7984 | 0.8900 |
| `classification` | 43 | `gemini` | Google Gemini | Google Gemini | HistGradientBoosting | 0.8865 | 0.9164 | 0.9861 |
| `classification` | 44 | `gemini` | Google Gemini | Google Gemini | Random Forest | 0.9168 | 0.8992 | 0.9340 |
| `winequality-red` | 42 | `fallback` | Fallback (Deterministic) | n/a | HistGradientBoosting | 0.6417 | 0.6619 | 0.8145 |
| `winequality-red` | 43 | `fallback` | Fallback (Deterministic) | n/a | Random Forest | 0.6366 | 0.6679 | 0.8708 |
| `winequality-red` | 44 | `fallback` | Fallback (Deterministic) | n/a | HistGradientBoosting | 0.6366 | 0.6871 | 0.8536 |
| `winequality-red` | 42 | `gemini` | Google Gemini | Google Gemini | HistGradientBoosting | 0.6417 | 0.6619 | 0.8145 |
| `winequality-red` | 43 | `gemini` | Google Gemini | Google Gemini | Random Forest | 0.6366 | 0.6679 | 0.8708 |
| `winequality-red` | 44 | `gemini` | Google Gemini | Google Gemini | HistGradientBoosting | 0.6366 | 0.6871 | 0.8536 |

## Provenance Note

Earlier non-fold-safe results remain untouched in `docs/llm_vs_fallback_results.json` for historical reference only. Current documentation uses only the `_foldsafe` result files.
