# AutoML-Lens: Final Fold-Safe Evaluation Results

All numbers in this document come directly from the `_foldsafe` result files:
- [`benchmarks/results/benchmark_results_foldsafe.json`](../benchmarks/results/benchmark_results_foldsafe.json)
- [`benchmarks/results/benchmark_summary_foldsafe.json`](../benchmarks/results/benchmark_summary_foldsafe.json)
- [`docs/llm_vs_fallback_results_foldsafe.json`](llm_vs_fallback_results_foldsafe.json)

Earlier result files are kept untouched on disk for audit history but are **not** used here because they predated the fold-safe CV fix in `benchmarker.py` and `/train`.

---

## 1. Multi-Seed Benchmarks (N=3 seeds: `42, 123, 456`; 3-fold CV; `n_trials=0`)

Both datasets ran as **classification** using `f1_weighted` (higher is better). Do **not** compare the new `winequality_red` classification F1 scores to earlier archive regression RMSE runs.

| Dataset | Condition | CV Mean ± Std | Holdout Mean ± Std | Holdout [Min, Max] |
|---|---|---:|---:|---:|
| `adult_census_income` | `deterministic` | 0.8376 ± 0.0035 | 0.8148 ± 0.0181 | [0.7937, 0.8379] |
| `adult_census_income` | `llm_model_only` | 0.8371 ± 0.0059 | 0.8348 ± 0.0108 | [0.8196, 0.8439] |
| `adult_census_income` | `llm_guided` | 0.8371 ± 0.0059 | 0.8348 ± 0.0108 | [0.8196, 0.8439] |
| `winequality_red` | `deterministic` | 0.6398 ± 0.0096 | 0.6872 ± 0.0064 | [0.6808, 0.6959] |
| `winequality_red` | `llm_model_only` | 0.6379 ± 0.0093 | 0.6917 ± 0.0172 | [0.6751, 0.7154] |
| `winequality_red` | `llm_guided` | 0.6379 ± 0.0093 | 0.6917 ± 0.0172 | [0.6751, 0.7154] |

- CV deltas (`llm_guided` minus `deterministic`): `-0.0005` on `adult_census_income`, `-0.0019` on `winequality_red`.
- `llm_model_only` and `llm_guided` matched exactly because no additional feature operations were accepted on either dataset.
- All 6 LLM benchmark runs used real **Google Gemini** (`fallback_runs: 0`).

---

## 2. Paired LLM vs Fallback End-to-End Evaluation (Seeds `42, 43, 44`)

**Gemini and fallback scores were identical in all 6 paired runs.** No consistent LLM accuracy gain is claimed.

| Dataset | Seed | Winner | CV F1 | Holdout F1 | Holdout ROC-AUC | Gemini == Fallback? |
|---|---:|---|---:|---:|---:|---|
| `classification` | 42 | HistGradientBoosting | 0.9375 | 0.7984 | 0.8900 | Yes (identical) |
| `classification` | 43 | HistGradientBoosting | 0.8865 | 0.9164 | 0.9861 | Yes (identical) |
| `classification` | 44 | Random Forest | 0.9168 | 0.8992 | 0.9340 | Yes (identical) |
| `winequality-red` | 42 | HistGradientBoosting | 0.6417 | 0.6619 | 0.8145 | Yes (identical) |
| `winequality-red` | 43 | Random Forest | 0.6366 | 0.6679 | 0.8708 | Yes (identical) |
| `winequality-red` | 44 | HistGradientBoosting | 0.6366 | 0.6871 | 0.8536 | Yes (identical) |
