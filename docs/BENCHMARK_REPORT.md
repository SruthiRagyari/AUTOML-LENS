# AutoML-Lens Empirical Research Benchmark Report (Fold-Safe)

> **Generated from:** [`benchmarks/results/benchmark_summary_foldsafe.json`](../benchmarks/results/benchmark_summary_foldsafe.json) and [`benchmarks/results/benchmark_results_foldsafe.json`](../benchmarks/results/benchmark_results_foldsafe.json)
> **Run Timestamp:** `2027-01-01 17:00:30` | **Git Revision:** `c0fb2bc`
> **Protocol:** Feature engineering and preprocessing are refitted inside every CV fold (`FeatureSpec` + `FoldSafeFeaturePreprocessor`). Holdout is evaluated once after CV-only selection.
> **Statistical Scope:** Descriptive multi-seed comparison only (N=3 seeds per condition, `n_trials=0`). No inferential p-values or consistent LLM accuracy gain claimed.

---

## 1. Executive Summary

- All 18 benchmark runs used strict fold-safe cross-validation across seeds `[42, 123, 456]` with 3 folds.
- Both LLM datasets (`adult_census_income` and `winequality_red`) used real **Google Gemini** (`is_fallback: false`, 0 fallback runs).
- **Important note on Wine Quality:** Earlier archive files (`benchmark_summary.json`, kept untouched for provenance) ran `winequality_red` as **regression** (RMSE). The current fold-safe benchmark script runs `winequality_red` as **classification** (`f1_weighted`). Do **not** compare old RMSE numbers against the new `f1_weighted` scores.
- **Honest conclusion:** On CV scores, the deterministic baseline was slightly higher on both datasets (`-0.0005` on Adult Census, `-0.0019` on Wine Quality). On holdout with only 3 seeds, `llm_guided` and `llm_model_only` were identical (no accepted extra feature operations) and differences sit alongside wide seed-to-seed variation. No consistent LLM accuracy gain is claimed.

---

## 2. Dataset: `adult_census_income` (classification)

- **Primary Metric:** `f1_weighted` (maximize)
- **Samples:** 1000 (800 train / 200 holdout)
- **Dataset SHA256 (prefix):** `5b00264637dbfec3`

### Multi-Seed Aggregate Results

| Condition | Seeds | CV Mean ± Std | Holdout Mean ± Std | Holdout [Min, Max] | Mean Runtime |
|---|---:|---:|---:|---:|---:|
| `deterministic` | 3 | 0.8376 ± 0.0035 | **0.8148 ± 0.0181** | [0.7937, 0.8379] | 52.12s |
| `llm_model_only` | 3 | 0.8371 ± 0.0059 | **0.8348 ± 0.0108** | [0.8196, 0.8439] | 45.49s |
| `llm_guided` | 3 | 0.8371 ± 0.0059 | **0.8348 ± 0.0108** | [0.8196, 0.8439] | 44.38s |

### Per-Seed Records

| Seed | Condition | CV Score | Holdout Score | Winning Pipeline | Runtime | Provider |
|---:|---|---:|---:|---|---:|---|
| 42 | `deterministic` | 0.8423 | 0.7937 | `ensemble_soft_voting` | 57.39s | Fallback (Deterministic) |
| 42 | `llm_model_only` | 0.8442 | 0.8196 | `ensemble_soft_voting` | 40.68s | Google Gemini |
| 42 | `llm_guided` | 0.8442 | 0.8196 | `ensemble_soft_voting` | 43.33s | Google Gemini |
| 123 | `deterministic` | 0.8363 | 0.8379 | `ensemble_stacking` | 47.81s | Fallback (Deterministic) |
| 123 | `llm_model_only` | 0.8374 | 0.8439 | `ensemble_soft_voting` | 47.48s | Google Gemini |
| 123 | `llm_guided` | 0.8374 | 0.8439 | `ensemble_soft_voting` | 46.63s | Google Gemini |
| 456 | `deterministic` | 0.8342 | 0.8127 | `ensemble_soft_voting` | 51.16s | Fallback (Deterministic) |
| 456 | `llm_model_only` | 0.8298 | 0.8408 | `ensemble_stacking` | 48.31s | Google Gemini |
| 456 | `llm_guided` | 0.8298 | 0.8408 | `ensemble_stacking` | 43.19s | Google Gemini |

---

## 3. Dataset: `winequality_red` (classification)

- **Primary Metric:** `f1_weighted` (maximize)
- **Samples:** 1000 (800 train / 200 holdout)
- **Dataset SHA256 (prefix):** `4a402cf041b025d4`

### Multi-Seed Aggregate Results

| Condition | Seeds | CV Mean ± Std | Holdout Mean ± Std | Holdout [Min, Max] | Mean Runtime |
|---|---:|---:|---:|---:|---:|
| `deterministic` | 3 | 0.6398 ± 0.0096 | **0.6872 ± 0.0064** | [0.6808, 0.6959] | 128.43s |
| `llm_model_only` | 3 | 0.6379 ± 0.0093 | **0.6917 ± 0.0172** | [0.6751, 0.7154] | 114.28s |
| `llm_guided` | 3 | 0.6379 ± 0.0093 | **0.6917 ± 0.0172** | [0.6751, 0.7154] | 122.05s |

### Per-Seed Records

| Seed | Condition | CV Score | Holdout Score | Winning Pipeline | Runtime | Provider |
|---:|---|---:|---:|---|---:|---|
| 42 | `deterministic` | 0.6265 | 0.6959 | `ensemble_stacking` | 104.02s | Fallback (Deterministic) |
| 42 | `llm_model_only` | 0.6248 | 0.7154 | `gradient_boosting_clf` | 74.29s | Google Gemini |
| 42 | `llm_guided` | 0.6248 | 0.7154 | `gradient_boosting_clf` | 101.62s | Google Gemini |
| 123 | `deterministic` | 0.6440 | 0.6847 | `gradient_boosting_clf` | 138.45s | Fallback (Deterministic) |
| 123 | `llm_model_only` | 0.6440 | 0.6847 | `gradient_boosting_clf` | 102.34s | Google Gemini |
| 123 | `llm_guided` | 0.6440 | 0.6847 | `gradient_boosting_clf` | 100.47s | Google Gemini |
| 456 | `deterministic` | 0.6489 | 0.6808 | `ensemble_stacking` | 142.83s | Fallback (Deterministic) |
| 456 | `llm_model_only` | 0.6451 | 0.6751 | `ensemble_stacking` | 166.20s | Google Gemini |
| 456 | `llm_guided` | 0.6451 | 0.6751 | `ensemble_stacking` | 164.06s | Google Gemini |
