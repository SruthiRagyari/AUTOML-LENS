# AutoML-Lens: Registry-Constrained LLM Planning with Fold-Safe Cross-Validation

> **Status:** Draft — internal technical write-up. Unverified literature citations are explicitly marked below.

## Abstract
AutoML-Lens is a multi-user web platform for tabular machine learning that pairs declarative, registry-validated Large Language Model (LLM) pipeline planning with fold-safe scikit-learn execution. Every preprocessing and feature-engineering step is refitted inside each cross-validation fold, ID-like columns (such as `CustomerID`) are excluded before training and prediction, and model selection uses cross-validation scores only—never the holdout split. On fold-safe 3-seed benchmarks (`[42, 123, 456]`, `n_trials=0`, `f1_weighted`), mean CV scores were nearly identical between deterministic and Gemini-guided conditions (`adult_census_income`: 0.8376 vs 0.8371; `winequality_red` classification: 0.6398 vs 0.6379). In a separate paired LLM-vs-fallback API evaluation across 2 datasets and 3 seeds, **Google Gemini and deterministic fallback achieved identical scores in all 6 paired runs**. Accordingly, this paper claims **no consistent LLM accuracy gain**.

## 1. System Design
1. **Per-user workspace and isolation**: Account authentication uses salted `scrypt` password hashes, `HttpOnly` session cookies, CSRF tokens, login rate limits, and owner checks on datasets, experiments, models, predictions, reports, and chat conversations.
2. **Leak-resistant training path**: Data is split into train and holdout first. During CV and Optuna tuning, `FoldSafeFeaturePreprocessor` refits feature engineering and preprocessing strictly on each training fold. ID-like columns are detected and excluded.
3. **Declarative LLM planning**: Instead of executing arbitrary LLM-generated Python code, providers return JSON plans validated against fixed model and operation registries. If an external LLM provider fails during chat, the app surfaces an error instead of silently returning a rule-based answer.

## 2. Fold-Safe Benchmark Results (N=3 seeds, `n_trials=0`)
Source: [`benchmarks/results/benchmark_summary_foldsafe.json`](../benchmarks/results/benchmark_summary_foldsafe.json) (both datasets evaluated as **classification** with `f1_weighted`). Earlier archive regression RMSE runs on `winequality_red` are not comparable and are excluded here.

| Dataset | Condition | CV Mean ± Std | Holdout Mean ± Std |
|---|---|---:|---:|
| `adult_census_income` | `deterministic` | 0.8376 ± 0.0035 | 0.8148 ± 0.0181 |
| `adult_census_income` | `llm_model_only` | 0.8371 ± 0.0059 | 0.8348 ± 0.0108 |
| `adult_census_income` | `llm_guided` | 0.8371 ± 0.0059 | 0.8348 ± 0.0108 |
| `winequality_red` | `deterministic` | 0.6398 ± 0.0096 | 0.6872 ± 0.0064 |
| `winequality_red` | `llm_model_only` | 0.6379 ± 0.0093 | 0.6917 ± 0.0172 |
| `winequality_red` | `llm_guided` | 0.6379 ± 0.0093 | 0.6917 ± 0.0172 |

## 3. Paired LLM vs Fallback Evaluation (Seeds `42, 43, 44`)
Source: [`docs/llm_vs_fallback_results_foldsafe.json`](llm_vs_fallback_results_foldsafe.json). All 6 Gemini runs used real Google Gemini (`is_fallback: false`, `plan_is_fallback: false`). **Scores were identical between Gemini and deterministic fallback in all 6 paired runs.**

## 4. Limitations
- Small sample of datasets (2 benchmark datasets) and seeds (`N=3`); no inferential significance testing is reported.
- Benchmark runs used `n_trials=0` (selection only, not hyperparameter search).
- On both benchmark datasets, `llm_model_only` and `llm_guided` were identical because no extra feature operations were accepted.
- No consistent LLM accuracy gain was observed over deterministic baselines.

## 5. Note on Previously Drafted Claim Removed
An earlier draft attributed a "up to 40% of generated data science scripts suffer from execution errors or leakage" statistic to Shen et al. (2023) (*HuggingGPT*). That claim is unsupported and misattributed, so it has been **removed**.

## References (Verification Status)
1. Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). *Optuna: A next-generation hyperparameter optimization framework*. **[Unverified — check exact venue, pages, and bibliographic details against primary source before submission]**
2. Feurer, M., Klein, A., Eggensperger, K., Springenberg, J., Blum, M., & Hutter, F. (2015). *Efficient and robust automated machine learning*. **[Unverified — check exact venue, volume, and pages against primary source before submission]**
3. Lundberg, S. M., & Lee, S. I. (2017). *A unified approach to interpreting model predictions*. **[Unverified — check exact venue, volume, and pages against primary source before submission]**
4. Olson, R. S., Bartley, N., Urbanowicz, R. J., & Moore, J. H. (2016). *Evaluation of a tree-based pipeline optimization tool for automating data science*. **[Unverified — check exact venue and pages against primary source before submission]**
5. Shen, Y., Song, K., Tan, X., Li, D., Lu, W., & Zhuang, Y. (2023). *HuggingGPT: Solving AI tasks with ChatGPT and its friends in Hugging Face*. **[Unverified citation details — unrelated to the removed "40% script leakage" claim; keep only if cited accurately for tool orchestration]**
