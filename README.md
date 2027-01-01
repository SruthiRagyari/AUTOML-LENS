# AutoML-Lens

AutoML-Lens is a full-stack, multi-user automated machine learning web app built with **React + Vite**, **FastAPI**, and **SQLite / PostgreSQL (Alembic)**.

## Key Features
- **Private user accounts**: Sign up, sign in, sign out, profile, change password, delete account, and an admin overview page. Uses salted `scrypt` password hashing, `HttpOnly` session cookies, CSRF tokens, login attempt limits, and per-user data isolation on every API route.
- **Email (optional)**: Password reset and email verification features are shown only when server SMTP settings are configured.
- **Leak-resistant AutoML pipeline**: Splits holdout data first, refits feature engineering and preprocessing inside every CV fold (`FoldSafeFeaturePreprocessor`), excludes ID-like columns such as `CustomerID`, tunes with Optuna, and selects the winner using CV scores only (never the holdout split).
- **Results, predictions & reports**: 3-tab experiment page (**Results**, **Predict**, **Report**), responsive comparison and feature-importance charts, single and batch CSV predictions, downloadable model/metadata, and standalone HTML reports.
- **Background training queue**: Jobs track `queued`, `running`, `completed`, and `failed` states with progress updates and a retry button.
- **AI Assistant**: ChatGPT-style streaming chat saved per user in the database, with search, rename, delete, stop, regenerate, optional experiment context, and Google Gemini support (with optional Search grounding). Clearly flags fallback mode and returns an error if the configured live AI provider is unavailable.
- **Upload & safety limits**: 50 MB max dataset upload, per-user storage and daily usage quotas, security headers, safe error messages, and rate limiting.

## Latest Fold-Safe Evaluation Summary

All headline numbers below come strictly from the `_foldsafe` result files (old result files remain untouched on disk for audit history).

- **Multi-seed benchmarks** ([`benchmark_summary_foldsafe.json`](benchmarks/results/benchmark_summary_foldsafe.json), `N=3` seeds `[42, 123, 456]`, 3-fold CV, `n_trials=0`, both run as **classification** with `f1_weighted`):
  - `adult_census_income`: deterministic CV `0.8376 ± 0.0035` / Holdout `0.8148 ± 0.0181`; `llm_guided` CV `0.8371 ± 0.0059` / Holdout `0.8348 ± 0.0108`.
  - `winequality_red`: deterministic CV `0.6398 ± 0.0096` / Holdout `0.6872 ± 0.0064`; `llm_guided` CV `0.6379 ± 0.0093` / Holdout `0.6917 ± 0.0172`. (Do **not** compare against earlier archive regression RMSE runs on Wine Quality.)
- **Paired LLM vs fallback** ([`llm_vs_fallback_results_foldsafe.json`](docs/llm_vs_fallback_results_foldsafe.json), seeds `42, 43, 44`, real Google Gemini on all 6 Gemini runs):
  - **Gemini and fallback scores were identical in all 6 paired runs.** No consistent LLM accuracy gain is claimed.

See [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md), [`docs/FINAL_RESULTS.md`](docs/FINAL_RESULTS.md), and [`docs/LLM_EVALUATION.md`](docs/LLM_EVALUATION.md) for full tables.

## Local Setup

### Backend
```powershell
cd backend
copy .env.example .env
# Optional: set LLM_PROVIDER=gemini and GEMINI_API_KEY in backend/.env
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

### Frontend
```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`.

## Tests & Build
```powershell
python scripts/run_tests_keyless.py tests -q
cd frontend
npm run build
```

## Production Deployment Notes
See [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) and [`deploy/`](deploy/) for `systemd`, `nginx`, `env.production.example`, `deploy.sh`, `rollback.sh`, `backup.sh`, and `logrotate-automl-lens`. Never commit `.env` files, API keys, passwords, or tokens.
