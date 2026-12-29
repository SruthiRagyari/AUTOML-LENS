"""Application configuration using pydantic-settings.

Configuration is anchored to the ``backend/`` directory instead of the current
working directory, so ``uvicorn`` behaves identically whether it is launched
from ``backend/`` or from the repository root.
"""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

# backend/  (this file lives at backend/app/core/config.py)
BACKEND_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = BACKEND_DIR / ".env"

# Load backend/.env explicitly (a missing file is not an error).
load_dotenv(ENV_FILE)


class Settings(BaseSettings):
    """Application settings loaded from environment variables / backend/.env."""

    model_config = SettingsConfigDict(env_file=str(ENV_FILE), extra="ignore")

    # App
    APP_NAME: str = "AutoML-Lens"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = "LLM-Powered Automated Machine Learning Framework"
    DEBUG: bool = True
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000
    CORS_ORIGINS: str = "http://localhost:5173,http://localhost:3000"

    # Database
    DATABASE_URL: str = "sqlite:///./automl_lens.db"

    # Storage
    STORAGE_PATH: str = "./storage"

    # Upload limits
    MAX_DATASET_SIZE_MB: int = 50

    # Admin authentication for mutating routes
    ADMIN_TOKEN: str = ""

    # Chat rate limits
    CHAT_RATE_LIMIT_PER_MINUTE: int = 10
    CHAT_DAILY_LIMIT_PER_VISITOR: int = 50
    CHAT_DAILY_CAP: int = 500
    PREDICT_RATE_LIMIT_PER_MINUTE: int = 30

    # Sessions & auth
    SESSION_COOKIE_NAME: str = "automl_session"
    CSRF_COOKIE_NAME: str = "automl_csrf"
    SESSION_EXPIRE_DAYS: int = 14
    LOGIN_MAX_ATTEMPTS: int = 10
    LOGIN_WINDOW_MINUTES: int = 15
    PUBLIC_BASE_URL: str = "http://127.0.0.1:5173"

    # Per-user default quotas
    USER_STORAGE_QUOTA_MB: int = 250
    USER_DAILY_TRAIN_LIMIT: int = 20
    USER_DAILY_CHAT_LIMIT: int = 100
    USER_DAILY_PREDICT_LIMIT: int = 500
    MAX_ACTIVE_JOBS_GLOBAL: int = 1

    # Optional initial admin bootstrap (env only - never commit secrets)
    INITIAL_ADMIN_EMAIL: str = ""
    INITIAL_ADMIN_PASSWORD: str = ""

    # SMTP email settings (required for real verification & password reset emails)
    SMTP_HOST: str = ""
    SMTP_PORT: int = 587
    SMTP_USER: str = ""
    SMTP_PASSWORD: str = ""
    SMTP_FROM: str = ""
    SMTP_USE_TLS: bool = True

    # LLM
    LLM_PROVIDER: str = "fallback"
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_SEARCH_GROUNDING: bool = True
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"
    OPENAI_MODEL: str = "gpt-4o-mini"

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def is_production(self) -> bool:
        return not self.DEBUG

    @property
    def max_dataset_size_bytes(self) -> int:
        return self.MAX_DATASET_SIZE_MB * 1024 * 1024

    @property
    def resolved_database_url(self) -> str:
        """Return DATABASE_URL with relative SQLite paths anchored to backend/."""
        url = (self.DATABASE_URL or "").strip()
        if not url.startswith("sqlite:///"):
            return url
        raw = url[len("sqlite:///"):]
        if not raw or raw == ":memory:":
            return url
        path = Path(raw)
        if not path.is_absolute():
            path = BACKEND_DIR / path
        return f"sqlite:///{path.as_posix()}"

    @property
    def storage_path(self) -> Path:
        """Root storage directory (relative values resolve inside backend/)."""
        p = Path(self.STORAGE_PATH)
        if not p.is_absolute():
            p = BACKEND_DIR / p
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def datasets_path(self) -> Path:
        p = self.storage_path / "datasets"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def models_path(self) -> Path:
        p = self.storage_path / "models"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def reports_path(self) -> Path:
        p = self.storage_path / "reports"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def predictions_path(self) -> Path:
        p = self.storage_path / "predictions"
        p.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()
