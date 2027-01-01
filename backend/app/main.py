"""AutoML-Lens FastAPI Application Entry Point."""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.orm import Session

from app.api.auth import router as auth_router
from app.api.chat import router as chat_router
from app.api.datasets import router as datasets_router
from app.api.experiments import router as experiments_router
from app.core.auth import hash_password, normalize_email, require_user
from app.core.config import settings
from app.core.database import Experiment, Prediction, Report, User, get_db, get_session_factory, init_db
from app.core.job_queue import start_worker, stop_worker
from app.llm.manager import LLMManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

llm_manager: LLMManager = None


def _bootstrap_initial_admin() -> None:
    email = normalize_email(settings.INITIAL_ADMIN_EMAIL)
    password = settings.INITIAL_ADMIN_PASSWORD or ""
    if not email or len(password) < 8:
        return
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        exists = db.query(User).filter(User.email == email).first()
        if not exists:
            db.add(User(
                email=email,
                password_hash=hash_password(password),
                display_name="Admin",
                is_admin=True,
                is_active=True,
                email_verified=True,
            ))
            db.commit()
            logger.info("Initial admin account created for configured email.")
    except Exception as exc:
        logger.warning("Could not bootstrap initial admin: %s", type(exc).__name__)
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global llm_manager
    logger.info("Starting AutoML-Lens...")
    init_db()
    _bootstrap_initial_admin()
    logger.info("Database initialized.")

    llm_config = {
        "LLM_PROVIDER": settings.LLM_PROVIDER,
        "GEMINI_API_KEY": settings.GEMINI_API_KEY,
        "GEMINI_MODEL": settings.GEMINI_MODEL,
        "GEMINI_SEARCH_GROUNDING": settings.GEMINI_SEARCH_GROUNDING,
        "OPENAI_API_KEY": settings.OPENAI_API_KEY,
        "OPENAI_BASE_URL": settings.OPENAI_BASE_URL,
        "OPENAI_MODEL": settings.OPENAI_MODEL,
    }
    llm_manager = LLMManager(llm_config)
    provider_info = llm_manager.get_provider_info()
    logger.info("LLM Provider: %s (available: %s)", provider_info["name"], provider_info["available"])

    settings.datasets_path
    settings.models_path
    settings.reports_path
    settings.predictions_path

    start_worker()
    logger.info("AutoML-Lens ready!")
    yield
    stop_worker()
    logger.info("AutoML-Lens shutting down.")


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.APP_NAME,
        description=settings.APP_DESCRIPTION,
        version=settings.APP_VERSION,
        lifespan=lifespan,
    )

    # Security headers middleware
    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        if settings.is_production:
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
        return response

    # Safe global exception handler (never leak stack traces or internal paths)
    @app.exception_handler(Exception)
    async def safe_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Something went wrong. Please try again."},
        )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-CSRF-Token", "X-Admin-Token"],
    )

    app.include_router(auth_router, prefix="/api")
    app.include_router(datasets_router, prefix="/api/datasets", tags=["Datasets"])
    app.include_router(experiments_router, prefix="/api/experiments", tags=["Experiments"])
    app.include_router(chat_router, prefix="/api", tags=["Chat"])

    @app.get("/api/health", tags=["Health"])
    async def health():
        provider_info = (
            llm_manager.get_provider_info()
            if llm_manager
            else {"name": "Not initialized", "available": False}
        )
        return {
            "status": "healthy",
            "version": settings.APP_VERSION,
            "llm_provider": provider_info["name"],
            "llm_available": provider_info["available"],
            "auth_enabled": True,
        }

    # Authenticated per-user report download (replaces public StaticFiles mount)
    @app.get("/api/reports/{filename}", tags=["Reports"])
    async def download_report_file(
        filename: str,
        user: User = Depends(require_user),
        db: Session = Depends(get_db),
    ):
        safe_name = Path(filename).name
        if safe_name != filename or ".." in filename:
            raise HTTPException(400, "Invalid filename.")
        reps = db.query(Report).filter(Report.owner_id == user.id).all()
        matched = any(r.file_path and Path(r.file_path).name == safe_name for r in reps)
        if not matched:
            exps = db.query(Experiment).filter(Experiment.owner_id == user.id).all()
            matched = any(e.report_path and Path(e.report_path).name == safe_name for e in exps)
        if not matched:
            raise HTTPException(404, "Report not found.")
        target = (settings.reports_path / safe_name).resolve()
        try:
            target.relative_to(settings.reports_path.resolve())
        except ValueError:
            raise HTTPException(400, "Invalid filename.")
        if not target.exists():
            raise HTTPException(404, "Report not found.")
        return FileResponse(str(target), media_type="text/html", filename=safe_name)

    # Authenticated per-user prediction CSV download (replaces public StaticFiles mount)
    @app.get("/api/predictions/{filename}", tags=["Predictions"])
    async def download_prediction_file(
        filename: str,
        user: User = Depends(require_user),
        db: Session = Depends(get_db),
    ):
        safe_name = Path(filename).name
        if safe_name != filename or ".." in filename:
            raise HTTPException(400, "Invalid filename.")
        preds = db.query(Prediction).filter(Prediction.owner_id == user.id).all()
        allowed = False
        for pred in preds:
            if pred.batch_file_path and Path(pred.batch_file_path).name == safe_name:
                allowed = True
                break
            if pred.result_json:
                try:
                    import json as _json
                    payload = _json.loads(pred.result_json)
                    for key in ("output_file", "file_path", "download_url", "csv_path"):
                        val = payload.get(key) if isinstance(payload, dict) else None
                        if isinstance(val, str) and Path(val).name == safe_name:
                            allowed = True
                            break
                    if allowed:
                        break
                except Exception:
                    pass
        if not allowed:
            raise HTTPException(404, "Prediction file not found.")
        target = (settings.predictions_path / safe_name).resolve()
        try:
            target.relative_to(settings.predictions_path.resolve())
        except ValueError:
            raise HTTPException(400, "Invalid filename.")
        if not target.exists():
            raise HTTPException(404, "Prediction file not found.")
        return FileResponse(str(target), media_type="text/csv", filename=safe_name)

    return app


app = create_app()
