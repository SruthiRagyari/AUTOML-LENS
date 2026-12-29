"""Chat API routes for the AI assistant (standard + SSE streaming)."""
import json
import logging
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db, Experiment
from app.models.schemas import ChatRequest

logger = logging.getLogger(__name__)
router = APIRouter()

AI_UNAVAILABLE_MESSAGE = "AI unavailable, try again"

_rate_lock = threading.Lock()
_minute_buckets: dict[str, deque[float]] = defaultdict(deque)
_daily_visitor_counts: dict[str, int] = defaultdict(int)
_daily_global_count: int = 0
_daily_bucket_date = datetime.now(timezone.utc).date()


def reset_chat_rate_limits() -> None:
    """Clear in-memory chat rate-limit state (used by tests)."""
    global _daily_global_count, _daily_bucket_date
    with _rate_lock:
        _minute_buckets.clear()
        _daily_visitor_counts.clear()
        _daily_global_count = 0
        _daily_bucket_date = datetime.now(timezone.utc).date()


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For", "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip() or "unknown"
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _check_chat_rate_limit(request: Request) -> None:
    """Enforce per-visitor minute rate limit and daily caps."""
    global _daily_global_count, _daily_bucket_date
    now = time.monotonic()
    today = datetime.now(timezone.utc).date()
    visitor = _client_ip(request)

    with _rate_lock:
        if today != _daily_bucket_date:
            _daily_visitor_counts.clear()
            _daily_global_count = 0
            _daily_bucket_date = today

        if _daily_global_count >= settings.CHAT_DAILY_CAP:
            raise HTTPException(
                status_code=429,
                detail="Daily chat limit reached. Please try again tomorrow.",
                headers={"Retry-After": "3600"},
            )

        if _daily_visitor_counts[visitor] >= settings.CHAT_DAILY_LIMIT_PER_VISITOR:
            raise HTTPException(
                status_code=429,
                detail="You have reached your daily chat limit. Please try again tomorrow.",
                headers={"Retry-After": "3600"},
            )

        bucket = _minute_buckets[visitor]
        cutoff = now - 60.0
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= settings.CHAT_RATE_LIMIT_PER_MINUTE:
            retry_after = max(1, int(60.0 - (now - bucket[0])) + 1)
            raise HTTPException(
                status_code=429,
                detail="Too many chat messages. Please wait a moment and try again.",
                headers={"Retry-After": str(retry_after)},
            )

        bucket.append(now)
        _daily_visitor_counts[visitor] += 1
        _daily_global_count += 1


def _get_llm_manager():
    from app.main import llm_manager as active_manager
    if active_manager is not None:
        return active_manager
    from app.llm.manager import LLMManager
    return LLMManager(
        {
            "LLM_PROVIDER": settings.LLM_PROVIDER,
            "GEMINI_API_KEY": settings.GEMINI_API_KEY,
            "GEMINI_MODEL": settings.GEMINI_MODEL,
            "OPENAI_API_KEY": settings.OPENAI_API_KEY,
            "OPENAI_BASE_URL": settings.OPENAI_BASE_URL,
            "OPENAI_MODEL": settings.OPENAI_MODEL,
        }
    )


def _clean_history(history: Optional[list[dict]], message: str) -> list[dict]:
    """Keep recent turns and never send the current user message twice."""
    if not history:
        return []
    recent = [dict(item) for item in history[-30:]]
    msg_norm = message.strip()
    if recent and recent[-1].get("role") == "user" and str(recent[-1].get("content", "")).strip() == msg_norm:
        recent.pop()
    return recent


def _build_experiment_context(req: ChatRequest, db: Session) -> Optional[dict]:
    if not req.experiment_id:
        return None
    exp = db.query(Experiment).filter(Experiment.id == req.experiment_id).first()
    if not exp:
        return None
    experiment_context = {
        "id": exp.id,
        "name": exp.name,
        "target_column": exp.target_column,
        "problem_type": exp.problem_type,
        "primary_metric": exp.primary_metric,
        "mode": exp.mode,
        "status": exp.status,
        "best_model_name": exp.best_model_name,
        "best_score": exp.best_score,
    }
    if exp.preprocessing_json:
        try:
            experiment_context["preprocessing_summary"] = json.loads(exp.preprocessing_json)
        except (TypeError, ValueError):
            pass
    if exp.explainability_json:
        try:
            expl = json.loads(exp.explainability_json)
            experiment_context["top_features"] = expl.get("top_features", [])
        except (TypeError, ValueError, AttributeError):
            pass
    if exp.results_json:
        try:
            results = json.loads(exp.results_json)
            experiment_context["models_trained"] = len(results)
            experiment_context["models_completed"] = sum(
                1 for r in results if r.get("status") == "COMPLETED"
            )
        except (TypeError, ValueError, AttributeError):
            pass
    return experiment_context


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/chat")
async def chat(req: ChatRequest, request: Request, db: Session = Depends(get_db)):
    """AI assistant endpoint (non-streaming JSON)."""
    _check_chat_rate_limit(request)
    llm = _get_llm_manager()

    history = _clean_history(req.history, req.message)
    experiment_context = _build_experiment_context(req, db)
    context_mode = req.context_mode or "general"

    try:
        detail = await llm.chat_detail(
            req.message,
            experiment_context,
            history=history,
            context_mode=context_mode,
        )
    except Exception as e:
        logger.error("Chat request failed: %s (%s)", type(e).__name__, e)
        raise HTTPException(status_code=503, detail=AI_UNAVAILABLE_MESSAGE)

    return {
        "response": detail["text"],
        "provider": detail["provider_used"],
        "is_fallback": detail["is_fallback"],
        "context_mode": context_mode,
    }


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest, request: Request, db: Session = Depends(get_db)):
    """AI assistant endpoint streaming Server-Sent Events without buffering."""
    _check_chat_rate_limit(request)
    llm = _get_llm_manager()

    history = _clean_history(req.history, req.message)
    experiment_context = _build_experiment_context(req, db)
    context_mode = req.context_mode or "general"
    provider_info = llm.get_provider_info()

    async def event_generator():
        yield _sse({
            "type": "meta",
            "provider": provider_info["name"],
            "is_fallback": provider_info["is_fallback"],
            "context_mode": context_mode,
        })
        try:
            async for chunk in llm.chat_stream(
                req.message,
                experiment_context,
                history=history,
                context_mode=context_mode,
            ):
                if await request.is_disconnected():
                    break
                yield _sse({"type": "delta", "text": chunk})
            yield _sse({"type": "done"})
        except Exception as e:
            logger.error("Streaming chat failed: %s (%s)", type(e).__name__, e)
            yield _sse({"type": "error", "error": AI_UNAVAILABLE_MESSAGE})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
