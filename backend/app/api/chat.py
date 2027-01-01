"""Per-user DB-backed AI assistant chat API with streaming, search, and quotas."""
import json
import logging
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.core.auth import check_and_increment_usage, require_user
from app.core.config import settings
from app.core.database import (
    ChatConversation,
    ChatMessage,
    Experiment,
    User,
    get_db,
)
from app.models.schemas import ChatRequest

logger = logging.getLogger(__name__)
router = APIRouter()

AI_UNAVAILABLE_MESSAGE = "AI unavailable, try again"

_rate_lock = threading.Lock()
_minute_buckets: dict[int, deque[float]] = defaultdict(deque)


def reset_chat_rate_limits() -> None:
    """Clear in-memory chat per-minute buckets (used by tests)."""
    with _rate_lock:
        _minute_buckets.clear()


def _check_minute_limit(user_id: int) -> None:
    now = time.monotonic()
    with _rate_lock:
        bucket = _minute_buckets[user_id]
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
            "GEMINI_SEARCH_GROUNDING": settings.GEMINI_SEARCH_GROUNDING,
            "OPENAI_API_KEY": settings.OPENAI_API_KEY,
            "OPENAI_BASE_URL": settings.OPENAI_BASE_URL,
            "OPENAI_MODEL": settings.OPENAI_MODEL,
        }
    )


def _clean_history(history: Optional[list[dict]], message: str) -> list[dict]:
    if not history:
        return []
    recent = [dict(item) for item in history[-30:]]
    msg_norm = message.strip()
    if recent and recent[-1].get("role") == "user" and str(recent[-1].get("content", "")).strip() == msg_norm:
        recent.pop()
    return recent


def _build_experiment_context(exp_id: Optional[int], user: User, db: Session) -> Optional[dict]:
    if not exp_id:
        return None
    exp = (
        db.query(Experiment)
        .filter(Experiment.id == exp_id, Experiment.owner_id == user.id)
        .first()
    )
    if not exp:
        return None
    ctx = {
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
            ctx["preprocessing_summary"] = json.loads(exp.preprocessing_json)
        except (TypeError, ValueError):
            pass
    if exp.explainability_json:
        try:
            ctx["top_features"] = json.loads(exp.explainability_json).get("top_features", [])
        except (TypeError, ValueError, AttributeError):
            pass
    if exp.results_json:
        try:
            results = json.loads(exp.results_json)
            ctx["models_trained"] = len(results)
            ctx["models_completed"] = sum(1 for r in results if r.get("status") == "COMPLETED")
        except (TypeError, ValueError, AttributeError):
            pass
    return ctx


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _conv_summary(conv: ChatConversation) -> dict:
    return {
        "id": conv.id,
        "title": conv.title,
        "experiment_id": conv.experiment_id,
        "created_at": str(conv.created_at) if conv.created_at else None,
        "updated_at": str(conv.updated_at) if conv.updated_at else None,
    }


def _msg_dict(m: ChatMessage) -> dict:
    return {
        "id": m.id,
        "conversation_id": m.conversation_id,
        "role": m.role,
        "content": m.content,
        "provider": m.provider,
        "is_error": bool(m.is_error),
        "created_at": str(m.created_at) if m.created_at else None,
    }


def _title_from_text(text: str) -> str:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return "New chat"
    return cleaned[:48] + ("..." if len(cleaned) > 48 else "")


class ConversationCreateRequest(BaseModel):
    title: str = Field(default="New chat", max_length=160)
    experiment_id: Optional[int] = None


class ConversationUpdateRequest(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=160)
    experiment_id: Optional[int] = None


@router.get("/chat/conversations")
async def list_conversations(
    q: str = Query(default="", max_length=120),
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    query = db.query(ChatConversation).filter(ChatConversation.owner_id == user.id)
    term = q.strip()
    if term:
        like = f"%{term}%"
        matching_conv_ids = (
            db.query(ChatMessage.conversation_id)
            .filter(ChatMessage.owner_id == user.id, ChatMessage.content.ilike(like))
            .distinct()
            .subquery()
        )
        query = query.filter(
            or_(
                ChatConversation.title.ilike(like),
                ChatConversation.id.in_(matching_conv_ids),
            )
        )
    convs = query.order_by(ChatConversation.updated_at.desc(), ChatConversation.id.desc()).all()
    return {"conversations": [_conv_summary(c) for c in convs]}


@router.post("/chat/conversations")
async def create_conversation(
    req: ConversationCreateRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    exp_id = None
    if req.experiment_id:
        exp = db.query(Experiment).filter(Experiment.id == req.experiment_id, Experiment.owner_id == user.id).first()
        if not exp:
            raise HTTPException(404, "Experiment not found.")
        exp_id = exp.id
    conv = ChatConversation(
        owner_id=user.id,
        title=(req.title or "New chat").strip()[:160] or "New chat",
        experiment_id=exp_id,
    )
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return {"conversation": _conv_summary(conv), "messages": []}


@router.get("/chat/conversations/{conv_id}")
async def get_conversation(
    conv_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    conv = (
        db.query(ChatConversation)
        .filter(ChatConversation.id == conv_id, ChatConversation.owner_id == user.id)
        .first()
    )
    if not conv:
        raise HTTPException(404, "Conversation not found.")
    msgs = (
        db.query(ChatMessage)
        .filter(ChatMessage.conversation_id == conv.id, ChatMessage.owner_id == user.id)
        .order_by(ChatMessage.id.asc())
        .all()
    )
    return {"conversation": _conv_summary(conv), "messages": [_msg_dict(m) for m in msgs]}


@router.patch("/chat/conversations/{conv_id}")
async def update_conversation(
    conv_id: int,
    req: ConversationUpdateRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    conv = (
        db.query(ChatConversation)
        .filter(ChatConversation.id == conv_id, ChatConversation.owner_id == user.id)
        .first()
    )
    if not conv:
        raise HTTPException(404, "Conversation not found.")
    if req.title is not None:
        conv.title = req.title.strip()[:160] or "New chat"
    if req.experiment_id is not None:
        if req.experiment_id == 0:
            conv.experiment_id = None
        else:
            exp = db.query(Experiment).filter(Experiment.id == req.experiment_id, Experiment.owner_id == user.id).first()
            if not exp:
                raise HTTPException(404, "Experiment not found.")
            conv.experiment_id = exp.id
    conv.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(conv)
    return {"conversation": _conv_summary(conv)}


@router.delete("/chat/conversations/{conv_id}")
async def delete_conversation(
    conv_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    conv = (
        db.query(ChatConversation)
        .filter(ChatConversation.id == conv_id, ChatConversation.owner_id == user.id)
        .first()
    )
    if not conv:
        raise HTTPException(404, "Conversation not found.")
    db.delete(conv)
    db.commit()
    return {"message": "Conversation deleted.", "id": conv_id}


@router.post("/chat")
async def chat(
    req: ChatRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    _check_minute_limit(user.id)
    check_and_increment_usage(db, user, "chat")
    llm = _get_llm_manager()

    history = _clean_history(req.history, req.message)
    experiment_context = _build_experiment_context(req.experiment_id, user, db)
    if req.experiment_id and experiment_context is None:
        raise HTTPException(404, "Experiment not found.")
    context_mode = "project" if experiment_context and req.context_mode == "project" else "general"

    try:
        detail = await llm.chat_detail(
            req.message,
            experiment_context,
            history=history,
            context_mode=context_mode,
        )
    except Exception as e:
        logger.error("Chat request failed: %s", type(e).__name__)
        raise HTTPException(status_code=503, detail=AI_UNAVAILABLE_MESSAGE)

    return {
        "response": detail["text"],
        "provider": detail["provider_used"],
        "is_fallback": detail["is_fallback"],
        "context_mode": context_mode,
    }


@router.post("/chat/stream")
async def chat_stream(
    req: ChatRequest,
    request: Request,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    _check_minute_limit(user.id)
    check_and_increment_usage(db, user, "chat")
    llm = _get_llm_manager()

    # Optional DB persistence when conversation_id is provided (or create lazily)
    conv = None
    if req.conversation_id is not None:
        conv = (
            db.query(ChatConversation)
            .filter(ChatConversation.id == req.conversation_id, ChatConversation.owner_id == user.id)
            .first()
        )
        if not conv:
            raise HTTPException(404, "Conversation not found.")
    else:
        conv = ChatConversation(
            owner_id=user.id,
            title=_title_from_text(req.message),
            experiment_id=req.experiment_id if (req.experiment_id and req.context_mode == "project") else None,
        )
        db.add(conv)
        db.commit()
        db.refresh(conv)

    # Verify experiment ownership strictly
    experiment_context = _build_experiment_context(req.experiment_id, user, db)
    if req.experiment_id and experiment_context is None:
        raise HTTPException(404, "Experiment not found.")
    context_mode = "project" if experiment_context and req.context_mode == "project" else "general"

    # Build history from DB if not regenerating, ignoring client spoofing
    if req.regenerate:
        last_msg = (
            db.query(ChatMessage)
            .filter(ChatMessage.conversation_id == conv.id, ChatMessage.owner_id == user.id)
            .order_by(ChatMessage.id.desc())
            .first()
        )
        if last_msg and last_msg.role == "assistant":
            db.delete(last_msg)
            db.commit()
        db_msgs = (
            db.query(ChatMessage)
            .filter(ChatMessage.conversation_id == conv.id, ChatMessage.owner_id == user.id, ChatMessage.is_error.is_(False))
            .order_by(ChatMessage.id.asc())
            .all()
        )
        history = _clean_history([{"role": m.role, "content": m.content} for m in db_msgs], req.message)
    else:
        prior_msgs = (
            db.query(ChatMessage)
            .filter(ChatMessage.conversation_id == conv.id, ChatMessage.owner_id == user.id, ChatMessage.is_error.is_(False))
            .order_by(ChatMessage.id.asc())
            .all()
        )
        history = _clean_history(
            [{"role": m.role, "content": m.content} for m in prior_msgs] if prior_msgs else req.history,
            req.message,
        )
        if not prior_msgs and conv.title == "New chat":
            conv.title = _title_from_text(req.message)
        db.add(ChatMessage(conversation_id=conv.id, owner_id=user.id, role="user", content=req.message))
        conv.updated_at = datetime.now(timezone.utc)
        db.commit()

    conv_id = conv.id
    user_id = user.id
    provider_info = llm.get_provider_info()

    async def event_generator():
        yield _sse({
            "type": "meta",
            "conversation_id": conv_id,
            "provider": provider_info["name"],
            "is_fallback": provider_info["is_fallback"],
            "context_mode": context_mode,
        })
        full_text = ""
        try:
            async for chunk in llm.chat_stream(
                req.message,
                experiment_context,
                history=history,
                context_mode=context_mode,
            ):
                if await request.is_disconnected():
                    break
                full_text += chunk
                yield _sse({"type": "delta", "text": chunk})

            if full_text.strip():
                from app.core.database import get_session_factory
                s = get_session_factory()()
                try:
                    s.add(ChatMessage(
                        conversation_id=conv_id,
                        owner_id=user_id,
                        role="assistant",
                        content=full_text,
                        provider=provider_info["name"],
                        is_error=False,
                    ))
                    c = s.query(ChatConversation).filter(ChatConversation.id == conv_id).first()
                    if c:
                        c.updated_at = datetime.now(timezone.utc)
                    s.commit()
                finally:
                    s.close()
            yield _sse({"type": "done", "conversation_id": conv_id})
        except Exception as e:
            logger.error("Streaming chat failed: %s", type(e).__name__)
            from app.core.database import get_session_factory
            s = get_session_factory()()
            try:
                s.add(ChatMessage(
                    conversation_id=conv_id,
                    owner_id=user_id,
                    role="assistant",
                    content=AI_UNAVAILABLE_MESSAGE,
                    provider=provider_info["name"],
                    is_error=True,
                ))
                s.commit()
            finally:
                s.close()
            yield _sse({"type": "error", "error": AI_UNAVAILABLE_MESSAGE, "conversation_id": conv_id})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
