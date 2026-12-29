"""Secure authentication, sessions, CSRF protection, and per-user quotas."""
import base64
import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import Depends, HTTPException, Request, Response
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import (
    AuthToken,
    LoginAttempt,
    UsageRecord,
    User,
    UserSession,
    get_db,
)
from app.core.storage import get_user_storage_bytes

_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


def validate_password_strength(password: str) -> Optional[str]:
    if not password or len(password) < 8:
        return "Password must be at least 8 characters long."
    if len(password) > 128:
        return "Password must be at most 128 characters long."
    return None


def hash_password(password: str) -> str:
    """Hash a password with standard-library scrypt and a unique random salt."""
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    salt_b64 = base64.b64encode(salt).decode("ascii")
    hash_b64 = base64.b64encode(derived).decode("ascii")
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt_b64}${hash_b64}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored scrypt hash in constant time."""
    if not password or not stored_hash:
        return False
    try:
        parts = stored_hash.split("$")
        if len(parts) != 6 or parts[0] != "scrypt":
            return False
        n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
        salt = base64.b64decode(parts[4].encode("ascii"))
        expected = base64.b64decode(parts[5].encode("ascii"))
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
        )
        return hmac.compare_digest(derived, expected)
    except Exception:
        return False


def hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For", "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip() or "unknown"
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def create_session(
    db: Session,
    user: User,
    request: Request,
    response: Response,
) -> UserSession:
    raw_session = secrets.token_urlsafe(32)
    raw_csrf = secrets.token_urlsafe(24)
    now = _utcnow()
    expires = now + timedelta(days=settings.SESSION_EXPIRE_DAYS)

    sess = UserSession(
        user_id=user.id,
        token_hash=hash_token(raw_session),
        csrf_token=raw_csrf,
        user_agent=(request.headers.get("User-Agent") or "")[:490],
        ip_address=client_ip(request)[:64],
        created_at=now,
        last_seen_at=now,
        expires_at=expires,
    )
    db.add(sess)
    user.last_login_at = now
    db.commit()
    db.refresh(sess)

    max_age = settings.SESSION_EXPIRE_DAYS * 86400
    is_secure = settings.is_production
    response.set_cookie(
        key=settings.SESSION_COOKIE_NAME,
        value=raw_session,
        httponly=True,
        secure=is_secure,
        samesite="lax",
        max_age=max_age,
        path="/",
    )
    response.set_cookie(
        key=settings.CSRF_COOKIE_NAME,
        value=raw_csrf,
        httponly=False,
        secure=is_secure,
        samesite="lax",
        max_age=max_age,
        path="/",
    )
    return sess


def clear_session_cookies(response: Response) -> None:
    response.delete_cookie(settings.SESSION_COOKIE_NAME, path="/")
    response.delete_cookie(settings.CSRF_COOKIE_NAME, path="/")


def revoke_session_by_request(db: Session, request: Request) -> None:
    raw = request.cookies.get(settings.SESSION_COOKIE_NAME)
    if not raw:
        return
    token_h = hash_token(raw)
    db.query(UserSession).filter(UserSession.token_hash == token_h).delete()
    db.commit()


def revoke_all_user_sessions(db: Session, user_id: int) -> None:
    db.query(UserSession).filter(UserSession.user_id == user_id).delete()
    db.commit()


def _resolve_session(db: Session, request: Request) -> Optional[UserSession]:
    raw = request.cookies.get(settings.SESSION_COOKIE_NAME)
    if not raw:
        return None
    sess = (
        db.query(UserSession)
        .filter(UserSession.token_hash == hash_token(raw))
        .first()
    )
    if not sess:
        return None
    exp = _as_utc(sess.expires_at)
    if not exp or exp <= _utcnow():
        db.delete(sess)
        db.commit()
        return None
    return sess


def _verify_csrf(request: Request, sess: UserSession) -> None:
    if request.method.upper() in _SAFE_METHODS:
        return
    header_token = (request.headers.get("X-CSRF-Token") or "").strip()
    if not header_token or not hmac.compare_digest(header_token, sess.csrf_token):
        raise HTTPException(
            status_code=403,
            detail="Security check failed. Please refresh the page and try again.",
        )


def get_optional_user(request: Request, db: Session = Depends(get_db)) -> Optional[User]:
    sess = _resolve_session(db, request)
    if not sess:
        return None
    user = db.query(User).filter(User.id == sess.user_id).first()
    if not user or not user.is_active:
        return None
    return user


def require_user(request: Request, db: Session = Depends(get_db)) -> User:
    sess = _resolve_session(db, request)
    if not sess:
        raise HTTPException(status_code=401, detail="Please sign in to continue.")
    user = db.query(User).filter(User.id == sess.user_id).first()
    if not user:
        raise HTTPException(status_code=401, detail="Please sign in to continue.")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="This account has been disabled.")
    _verify_csrf(request, sess)
    request.state.session = sess
    request.state.user = user
    return user


def require_admin_user(user: User = Depends(require_user)) -> User:
    if not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required.")
    return user


def check_login_rate_limit(db: Session, email: str, ip: str) -> None:
    cutoff = _utcnow() - timedelta(minutes=settings.LOGIN_WINDOW_MINUTES)
    by_email = (
        db.query(LoginAttempt)
        .filter(
            LoginAttempt.email == email,
            LoginAttempt.succeeded.is_(False),
            LoginAttempt.created_at >= cutoff,
        )
        .count()
    )
    by_ip = (
        db.query(LoginAttempt)
        .filter(
            LoginAttempt.ip_address == ip,
            LoginAttempt.succeeded.is_(False),
            LoginAttempt.created_at >= cutoff,
        )
        .count()
    )
    if by_email >= settings.LOGIN_MAX_ATTEMPTS or by_ip >= settings.LOGIN_MAX_ATTEMPTS * 2:
        raise HTTPException(
            status_code=429,
            detail="Too many failed sign-in attempts. Please wait 15 minutes and try again.",
        )


def record_login_attempt(db: Session, email: str, ip: str, succeeded: bool) -> None:
    db.add(LoginAttempt(email=email, ip_address=ip, succeeded=succeeded, created_at=_utcnow()))
    db.commit()


def create_auth_token(db: Session, user_id: int, purpose: str, ttl_hours: int) -> str:
    """Create a single-use token (stored hashed) and invalidate older unused tokens for same purpose."""
    db.query(AuthToken).filter(
        AuthToken.user_id == user_id,
        AuthToken.purpose == purpose,
        AuthToken.used_at.is_(None),
    ).delete()
    raw = secrets.token_urlsafe(32)
    db.add(
        AuthToken(
            user_id=user_id,
            purpose=purpose,
            token_hash=hash_token(raw),
            expires_at=_utcnow() + timedelta(hours=ttl_hours),
            created_at=_utcnow(),
        )
    )
    db.commit()
    return raw


def consume_auth_token(db: Session, raw_token: str, purpose: str) -> Optional[User]:
    if not raw_token or not raw_token.strip():
        return None
    record = (
        db.query(AuthToken)
        .filter(
            AuthToken.token_hash == hash_token(raw_token.strip()),
            AuthToken.purpose == purpose,
            AuthToken.used_at.is_(None),
        )
        .first()
    )
    if not record:
        return None
    exp = _as_utc(record.expires_at)
    if not exp or exp <= _utcnow():
        return None
    record.used_at = _utcnow()
    user = db.query(User).filter(User.id == record.user_id).first()
    db.commit()
    return user


# ── Per-user quotas & usage tracking ─────────────────────────────────────────
def _today_str() -> str:
    return _utcnow().strftime("%Y-%m-%d")


def get_or_create_usage(db: Session, user_id: int) -> UsageRecord:
    today = _today_str()
    rec = (
        db.query(UsageRecord)
        .filter(UsageRecord.owner_id == user_id, UsageRecord.usage_date == today)
        .first()
    )
    if not rec:
        rec = UsageRecord(owner_id=user_id, usage_date=today)
        db.add(rec)
        db.commit()
        db.refresh(rec)
    return rec


def effective_limits(user: User) -> dict[str, int]:
    return {
        "max_file_size_mb": user.max_file_size_mb or settings.MAX_DATASET_SIZE_MB,
        "storage_quota_mb": user.storage_quota_mb or settings.USER_STORAGE_QUOTA_MB,
        "daily_train_limit": user.daily_train_limit or settings.USER_DAILY_TRAIN_LIMIT,
        "daily_chat_limit": user.daily_chat_limit or settings.USER_DAILY_CHAT_LIMIT,
        "daily_predict_limit": settings.USER_DAILY_PREDICT_LIMIT,
    }


def check_and_increment_usage(db: Session, user: User, kind: str) -> None:
    """Check daily per-user quota and increment atomically."""
    limits = effective_limits(user)
    usage = get_or_create_usage(db, user.id)
    if kind == "train":
        if usage.train_count >= limits["daily_train_limit"]:
            raise HTTPException(
                status_code=429,
                detail=f"Daily training limit reached ({limits['daily_train_limit']}/day). Try again tomorrow.",
            )
        usage.train_count += 1
    elif kind == "chat":
        if usage.chat_count >= limits["daily_chat_limit"]:
            raise HTTPException(
                status_code=429,
                detail=f"Daily chat limit reached ({limits['daily_chat_limit']}/day). Try again tomorrow.",
            )
        usage.chat_count += 1
    elif kind == "predict":
        if usage.predict_count >= limits["daily_predict_limit"]:
            raise HTTPException(
                status_code=429,
                detail=f"Daily prediction limit reached ({limits['daily_predict_limit']}/day). Try again tomorrow.",
            )
        usage.predict_count += 1
    db.commit()


def check_storage_quota(db: Session, user: User, incoming_bytes: int) -> None:
    limits = effective_limits(user)
    max_file_bytes = limits["max_file_size_mb"] * 1024 * 1024
    if incoming_bytes > max_file_bytes:
        raise HTTPException(
            status_code=400,
            detail=f"File exceeds the {limits['max_file_size_mb']} MB limit for your account.",
        )
    used = get_user_storage_bytes(db, user.id)
    quota_bytes = limits["storage_quota_mb"] * 1024 * 1024
    if used + incoming_bytes > quota_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Storage quota exceeded ({limits['storage_quota_mb']} MB). Delete old datasets or experiments to free space.",
        )


def public_user_dict(user: User, db: Optional[Session] = None, include_usage: bool = False) -> dict:
    """Safe user payload — NEVER includes password_hash."""
    data = {
        "id": user.id,
        "email": user.email,
        "display_name": user.display_name,
        "is_admin": bool(user.is_admin),
        "is_active": bool(user.is_active),
        "email_verified": bool(user.email_verified),
        "created_at": str(user.created_at) if user.created_at else None,
        "last_login_at": str(user.last_login_at) if user.last_login_at else None,
        "limits": effective_limits(user),
    }
    if include_usage and db is not None:
        usage = get_or_create_usage(db, user.id)
        used_bytes = get_user_storage_bytes(db, user.id)
        data["usage"] = {
            "storage_used_bytes": used_bytes,
            "storage_used_mb": round(used_bytes / (1024 * 1024), 2),
            "trains_today": usage.train_count,
            "chats_today": usage.chat_count,
            "predicts_today": usage.predict_count,
        }
    return data
