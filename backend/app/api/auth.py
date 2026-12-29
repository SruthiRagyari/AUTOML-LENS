"""Account, session, password reset, email verification, and admin routes."""
import logging
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.auth import (
    check_login_rate_limit,
    clear_session_cookies,
    client_ip,
    consume_auth_token,
    create_auth_token,
    create_session,
    get_optional_user,
    hash_password,
    normalize_email,
    public_user_dict,
    record_login_attempt,
    require_admin_user,
    require_user,
    revoke_all_user_sessions,
    revoke_session_by_request,
    validate_password_strength,
    verify_password,
)
from app.core.config import settings
from app.core.database import (
    Dataset,
    Experiment,
    User,
    UserSession,
    get_db,
)
from app.core.email import (
    is_smtp_configured,
    send_password_reset_email,
    send_verification_email,
)
from app.core.storage import delete_user_files

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["Auth"])


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=320)
    password: str = Field(..., min_length=8, max_length=128)
    display_name: str = Field(default="", max_length=120)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=320)
    password: str = Field(..., min_length=1, max_length=128)


class ProfileUpdateRequest(BaseModel):
    display_name: str = Field(..., min_length=1, max_length=120)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=8, max_length=128)


class ForgotPasswordRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=320)


class ResetPasswordRequest(BaseModel):
    token: str = Field(..., min_length=10, max_length=256)
    new_password: str = Field(..., min_length=8, max_length=128)


class VerifyEmailRequest(BaseModel):
    token: str = Field(..., min_length=10, max_length=256)


class DeleteAccountRequest(BaseModel):
    password: str = Field(..., min_length=1, max_length=128)


class AdminUserUpdateRequest(BaseModel):
    is_active: Optional[bool] = None
    storage_quota_mb: Optional[int] = Field(default=None, ge=10, le=50000)
    daily_train_limit: Optional[int] = Field(default=None, ge=0, le=10000)
    daily_chat_limit: Optional[int] = Field(default=None, ge=0, le=10000)


def _valid_email_shape(email: str) -> bool:
    if "@" not in email or " " in email:
        return False
    local, _, domain = email.partition("@")
    return bool(local and domain and "." in domain)


@router.get("/status")
async def auth_status(request: Request, db: Session = Depends(get_db)):
    user = get_optional_user(request, db)
    csrf = request.cookies.get(settings.CSRF_COOKIE_NAME) or ""
    return {
        "authenticated": user is not None,
        "email_configured": is_smtp_configured(),
        "user": public_user_dict(user, db, include_usage=True) if user else None,
        "csrf_token": csrf if user else "",
    }


@router.post("/register")
async def register(req: RegisterRequest, request: Request, response: Response, db: Session = Depends(get_db)):
    email = normalize_email(req.email)
    if not _valid_email_shape(email):
        raise HTTPException(400, "Please enter a valid email address.")
    pw_err = validate_password_strength(req.password)
    if pw_err:
        raise HTTPException(400, pw_err)

    existing = db.query(User).filter(User.email == email).first()
    if existing:
        raise HTTPException(409, "An account with that email already exists.")

    name = req.display_name.strip() or email.split("@")[0][:60]
    user = User(
        email=email,
        password_hash=hash_password(req.password),
        display_name=name,
        is_admin=False,
        is_active=True,
        email_verified=False,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    sess = create_session(db, user, request, response)

    verify_sent = False
    verify_note = "Email verification is not configured on this server yet."
    if is_smtp_configured():
        token = create_auth_token(db, user.id, "verify_email", ttl_hours=24)
        verify_sent, verify_note = send_verification_email(user.email, token)

    return {
        "user": public_user_dict(user, db, include_usage=True),
        "csrf_token": sess.csrf_token,
        "email_sent": verify_sent,
        "email_message": verify_note,
    }


@router.post("/login")
async def login(req: LoginRequest, request: Request, response: Response, db: Session = Depends(get_db)):
    email = normalize_email(req.email)
    ip = client_ip(request)
    check_login_rate_limit(db, email, ip)

    user = db.query(User).filter(User.email == email).first()
    if not user or not verify_password(req.password, user.password_hash):
        record_login_attempt(db, email, ip, succeeded=False)
        raise HTTPException(401, "Wrong email or password.")
    if not user.is_active:
        record_login_attempt(db, email, ip, succeeded=False)
        raise HTTPException(403, "This account has been disabled.")

    record_login_attempt(db, email, ip, succeeded=True)
    sess = create_session(db, user, request, response)
    return {
        "user": public_user_dict(user, db, include_usage=True),
        "csrf_token": sess.csrf_token,
    }


@router.post("/logout")
async def logout(request: Request, response: Response, db: Session = Depends(get_db)):
    revoke_session_by_request(db, request)
    clear_session_cookies(response)
    return {"message": "Signed out."}


@router.get("/me")
async def me(request: Request, user: User = Depends(require_user), db: Session = Depends(get_db)):
    sess: UserSession = request.state.session
    return {
        "user": public_user_dict(user, db, include_usage=True),
        "csrf_token": sess.csrf_token,
        "email_configured": is_smtp_configured(),
    }


@router.patch("/profile")
async def update_profile(
    req: ProfileUpdateRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    user.display_name = req.display_name.strip()
    db.commit()
    db.refresh(user)
    return {"user": public_user_dict(user, db, include_usage=True)}


@router.post("/change-password")
async def change_password(
    req: ChangePasswordRequest,
    request: Request,
    response: Response,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    if not verify_password(req.current_password, user.password_hash):
        raise HTTPException(400, "Current password is incorrect.")
    pw_err = validate_password_strength(req.new_password)
    if pw_err:
        raise HTTPException(400, pw_err)
    user.password_hash = hash_password(req.new_password)
    db.commit()
    revoke_all_user_sessions(db, user.id)
    sess = create_session(db, user, request, response)
    return {"message": "Password changed.", "csrf_token": sess.csrf_token}


@router.post("/forgot-password")
async def forgot_password(req: ForgotPasswordRequest, db: Session = Depends(get_db)):
    if not is_smtp_configured():
        return {
            "email_sent": False,
            "message": "Email sending is not configured on this server yet. Contact the administrator to reset your password.",
        }

    email = normalize_email(req.email)
    user = db.query(User).filter(User.email == email, User.is_active.is_(True)).first()
    if user:
        token = create_auth_token(db, user.id, "reset_password", ttl_hours=1)
        send_password_reset_email(user.email, token)
    # Generic message so attackers cannot check which emails exist
    return {
        "email_sent": True,
        "message": "If an account exists for that email, a reset link has been sent.",
    }


@router.post("/reset-password")
async def reset_password(req: ResetPasswordRequest, db: Session = Depends(get_db)):
    pw_err = validate_password_strength(req.new_password)
    if pw_err:
        raise HTTPException(400, pw_err)
    user = consume_auth_token(db, req.token, "reset_password")
    if not user:
        raise HTTPException(400, "This reset link is invalid or has expired.")
    user.password_hash = hash_password(req.new_password)
    db.commit()
    revoke_all_user_sessions(db, user.id)
    return {"message": "Password reset. You can now sign in."}


@router.post("/verify-email")
async def verify_email(req: VerifyEmailRequest, db: Session = Depends(get_db)):
    user = consume_auth_token(db, req.token, "verify_email")
    if not user:
        raise HTTPException(400, "This verification link is invalid or has expired.")
    user.email_verified = True
    user.email_verified_at = datetime.now(timezone.utc)
    db.commit()
    return {"message": "Email verified."}


@router.post("/resend-verification")
async def resend_verification(user: User = Depends(require_user), db: Session = Depends(get_db)):
    if user.email_verified:
        return {"email_sent": False, "message": "Your email is already verified."}
    if not is_smtp_configured():
        return {
            "email_sent": False,
            "message": "Email sending is not configured on this server yet.",
        }
    token = create_auth_token(db, user.id, "verify_email", ttl_hours=24)
    sent, note = send_verification_email(user.email, token)
    return {"email_sent": sent, "message": note}


@router.delete("/account")
async def delete_account(
    req: DeleteAccountRequest,
    response: Response,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    if not verify_password(req.password, user.password_hash):
        raise HTTPException(400, "Password is incorrect.")
    if user.is_admin:
        other_admins = db.query(User).filter(User.is_admin.is_(True), User.id != user.id).count()
        if other_admins == 0:
            raise HTTPException(400, "Cannot delete the only admin account.")

    # Delete all files owned by this user before deleting DB rows
    delete_user_files(db, user.id)
    db.delete(user)
    db.commit()
    clear_session_cookies(response)
    return {"message": "Account and all associated data deleted."}


# ── Admin routes (never return password_hash!) ───────────────────────────────
@router.get("/admin/users")
async def admin_list_users(
    _admin: User = Depends(require_admin_user),
    db: Session = Depends(get_db),
):
    users = db.query(User).order_by(User.id.asc()).all()
    items = []
    for u in users:
        info = public_user_dict(u, db, include_usage=True)
        info["datasets_count"] = db.query(Dataset).filter(Dataset.owner_id == u.id).count()
        info["experiments_count"] = db.query(Experiment).filter(Experiment.owner_id == u.id).count()
        items.append(info)
    return {"users": items, "total": len(items)}


@router.patch("/admin/users/{user_id}")
async def admin_update_user(
    user_id: int,
    req: AdminUserUpdateRequest,
    admin: User = Depends(require_admin_user),
    db: Session = Depends(get_db),
):
    target = db.query(User).filter(User.id == user_id).first()
    if not target:
        raise HTTPException(404, "User not found.")
    if target.id == admin.id and req.is_active is False:
        raise HTTPException(400, "You cannot disable your own admin account.")

    if req.is_active is not None:
        target.is_active = req.is_active
        if not req.is_active:
            revoke_all_user_sessions(db, target.id)
    if req.storage_quota_mb is not None:
        target.storage_quota_mb = req.storage_quota_mb
    if req.daily_train_limit is not None:
        target.daily_train_limit = req.daily_train_limit
    if req.daily_chat_limit is not None:
        target.daily_chat_limit = req.daily_chat_limit
    db.commit()
    db.refresh(target)
    return {"user": public_user_dict(target, db, include_usage=True)}
