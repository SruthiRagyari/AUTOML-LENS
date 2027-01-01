"""Security utilities for auth, file upload sanitization, and path safety."""
import hmac
import os
import re
import uuid
from pathlib import Path

from fastapi import HTTPException, Request

from app.core.config import settings

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
MAX_FILE_SIZE = settings.max_dataset_size_bytes


def extract_admin_token(request: Request) -> str:
    """Read an admin token from X-Admin-Token or Authorization: Bearer."""
    header_token = (request.headers.get("X-Admin-Token") or "").strip()
    if header_token:
        return header_token
    auth = (request.headers.get("Authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def require_admin(request: Request) -> None:
    """Protect mutating endpoints with ADMIN_TOKEN.

    - When ADMIN_TOKEN is configured: callers must send a matching token via
      ``X-Admin-Token`` or ``Authorization: Bearer <token>``.
    - When ADMIN_TOKEN is unset in production (``DEBUG=false``): refuse all
      mutating actions with 503 so nothing runs unprotected by accident.
    - When ADMIN_TOKEN is unset in local development (``DEBUG=true``): allow
      so local setup and keyless tests keep working.
    """
    configured = (settings.ADMIN_TOKEN or "").strip()
    if not configured:
        if settings.is_production:
            raise HTTPException(
                status_code=503,
                detail="Admin actions are disabled: ADMIN_TOKEN is not configured on the server.",
            )
        return

    provided = extract_admin_token(request)
    if not provided:
        raise HTTPException(
            status_code=401,
            detail="Admin token required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not hmac.compare_digest(provided, configured):
        raise HTTPException(
            status_code=401,
            detail="Invalid admin token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def sanitize_filename(filename: str) -> str:
    """Sanitize filename to prevent path traversal and injection."""
    filename = os.path.basename(filename)
    filename = re.sub(r'[^\w\s\-\.]', '', filename)
    filename = re.sub(r'\s+', '_', filename.strip())
    if not filename:
        filename = "uploaded_file"
    return filename


def validate_file_extension(filename: str) -> bool:
    """Check if file extension is allowed."""
    ext = Path(filename).suffix.lower()
    return ext in ALLOWED_EXTENSIONS


def generate_safe_filename(original_filename: str) -> str:
    """Generate a unique, safe filename preserving the extension."""
    ext = Path(original_filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        ext = ".csv"
    unique_id = uuid.uuid4().hex[:12]
    safe_base = sanitize_filename(Path(original_filename).stem)[:50]
    return f"{safe_base}_{unique_id}{ext}"


def validate_path_safety(path: Path, allowed_root: Path) -> bool:
    """Ensure path doesn't escape the allowed directory."""
    try:
        resolved = path.resolve()
        allowed = allowed_root.resolve()
        resolved.relative_to(allowed)
        return True
    except (OSError, ValueError):
        return False
