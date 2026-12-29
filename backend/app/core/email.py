"""SMTP email sender (honest: never pretends email was sent without SMTP config)."""
import logging
import smtplib
from email.message import EmailMessage

from app.core.config import settings

logger = logging.getLogger(__name__)


def is_smtp_configured() -> bool:
    return bool(
        (settings.SMTP_HOST or "").strip()
        and (settings.SMTP_FROM or settings.SMTP_USER or "").strip()
    )


def send_email(to_email: str, subject: str, text_body: str, html_body: str = "") -> tuple[bool, str]:
    """Send an email using server SMTP settings.

    Returns ``(sent: bool, status_message: str)``. Never logs secrets or tokens.
    """
    if not is_smtp_configured():
        logger.info("SMTP is not configured; skipped sending email with subject='%s'", subject)
        return False, "Email sending is not configured on this server yet."

    sender = (settings.SMTP_FROM or settings.SMTP_USER).strip()
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.set_content(text_body)
    if html_body:
        msg.add_alternative(html_body, subtype="html")

    try:
        with smtplib.SMTP(settings.SMTP_HOST.strip(), int(settings.SMTP_PORT), timeout=15) as server:
            if settings.SMTP_USE_TLS:
                server.starttls()
            if settings.SMTP_USER and settings.SMTP_PASSWORD:
                server.login(settings.SMTP_USER.strip(), settings.SMTP_PASSWORD)
            server.send_message(msg)
        return True, "Email sent."
    except Exception as exc:
        logger.error("SMTP send failed: %s", type(exc).__name__)
        return False, "Could not send email right now. Please try again later."


def send_verification_email(to_email: str, token: str) -> tuple[bool, str]:
    link = f"{settings.PUBLIC_BASE_URL.rstrip('/')}/verify-email?token={token}"
    subject = "Verify your AutoML-Lens email"
    text = (
        "Welcome to AutoML-Lens.\n\n"
        f"Verify your email by opening this link:\n{link}\n\n"
        "This link expires in 24 hours. If you did not create an account, ignore this email."
    )
    html = (
        "<p>Welcome to AutoML-Lens.</p>"
        f'<p><a href="{link}">Verify your email address</a></p>'
        "<p>This link expires in 24 hours. If you did not create an account, ignore this email.</p>"
    )
    return send_email(to_email, subject, text, html)


def send_password_reset_email(to_email: str, token: str) -> tuple[bool, str]:
    link = f"{settings.PUBLIC_BASE_URL.rstrip('/')}/reset-password?token={token}"
    subject = "Reset your AutoML-Lens password"
    text = (
        "We received a request to reset your AutoML-Lens password.\n\n"
        f"Reset it using this link:\n{link}\n\n"
        "This link expires in 1 hour. If you did not ask for this, ignore this email."
    )
    html = (
        "<p>We received a request to reset your AutoML-Lens password.</p>"
        f'<p><a href="{link}">Reset your password</a></p>'
        "<p>This link expires in 1 hour. If you did not ask for this, ignore this email.</p>"
    )
    return send_email(to_email, subject, text, html)
