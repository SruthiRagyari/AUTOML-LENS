"""Create or promote an admin account interactively (password never echoed)."""
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.auth import hash_password, normalize_email, validate_password_strength
from app.core.database import User, get_session_factory, init_db


def main() -> None:
    init_db()
    email = normalize_email(input("Admin email: "))
    if "@" not in email:
        print("Invalid email.")
        sys.exit(1)
    password = getpass.getpass("Admin password (min 8 chars): ")
    err = validate_password_strength(password)
    if err:
        print(err)
        sys.exit(1)
    display = input("Display name (optional): ").strip() or "Admin"

    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.email == email).first()
        if user:
            user.is_admin = True
            user.is_active = True
            user.password_hash = hash_password(password)
            db.commit()
            print(f"Updated existing user '{email}' as admin.")
        else:
            db.add(User(
                email=email,
                password_hash=hash_password(password),
                display_name=display,
                is_admin=True,
                is_active=True,
                email_verified=True,
            ))
            db.commit()
            print(f"Created admin account '{email}'.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
