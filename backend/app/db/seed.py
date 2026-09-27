"""Seed database with initial admin and user accounts idempotently."""

import asyncio
import os
import secrets
import sys
from pathlib import Path

# Ensure root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.core.security import hash_password
from backend.app.db.models import User, UserRole
from backend.app.db.session import AsyncSessionLocal, engine
from backend.app.services.auth import get_user_by_email

ADMIN_EMAIL = "me@gokulp.in"
USER_EMAIL = "user@gokulp.online"

# Credential file locations (all gitignored)
BACKEND_SEED_FILE = BASE_DIR / "backend" / ".seed_credentials.txt"
ROOT_CREDS_FILE = BASE_DIR / ".creds"
BACKEND_CREDS_FILE = BASE_DIR / "backend" / ".creds"


def generate_secure_password(length: int = 18) -> str:
    """Generate a secure, high-entropy password."""
    return secrets.token_urlsafe(length)


async def seed() -> None:
    """Idempotently seed the database with admin and regular user accounts."""
    async with AsyncSessionLocal() as db:
        admin_existing = await get_user_by_email(db, ADMIN_EMAIL)
        user_existing = await get_user_by_email(db, USER_EMAIL)

        admin_created = False
        user_created = False
        admin_pw = None
        user_pw = None

        if not admin_existing:
            admin_pw = generate_secure_password()
            admin_user = User(
                email=ADMIN_EMAIL,
                hashed_password=hash_password(admin_pw),
                role=UserRole.ADMIN,
                email_verified=True,  # Seed accounts start pre-verified
            )
            db.add(admin_user)
            admin_created = True

        if not user_existing:
            user_pw = generate_secure_password()
            regular_user = User(
                email=USER_EMAIL,
                hashed_password=hash_password(user_pw),
                role=UserRole.USER,
                email_verified=True,  # Seed accounts start pre-verified
            )
            db.add(regular_user)
            user_created = True

        if admin_created or user_created:
            await db.commit()

        # Handle reporting and writing credentials
        if admin_created or user_created:
            creds_text = (
                "# Adaptive Vision Defect Detection - Initial Seed Credentials\n"
                f"# Generated: {os.uname().nodename}\n\n"
            )
            if admin_created:
                creds_text += (
                    f"[ADMIN ACCOUNT]\n"
                    f"Email: {ADMIN_EMAIL}\n"
                    f"Password: {admin_pw}\n"
                    f"Role: admin\n"
                    f"Email Verified: true\n\n"
                )
            else:
                creds_text += f"[ADMIN ACCOUNT]\nEmail: {ADMIN_EMAIL} (already existed, password unchanged)\n\n"

            if user_created:
                creds_text += (
                    f"[USER ACCOUNT]\n"
                    f"Email: {USER_EMAIL}\n"
                    f"Password: {user_pw}\n"
                    f"Role: user\n"
                    f"Email Verified: true\n"
                )
            else:
                creds_text += f"[USER ACCOUNT]\nEmail: {USER_EMAIL} (already existed, password unchanged)\n"

            # Write to files
            BACKEND_SEED_FILE.write_text(creds_text, encoding="utf-8")
            ROOT_CREDS_FILE.write_text(creds_text, encoding="utf-8")
            BACKEND_CREDS_FILE.write_text(creds_text, encoding="utf-8")

            # Set file permissions to 0600 (read/write for owner only)
            for path in (BACKEND_SEED_FILE, ROOT_CREDS_FILE, BACKEND_CREDS_FILE):
                os.chmod(path, 0o600)

            print("\n" + "=" * 70)
            print(">>> INITIAL SEED CREDENTIALS GENERATED SUCCESSFULLY <<<")
            print(f"Credentials written to (gitignored):\n  - {BACKEND_SEED_FILE}\n  - {ROOT_CREDS_FILE}")
            print("-" * 70)
            if admin_created:
                print(f"ADMIN: {ADMIN_EMAIL} | Password: {admin_pw}")
            else:
                print(f"ADMIN: {ADMIN_EMAIL} (already exists)")
            if user_created:
                print(f"USER:  {USER_EMAIL} | Password: {user_pw}")
            else:
                print(f"USER:  {USER_EMAIL} (already exists)")
            print("=" * 70 + "\n")
        else:
            print("\n[SEED INFO] Both seed accounts already exist in the database. No changes made.")


async def main() -> None:
    try:
        await seed()
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
