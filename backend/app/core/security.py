"""Security utilities: Argon2id password hashing, token hashing, and CSRF token generation/verification."""

import hashlib
import hmac
import secrets
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHash, VerificationError, VerifyMismatchError

# Default PasswordHasher uses Argon2id with secure defaults
_ph = PasswordHasher()


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _ph.hash(password)


def verify_password(hashed_password: str, plain_password: str) -> bool:
    """Verify a plaintext password against an Argon2id hash."""
    try:
        return _ph.verify(hashed_password, plain_password)
    except (VerifyMismatchError, InvalidHash, VerificationError):
        return False
    except Exception:
        return False


def generate_random_token(nbytes: int = 32) -> str:
    """Generate a cryptographically secure URL-safe random string."""
    return secrets.token_urlsafe(nbytes)


def hash_token(raw_token: str) -> str:
    """Hash an opaque token (session token, verification token) using SHA-256 for secure storage."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_csrf_token() -> str:
    """Generate a secure random CSRF token."""
    return secrets.token_urlsafe(32)


def verify_csrf_token(provided_csrf: str, expected_csrf: str) -> bool:
    """Constant-time verification of CSRF tokens."""
    if not provided_csrf or not expected_csrf:
        return False
    return hmac.compare_digest(provided_csrf, expected_csrf)
