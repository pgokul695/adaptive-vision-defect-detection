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


API_KEY_PREFIX = "avdd_live_"


def generate_api_key(prefix: str = API_KEY_PREFIX) -> tuple[str, str, str]:
    """Generate a high-entropy prefixed API key.

    Returns:
        tuple of (raw_key, key_prefix_for_ui, key_hash)
        e.g. ("avdd_live_xyz...", "avdd_live_xyz...", sha256_hash)
    """
    random_suffix = secrets.token_urlsafe(32)
    raw_key = f"{prefix}{random_suffix}"
    # UI identification prefix (e.g. 'avdd_live_a1b2...')
    key_prefix = f"{raw_key[:14]}..."
    key_hash = hash_token(raw_key)
    return raw_key, key_prefix, key_hash


def verify_api_key_hash(raw_key: str, expected_hash: str) -> bool:
    """Verify raw API key against stored SHA-256 hash."""
    if not raw_key or not expected_hash:
        return False
    computed_hash = hash_token(raw_key)
    return hmac.compare_digest(computed_hash, expected_hash)
