"""Authentication dependency for dual API key and session cookie verification."""

from backend.app.core.deps import Principal, get_current_principal, get_current_user, require_admin

__all__ = ["Principal", "get_current_principal", "get_current_user", "require_admin"]
