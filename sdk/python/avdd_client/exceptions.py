"""Custom exception hierarchy for AVDD Client SDK."""

from typing import Optional


class AVDDError(Exception):
    """Base exception for all AVDD client errors."""
    pass


class AuthenticationError(AVDDError):
    """Raised when API key is missing, invalid, or revoked (HTTP 401)."""
    pass


class InsufficientCreditsError(AVDDError):
    """Raised when account balance is insufficient for requested operation (HTTP 402)."""

    def __init__(
        self,
        message: str,
        current_balance: Optional[int] = None,
        required_credits: Optional[int] = None,
    ):
        super().__init__(message)
        self.current_balance = current_balance
        self.required_credits = required_credits


class ValidationError(AVDDError):
    """Raised when input validation fails (HTTP 400 or 422)."""
    pass


class ServerError(AVDDError):
    """Raised when server encounters internal error (HTTP 5xx)."""
    pass


class APIError(AVDDError):
    """Generic unhandled API error."""

    def __init__(self, message: str, status_code: int, response_body: str = ""):
        super().__init__(f"[{status_code}] {message}")
        self.status_code = status_code
        self.response_body = response_body
