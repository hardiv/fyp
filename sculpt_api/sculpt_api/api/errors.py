"""Implements Part II §4.5 HTTP error mapping for API contract violations."""

from __future__ import annotations

from fastapi import HTTPException


class UnknownSessionItemError(ValueError):
    """Raised when session_progress references an item absent from plan."""


def to_http_error(exc: Exception) -> HTTPException:
    """Map domain errors to API status codes."""
    if isinstance(exc, UnknownSessionItemError):
        return HTTPException(status_code=422, detail=str(exc))
    return HTTPException(status_code=500, detail="internal server error")
