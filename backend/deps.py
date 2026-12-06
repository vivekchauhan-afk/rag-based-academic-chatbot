"""FastAPI dependencies: verified owner, rate limits, and admin access."""

import hmac
from typing import Optional

from fastapi import Depends, HTTPException, Header, Request

from backend.identity import verify_owner
from backend.state import get_store
from config import settings


def client_ip(request: Request) -> str:
    if settings.trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _check(bucket: str, limit: int) -> None:
    if not get_store().hit_rate_limit(bucket, limit, window_seconds=60):
        raise HTTPException(status_code=429, detail="Too many requests. Please wait a minute and try again.")


def ip_rate_limit(bucket: str, limit_attr: str = "rate_limit_per_minute"):
    """Rate limit per client IP for endpoints that do not need an identity."""

    def _dependency(request: Request) -> None:
        _check(f"{bucket}:ip:{client_ip(request)}", getattr(settings, limit_attr))

    return _dependency


def current_owner(
    request: Request,
    x_owner_id: Optional[str] = Header(default=None),
    x_owner_signature: Optional[str] = Header(default=None),
) -> str:
    """Verified owner id. Rejects requests whose identity signature does not match."""
    if not x_owner_id or not verify_owner(x_owner_id, x_owner_signature or ""):
        raise HTTPException(status_code=401, detail="A signed identity is required.")
    return x_owner_id


def owner_rate_limited(request: Request, owner: str = Depends(current_owner)) -> str:
    """Verified owner, limited per owner (fair behind campus NAT) and with a generous per-IP ceiling
    (anonymous identities are cheap to create, so the IP ceiling bounds abuse)."""
    _check(f"owner:{owner}", settings.owner_rate_limit_per_minute)
    _check(f"chat:ip:{client_ip(request)}", settings.chat_ip_rate_limit_per_minute)
    return owner


def require_admin(x_admin_token: Optional[str] = Header(default=None)) -> None:
    """Admin endpoints are disabled unless ADMIN_TOKEN is configured and matches the header."""
    expected = settings.admin_token.get_secret_value()
    if not expected or not x_admin_token or not hmac.compare_digest(x_admin_token, expected):
        raise HTTPException(status_code=403, detail="Forbidden.")
