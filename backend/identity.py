"""
Identity headers signed by the frontend.

The frontend derives an opaque owner id (a hash of the SSO subject, or a random guest id) and signs
it with FRONTEND_SIGNING_SECRET. The backend accepts an owner only when the signature verifies, so a
caller that can reach the API cannot impersonate another user by inventing an id.
"""

import hashlib
import hmac
import logging
import re

from config import settings

OWNER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,128}$")
_DEV_SECRET = b"development-only-insecure-signing-secret"
_warned = False
logger = logging.getLogger(__name__)


def signing_key() -> bytes:
    secret = settings.frontend_signing_secret.get_secret_value()
    if secret:
        return secret.encode("utf-8")
    if settings.app_env == "production":
        raise RuntimeError("FRONTEND_SIGNING_SECRET is required in production.")
    global _warned
    if not _warned:
        logger.warning("FRONTEND_SIGNING_SECRET is not set; using a development-only key.")
        _warned = True
    return _DEV_SECRET


def sign_owner(owner_id: str) -> str:
    return hmac.new(signing_key(), owner_id.encode("utf-8"), hashlib.sha256).hexdigest()


def verify_owner(owner_id: str, signature: str) -> bool:
    if not OWNER_ID_RE.match(owner_id or "") or not signature:
        return False
    return hmac.compare_digest(sign_owner(owner_id), signature)
