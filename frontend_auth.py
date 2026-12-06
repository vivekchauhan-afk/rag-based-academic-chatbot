"""Frontend identity: campus SSO (Streamlit OIDC) in production, per-session guest identity otherwise."""

import hashlib
import uuid
from typing import Dict

import streamlit as st

from backend.identity import sign_owner
from config import settings


def is_sso_enabled() -> bool:
    return settings.auth_mode == "oidc"


def is_signed_in() -> bool:
    """True when SSO is enabled and the user has completed login."""
    if not is_sso_enabled():
        return True
    try:
        return bool(st.user.is_logged_in)
    except Exception:
        return False


def current_owner_id() -> str:
    """Opaque, stable identifier for the caller. Raw e-mail or names are never sent to the backend."""
    if is_sso_enabled() and is_signed_in():
        subject = getattr(st.user, "sub", None) or getattr(st.user, "email", None) or ""
        if subject:
            digest = hashlib.sha256(f"sso:{subject}".encode("utf-8")).hexdigest()
            return "sso-" + digest[:40]
    # Guest: one identity per browser session (history is kept for the session only).
    if "guest_owner_id" not in st.session_state:
        st.session_state.guest_owner_id = "guest-" + uuid.uuid4().hex
    return st.session_state.guest_owner_id


def identity_headers() -> Dict[str, str]:
    owner = current_owner_id()
    return {"X-Owner-Id": owner, "X-Owner-Signature": sign_owner(owner)}
