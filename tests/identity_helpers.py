"""Signed identity headers for tests (mirrors what the Streamlit frontend sends)."""

from backend.identity import sign_owner

TEST_OWNER = "test-owner-0001"


def identity_headers(owner: str = TEST_OWNER) -> dict:
    return {"X-Owner-Id": owner, "X-Owner-Signature": sign_owner(owner)}
