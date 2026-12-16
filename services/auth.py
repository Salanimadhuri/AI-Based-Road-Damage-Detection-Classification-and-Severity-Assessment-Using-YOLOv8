"""Password hashing and authentication helpers."""

from __future__ import annotations

import hashlib
import hmac
import secrets

PBKDF2_ITERATIONS = 200_000
HASH_PREFIX = "pbkdf2_sha256$"


def is_hashed_password(stored_password: str | None) -> bool:
    """Return True when the stored password uses our PBKDF2 format."""
    if not stored_password:
        return False
    parts = stored_password.split("$")
    return len(parts) == 4 and stored_password.startswith(HASH_PREFIX)


def hash_password(password: str, salt: str | None = None, iterations: int = PBKDF2_ITERATIONS) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a random salt."""
    if not password:
        raise ValueError("Password cannot be empty.")
    salt_hex = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_hex.encode("utf-8"),
        iterations,
    ).hex()
    return f"pbkdf2_sha256${iterations}${salt_hex}${digest}"


def verify_password(plain_password: str, stored_password: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 hash (or legacy plaintext)."""
    if not stored_password or plain_password is None:
        return False

    if is_hashed_password(stored_password):
        try:
            _, iter_str, salt_hex, expected_hex = stored_password.split("$", 3)
            iterations = int(iter_str)
            computed_hex = hashlib.pbkdf2_hmac(
                "sha256",
                plain_password.encode("utf-8"),
                salt_hex.encode("utf-8"),
                iterations,
            ).hex()
            return hmac.compare_digest(computed_hex, expected_hex)
        except (ValueError, TypeError):
            return False

    # Fallback for any un-migrated plaintext value
    return hmac.compare_digest(plain_password, stored_password)
