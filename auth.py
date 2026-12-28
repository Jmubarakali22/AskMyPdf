"""User authentication module for AskMyPDF using SQLite and scrypt hashing.

Stores user accounts in the project's SQLite database (`database/chat_history.db`)
with per-user random salts and constant-time password verification via
Python's standard library (`hashlib.scrypt` + `hmac.compare_digest`).
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

DATABASE_DIR = Path("database")
DEFAULT_DB_PATH = DATABASE_DIR / "chat_history.db"

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
MIN_PASSWORD_LENGTH = 6
SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SALT_BYTES = 16


def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    """Hash a plaintext password using scrypt and return `salt_hex$hash_hex`."""
    raw_salt = salt if salt is not None else os.urandom(SALT_BYTES)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=raw_salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
    )
    return f"{raw_salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored `salt_hex$hash_hex` digest."""
    try:
        salt_hex, expected_hex = stored_hash.split("$", 1)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(expected_hex)
    except (ValueError, AttributeError):
        return False

    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
    )
    return hmac.compare_digest(derived, expected)


def normalize_email(email: str) -> str:
    """Normalize email addresses consistently for lookup and storage."""
    return (email or "").strip().lower()


def validate_signup_fields(
    full_name: str,
    email: str,
    password: str,
    confirm_password: str,
) -> Optional[str]:
    """Validate signup fields and return a user-friendly error message or None."""
    name = (full_name or "").strip()
    norm_email = normalize_email(email)

    if len(name) < 2:
        return "Please enter your full name (at least 2 characters)."
    if len(name) > 60:
        return "Full name must be 60 characters or fewer."
    if not norm_email or not EMAIL_REGEX.match(norm_email):
        return "Please enter a valid email address."
    if len(password or "") < MIN_PASSWORD_LENGTH:
        return f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
    if password != confirm_password:
        return "Passwords do not match. Please re-enter them."
    return None


class AuthManager:
    """SQLite-backed user registration and authentication manager."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_users_email
                    ON users (email);
                """
            )

    def count_users(self) -> int:
        """Return total number of registered user accounts."""
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])

    def get_user_by_id(self, user_id: str) -> Optional[Dict]:
        """Fetch public user profile fields by ID (never includes password hash)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, full_name, email, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        return dict(row) if row else None

    def register_user(
        self,
        full_name: str,
        email: str,
        password: str,
        confirm_password: str,
    ) -> Tuple[bool, str, Optional[Dict]]:
        """Validate and create a new user account.

        Returns:
            (success, message, user_dict_or_none)
        """
        validation_error = validate_signup_fields(full_name, email, password, confirm_password)
        if validation_error:
            return False, validation_error, None

        clean_name = full_name.strip()
        norm_email = normalize_email(email)
        user_id = uuid.uuid4().hex[:12]
        now = datetime.now().isoformat(timespec="seconds")
        pw_hash = hash_password(password)

        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO users (id, full_name, email, password_hash, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (user_id, clean_name, norm_email, pw_hash, now),
                )
        except sqlite3.IntegrityError:
            return False, "An account with this email already exists. Please sign in instead.", None

        user = {
            "id": user_id,
            "full_name": clean_name,
            "email": norm_email,
            "created_at": now,
        }
        return True, f"Account created! Welcome to AskMyPDF, {clean_name}.", user

    def authenticate_user(
        self,
        email: str,
        password: str,
    ) -> Tuple[bool, str, Optional[Dict]]:
        """Verify email and password against stored credentials.

        Returns:
            (success, message, user_dict_or_none)
        """
        norm_email = normalize_email(email)
        if not norm_email or not password:
            return False, "Please enter both your email address and password.", None

        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, full_name, email, password_hash, created_at
                FROM users
                WHERE email = ?
                """,
                (norm_email,),
            ).fetchone()

        if row is None or not verify_password(password, row["password_hash"]):
            return False, "Invalid email or password. Please try again.", None

        user = {
            "id": row["id"],
            "full_name": row["full_name"],
            "email": row["email"],
            "created_at": row["created_at"],
        }
        return True, f"Welcome back, {row['full_name']}!", user
