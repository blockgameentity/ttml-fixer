"""Secure, owner-scoped storage for API bearer tokens.

Only SHA-256 digests of generated high-entropy credentials are persisted.
On POSIX, the database file is created (or tightened) to owner-only mode; on
Windows, its access control inherits from the parent directory. SQLite uses
the rollback journal rather than WAL sidecars.
"""

from __future__ import annotations

import hashlib
import os
import secrets
import sqlite3
import stat
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["ApiTokenStore", "ProvisionedApiToken", "TokenStore"]

_BUSY_TIMEOUT_S = 5.0
_TOKEN_BYTES = 32
_MAX_TOKEN_CHARS = 256
_MAX_OWNER_LENGTH = 256


@dataclass(frozen=True, slots=True)
class ProvisionedApiToken:
    """New token details; the bearer value is deliberately omitted from repr."""

    token_id: str
    owner: str
    token: str = field(repr=False)
    created_at: float


class ApiTokenStore:
    """SQLite-backed token store with no plaintext-token retrieval or listing."""

    def __init__(self, db_path: str | os.PathLike[str]) -> None:
        raw_path = os.fspath(db_path)
        if raw_path == ":memory:":
            raise ValueError("API token storage requires a SQLite file path")
        self._path = Path(raw_path).expanduser()
        if not self._path.name:
            raise ValueError("API token database path must name a file")
        self.db_path = str(self._path)
        self._prepare_db_file()
        self._initialize()

    def provision(self, owner: str) -> ProvisionedApiToken:
        """Create and return a new credential for ``owner`` exactly once."""
        owner = _validate_owner(owner)
        token = secrets.token_urlsafe(_TOKEN_BYTES)
        token_hash = hashlib.sha256(token.encode("ascii")).hexdigest()
        token_id = uuid.uuid4().hex
        created_at = time.time()

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "INSERT INTO api_tokens(token_id, owner, token_hash, created_at) "
                "VALUES (?, ?, ?, ?)",
                (token_id, owner, token_hash, created_at),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

        return ProvisionedApiToken(
            token_id=token_id,
            owner=owner,
            token=token,
            created_at=created_at,
        )

    def revoke(self, token_id: str) -> bool:
        """Revoke a token by its public identifier; return whether it changed."""
        if not _valid_token_id(token_id):
            return False
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.execute(
                "UPDATE api_tokens SET revoked_at = ? "
                "WHERE token_id = ? AND revoked_at IS NULL",
                (time.time(), token_id),
            )
            conn.commit()
            return cursor.rowcount == 1
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def verify(self, token: str) -> str | None:
        """Return the owning identity for an active bearer token, else None."""
        if not isinstance(token, str) or not token or len(token) > _MAX_TOKEN_CHARS:
            return None
        try:
            token_bytes = token.encode("utf-8")
        except UnicodeEncodeError:
            return None
        token_hash = hashlib.sha256(token_bytes).hexdigest()

        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT owner FROM api_tokens "
                "WHERE token_hash = ? AND revoked_at IS NULL",
                (token_hash,),
            ).fetchone()
            return None if row is None else str(row[0])
        finally:
            conn.close()

    def authenticate(self, token: str) -> str | None:
        """Authenticate a bearer value and return its owner identity."""
        return self.verify(token)

    def active_count(self) -> int:
        """Return the number of currently active tokens, without listing them."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COUNT(*) FROM api_tokens WHERE revoked_at IS NULL"
            ).fetchone()
            return int(row[0])
        finally:
            conn.close()

    def _initialize(self) -> None:
        conn = self._connect()
        try:
            conn.execute("PRAGMA journal_mode = DELETE")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_tokens (
                    token_id   TEXT PRIMARY KEY,
                    owner      TEXT NOT NULL,
                    token_hash TEXT NOT NULL UNIQUE,
                    created_at REAL NOT NULL,
                    revoked_at REAL
                )
                """
            )
        finally:
            conn.close()

    def _connect(self) -> sqlite3.Connection:
        self._prepare_db_file()
        conn = sqlite3.connect(
            self.db_path,
            timeout=_BUSY_TIMEOUT_S,
            isolation_level=None,
        )
        conn.execute(f"PRAGMA busy_timeout = {int(_BUSY_TIMEOUT_S * 1000)}")
        conn.execute("PRAGMA synchronous = FULL")
        return conn

    def _prepare_db_file(self) -> None:
        """Ensure the SQLite file exists as a regular, owner-only file."""
        self._path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        flags = os.O_RDWR | os.O_CREAT
        flags |= getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(self._path, flags, 0o600)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("API token database path must be a regular file")
            fchmod = getattr(os, "fchmod", None)
            if fchmod is not None:
                fchmod(fd, 0o600)
            else:  # pragma: no cover - exercised on platforms without fchmod
                os.chmod(self._path, 0o600)
        finally:
            os.close(fd)


def _validate_owner(owner: str) -> str:
    if (
        not isinstance(owner, str)
        or not owner
        or owner != owner.strip()
        or len(owner) > _MAX_OWNER_LENGTH
        or any(ord(char) < 0x20 or ord(char) == 0x7F for char in owner)
    ):
        raise ValueError("owner must be a non-empty identity of at most 256 characters")
    return owner


# Public-mode application code uses the shorter service name.  Keep the
# original descriptive name for the admin command and existing integrations.
TokenStore = ApiTokenStore


def _valid_token_id(token_id: object) -> bool:
    return (
        isinstance(token_id, str)
        and len(token_id) == 32
        and all(char in "0123456789abcdef" for char in token_id)
    )
