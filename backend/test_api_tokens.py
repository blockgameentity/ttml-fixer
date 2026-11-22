"""Offline regression tests for owner-scoped API bearer tokens."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sqlite3
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from test_support.guard import guard_offline
from ttml_fixer.services.api_tokens import ApiTokenStore, TokenStore

pytestmark = pytest.mark.usefixtures("offline_guard")


def _json_output(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pytest.fail("admin command did not emit valid JSON")


def test_tokens_are_hashed_owner_scoped_revocable_and_file_private(tmp_path: Path):
    db_path = tmp_path / "private" / "api-tokens.sqlite3"
    store = ApiTokenStore(db_path)

    first = store.provision("alice")
    second = store.provision("bob")
    assert first.token != second.token, "token generation repeated a bearer value"
    assert re.fullmatch(r"[A-Za-z0-9_-]{43}", first.token), (
        "unexpected token encoding"
    )
    assert first.token not in repr(first), "token appeared in the credential repr"
    first_owner = store.verify(first.token)
    second_owner = store.verify(second.token)
    assert first_owner == "alice", "first token resolved to the wrong owner"
    assert second_owner == "bob", "second token resolved to the wrong owner"
    authenticated_owner = store.authenticate(first.token)
    assert authenticated_owner == "alice", "authenticate did not resolve owner"
    assert store.verify("not-a-token") is None
    assert store.active_count() == 2
    assert TokenStore is ApiTokenStore

    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "delete"
        columns = {row[1] for row in conn.execute("PRAGMA table_info(api_tokens)")}
        assert "token" not in columns
        assert "token_hash" in columns
        rows = {
            row[0]: row
            for row in conn.execute(
                "SELECT token_id, owner, token_hash, revoked_at FROM api_tokens"
            ).fetchall()
        }
    first_digest = hashlib.sha256(first.token.encode("utf-8")).hexdigest()
    second_digest = hashlib.sha256(second.token.encode("utf-8")).hexdigest()
    assert rows[first.token_id][2] == first_digest, "first token hash mismatch"
    assert rows[second.token_id][2] == second_digest, "second token hash mismatch"
    assert first.token.encode("utf-8") not in db_path.read_bytes(), (
        "plaintext bearer value was persisted"
    )

    if os.name == "posix":
        assert stat.S_IMODE(db_path.stat().st_mode) == 0o600

    assert store.revoke(first.token_id) is True
    revoked_owner = store.verify(first.token)
    assert revoked_owner is None, "revoked bearer value still authenticated"
    assert store.revoke(first.token_id) is False
    second_owner = store.verify(second.token)
    assert second_owner == "bob", "second active token stopped authenticating"
    assert store.active_count() == 1
    # A bearer value is not a public token ID and cannot be revoked as one.
    assert store.revoke(first.token) is False, "bearer value was accepted as a token ID"


def test_owner_validation_rejects_ambiguous_identities(tmp_path: Path):
    store = ApiTokenStore(tmp_path / "tokens.sqlite3")
    for owner in ("", "  ", " alice", "alice ", "alice\n", "x" * 257):
        with pytest.raises(ValueError):
            store.provision(owner)


def test_admin_provisions_once_and_never_lists_or_revokes_bearer_value(
    tmp_path: Path,
):
    from ttml_fixer import admin

    token_db = tmp_path / "api-tokens.sqlite3"
    jobs_db = tmp_path / "jobs.sqlite3"
    output = io.StringIO()
    result = admin.main(
        [
            "--db",
            str(jobs_db),
            "--api-token-db",
            str(token_db),
            "--json",
            "token-provision",
            "--owner",
            "alice",
        ],
        stdout=output,
    )
    assert result == 0
    provisioned = _json_output(output.getvalue())
    token = provisioned["token"]
    token_id = provisioned["token_id"]
    assert provisioned["owner"] == "alice"
    token_occurrences = output.getvalue().count(token)
    assert token_occurrences == 1, "provisioned token must appear exactly once"
    authenticated_owner = ApiTokenStore(token_db).verify(token)
    assert authenticated_owner == "alice", "provisioned token did not verify"

    for command in ("status", "jobs"):
        output = io.StringIO()
        assert admin.main(
            ["--db", str(jobs_db), "--json", command], stdout=output
        ) == 0
        exposed = token in output.getvalue()
        assert not exposed, f"{command} exposed a bearer token"

    output = io.StringIO()
    assert admin.main(
        [
            "--db",
            str(jobs_db),
            "--api-token-db",
            str(token_db),
            "--json",
            "token-revoke",
            "--token-id",
            token_id,
        ],
        stdout=output,
    ) == 0
    assert json.loads(output.getvalue()) == {"revoked": True}
    exposed = token in output.getvalue()
    assert not exposed, "revoke output exposed a bearer token"
    revoked_owner = ApiTokenStore(token_db).verify(token)
    assert revoked_owner is None, "revoked token still authenticated"


def test_admin_token_database_uses_environment_path(tmp_path: Path, monkeypatch):
    from ttml_fixer import admin

    token_db = tmp_path / "from-env.sqlite3"
    monkeypatch.setenv("TTML_FIXER_API_TOKEN_DB", str(token_db))
    output = io.StringIO()
    assert admin.main(
        [
            "--db",
            str(tmp_path / "jobs.sqlite3"),
            "--json",
            "token-provision",
            "--owner",
            "env-user",
        ],
        stdout=output,
    ) == 0
    assert token_db.exists()
    provisioned = _json_output(output.getvalue())
    authenticated_owner = ApiTokenStore(token_db).verify(provisioned["token"])
    assert authenticated_owner == "env-user", (
        "environment-selected DB did not verify token"
    )


def test_admin_commands_remain_offline_and_model_free(tmp_path: Path):
    torch_was_loaded = "torch" in sys.modules
    from ttml_fixer import admin

    out = io.StringIO()
    with guard_offline():
        assert admin.main(
            [
                "--api-token-db",
                str(tmp_path / "tokens.sqlite3"),
                "token-provision",
                "--owner",
                "offline-user",
            ],
            stdout=out,
        ) == 0
    assert ("torch" in sys.modules) is torch_was_loaded
