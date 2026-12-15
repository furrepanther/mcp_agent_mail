from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import migrate_legacy_tealcove_sender as migration  # noqa: E402


def make_database(
    path: Path,
    *,
    count: int = 2,
    malformed_index: int | None = None,
    with_transport_column: bool = True,
) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE projects(id INTEGER PRIMARY KEY, human_key TEXT NOT NULL);
        CREATE TABLE agents(
            id INTEGER PRIMARY KEY, project_id INTEGER NOT NULL, name TEXT NOT NULL,
            program TEXT NOT NULL, model TEXT NOT NULL
        );
        CREATE TABLE messages(
            id INTEGER PRIMARY KEY, project_id INTEGER NOT NULL, sender_id INTEGER NOT NULL,
            subject TEXT NOT NULL, body_md TEXT NOT NULL, ack_required INTEGER NOT NULL DEFAULT 0,
            external_sender_host TEXT, external_sender_name TEXT, external_project_key TEXT
        );
        CREATE TABLE message_recipients(
            message_id INTEGER NOT NULL, agent_id INTEGER NOT NULL, kind TEXT NOT NULL,
            read_ts TEXT, ack_ts TEXT
        );
        CREATE TABLE file_reservations(id INTEGER PRIMARY KEY, agent_id INTEGER);
        INSERT INTO projects VALUES (1, '/home/antigravity');
        INSERT INTO agents VALUES (10, 1, 'PurpleCanyon', 'codex-cli', 'local');
        INSERT INTO agents VALUES (11, 1, 'RoseStone', 'codex-cli', 'primus');
        INSERT INTO agents VALUES (12, 1, 'TealCove', 'agent-mail-link', 'bridge-v1');
        """
    )
    if with_transport_column:
        conn.execute("ALTER TABLE messages ADD COLUMN external_transport_mailbox TEXT")
    for index in range(count):
        body = (
            "notice "
            + str(index)
            + "\n"
            + migration.PROVENANCE_MARKER
            + "\n\nPreserve this body exactly."
        )
        if index == malformed_index:
            body = "body without verifiable author"
        subject = (
            "[work-order:RWO-20261215T000000Z-test-abcdef] test"
            if index == 0
            else f"Service notice {index}"
        )
        conn.execute(
            "INSERT INTO messages(id,project_id,sender_id,subject,body_md,ack_required) VALUES (?,?,?,?,?,0)",
            (100 + index, 1, 12, subject, body),
        )
        conn.execute(
            "INSERT INTO message_recipients(message_id,agent_id,kind,read_ts,ack_ts) VALUES (?,?, 'to', NULL, NULL)",
            (100 + index, 10),
        )
    conn.commit()
    conn.close()


def connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path, isolation_level=None)
    conn.row_factory = sqlite3.Row
    return conn


def test_preflight_is_read_only_and_reports_exact_rows(tmp_path: Path) -> None:
    path = tmp_path / "mail.sqlite3"
    make_database(path)
    conn = connect(path)
    report = migration.inspect_database(conn)
    assert report["status"] == "ready"
    assert report["message_count"] == 2
    assert report["work_order_subject_count"] == 1
    assert report["unread_recipient_count"] == 2
    assert conn.execute("SELECT count(*) FROM agents WHERE name='TealCove'").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM messages WHERE sender_id=12").fetchone()[0] == 2
    conn.close()


def test_preflight_and_transactional_migration_add_missing_transport_column(tmp_path: Path) -> None:
    path = tmp_path / "mail.sqlite3"
    make_database(path, with_transport_column=False)
    conn = connect(path)
    before = migration.inspect_database(conn)
    assert before["status"] == "ready"
    assert before["schema_additions"] == ["external_transport_mailbox TEXT"]
    assert "external_transport_mailbox" not in migration._columns(conn, "messages")

    result = migration.migrate_rows(conn, expected_message_count=2)
    assert result["status"] == "complete"
    assert result["schema_additions_applied"] == ["external_transport_mailbox TEXT"]
    assert "external_transport_mailbox" in migration._columns(conn, "messages")
    assert conn.execute(
        "SELECT count(*) FROM messages WHERE external_transport_mailbox='TealCove'"
    ).fetchone()[0] == 2
    conn.close()


def test_migration_reattributes_without_changing_messages_or_receipts(tmp_path: Path) -> None:
    path = tmp_path / "mail.sqlite3"
    make_database(path)
    conn = connect(path)
    before_bodies = {
        int(row["id"]): row["body_md"]
        for row in conn.execute("SELECT id,body_md FROM messages ORDER BY id")
    }
    result = migration.migrate_rows(conn, expected_message_count=2)
    assert result["status"] == "complete"
    assert result["reattributed_count"] == 2
    assert result["retired_identity_count"] == 1
    assert result["body_digest_before"] == result["body_digest_after"]
    assert conn.execute("SELECT count(*) FROM agents WHERE name='TealCove'").fetchone()[0] == 0
    rows = conn.execute(
        "SELECT m.id,m.body_md,a.name,m.external_sender_host,m.external_sender_name,"
        "m.external_project_key,m.external_transport_mailbox FROM messages m JOIN agents a ON a.id=m.sender_id ORDER BY m.id"
    ).fetchall()
    assert len(rows) == 2
    for row in rows:
        assert row["body_md"] == before_bodies[int(row["id"])]
        assert row["name"] == "RoseStone"
        assert row["external_sender_host"] == "Primus"
        assert row["external_sender_name"] == "RoseStone"
        assert row["external_project_key"] == "/home/antigravity"
        assert row["external_transport_mailbox"] == "TealCove"
    assert conn.execute("SELECT count(*) FROM message_recipients WHERE read_ts IS NULL AND ack_ts IS NULL").fetchone()[0] == 2
    conn.close()


def test_bad_body_or_recipient_blocks_before_any_write(tmp_path: Path) -> None:
    path = tmp_path / "mail.sqlite3"
    make_database(path, malformed_index=1)
    conn = connect(path)
    report = migration.inspect_database(conn)
    assert report["status"] == "blocked"
    assert report["body_provenance_mismatch_count"] == 1
    with pytest.raises(migration.MigrationError, match="preflight failed"):
        migration.migrate_rows(conn, expected_message_count=2)
    assert conn.execute("SELECT count(*) FROM messages WHERE sender_id=12").fetchone()[0] == 2
    assert conn.execute("SELECT count(*) FROM agents WHERE id=12").fetchone()[0] == 1
    conn.close()


def test_wrong_expected_count_rolls_back(tmp_path: Path) -> None:
    path = tmp_path / "mail.sqlite3"
    make_database(path)
    conn = connect(path)
    with pytest.raises(migration.MigrationError, match="expected 1 messages; found 2"):
        migration.migrate_rows(conn, expected_message_count=1)
    assert conn.execute("SELECT count(*) FROM messages WHERE sender_id=12").fetchone()[0] == 2
    assert conn.execute("SELECT count(*) FROM agents WHERE id=12").fetchone()[0] == 1
    conn.close()


def test_already_migrated_state_still_requires_exact_approved_count(tmp_path: Path) -> None:
    path = tmp_path / "mail.sqlite3"
    make_database(path)
    conn = connect(path)
    migration.migrate_rows(conn, expected_message_count=2)
    with pytest.raises(migration.MigrationError, match="already-migrated count"):
        migration.migrate_rows(conn, expected_message_count=1)
    assert conn.execute("SELECT count(*) FROM agents WHERE name='TealCove'").fetchone()[0] == 0
    conn.close()


def test_unrelated_identity_reference_blocks_and_rolls_back(tmp_path: Path) -> None:
    path = tmp_path / "mail.sqlite3"
    make_database(path)
    conn = connect(path)
    conn.execute("INSERT INTO file_reservations(id,agent_id) VALUES (1,12)")
    with pytest.raises(migration.MigrationError, match="references beyond"):
        migration.migrate_rows(conn, expected_message_count=2)
    assert conn.execute("SELECT count(*) FROM agents WHERE id=12").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM messages WHERE sender_id=12").fetchone()[0] == 2
    conn.close()


def test_cli_apply_requires_maintenance_and_creates_protected_backup_and_receipt(tmp_path: Path, capsys) -> None:
    database = tmp_path / "mail.sqlite3"
    make_database(database)
    assert migration.main([str(database), "--apply", "--expected-message-count", "2"]) == 2
    assert "maintenance-confirmed" in capsys.readouterr().err
    assert not (tmp_path / "backup.sqlite3").exists()

    backup = tmp_path / "backup.sqlite3"
    receipt = tmp_path / "receipt.json"
    assert migration.main(
        [
            str(database),
            "--apply",
            "--expected-message-count",
            "2",
            "--maintenance-confirmed",
            "--backup",
            str(backup),
            "--receipt",
            str(receipt),
        ]
    ) == 0
    capsys.readouterr()
    assert backup.exists() and (backup.stat().st_mode & 0o777) == 0o600
    payload = json.loads(receipt.read_text())
    assert payload["status"] == "complete"
    assert payload["result"]["reattributed_count"] == 2
    backup_conn = sqlite3.connect(backup)
    assert backup_conn.execute("SELECT count(*) FROM agents WHERE id=12").fetchone()[0] == 1
    assert backup_conn.execute("SELECT count(*) FROM messages WHERE sender_id=12").fetchone()[0] == 2
    backup_conn.close()
    live = sqlite3.connect(database)
    assert live.execute("SELECT count(*) FROM agents WHERE id=12").fetchone()[0] == 0
    assert live.execute("SELECT count(*) FROM messages WHERE external_sender_name='RoseStone'").fetchone()[0] == 2
    live.close()


def test_existing_pending_receipt_blocks_before_creating_another_backup(tmp_path: Path, capsys) -> None:
    database = tmp_path / "mail.sqlite3"
    make_database(database)
    backup = tmp_path / "backup.sqlite3"
    receipt = tmp_path / "receipt.json"
    receipt.with_name(receipt.name + ".pending").write_text("prior operation needs reconciliation")

    assert migration.main(
        [
            str(database),
            "--apply",
            "--expected-message-count",
            "2",
            "--maintenance-confirmed",
            "--backup",
            str(backup),
            "--receipt",
            str(receipt),
        ]
    ) == 2
    assert "requires reconciliation" in capsys.readouterr().err
    assert not backup.exists()
    live = sqlite3.connect(database)
    assert live.execute("SELECT count(*) FROM messages WHERE sender_id=12").fetchone()[0] == 2
    live.close()


def test_postcommit_receipt_failure_is_reported_as_reconciliation_required(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    database = tmp_path / "mail.sqlite3"
    make_database(database)
    backup = tmp_path / "backup.sqlite3"
    receipt = tmp_path / "receipt.json"
    original_write = migration._write_json_atomic

    def fail_complete_receipt(path: Path, payload: dict[str, object]) -> None:
        if payload.get("status") == "complete":
            raise OSError("simulated receipt filesystem failure")
        original_write(path, payload)

    monkeypatch.setattr(migration, "_write_json_atomic", fail_complete_receipt)
    result = migration.main(
        [
            str(database),
            "--apply",
            "--expected-message-count",
            "2",
            "--maintenance-confirmed",
            "--backup",
            str(backup),
            "--receipt",
            str(receipt),
        ]
    )
    assert result == 3
    error = json.loads(capsys.readouterr().err)
    assert error["status"] == "reconciliation_required"
    assert error["database_committed"] is True
    assert Path(error["pending_receipt"]).exists()
    assert not receipt.exists()
    live = sqlite3.connect(database)
    assert live.execute("SELECT count(*) FROM agents WHERE name='TealCove'").fetchone()[0] == 0
    assert live.execute("SELECT count(*) FROM messages WHERE external_sender_name='RoseStone'").fetchone()[0] == 2
    live.close()
