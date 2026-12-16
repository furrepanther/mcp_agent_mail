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
    with_legacy_references: bool = False,
    with_remote_identity: bool = False,
    remote_identity_project: str | None = "",
    link_expires_ts: str = "2000-11-30 13:03:57.345801",
    malformed_reply: bool = False,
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
            thread_id TEXT, topic TEXT, subject TEXT NOT NULL, body_md TEXT NOT NULL, ack_required INTEGER NOT NULL DEFAULT 0,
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
    if with_remote_identity:
        conn.executescript(
            """
            CREATE TABLE agent_mail_remote_identities(
                id INTEGER PRIMARY KEY, host_key TEXT NOT NULL, agent_name TEXT NOT NULL,
                remote_project_key TEXT NOT NULL, program TEXT NOT NULL DEFAULT '',
                model TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'discovered'
            );
            """
        )
        conn.execute(
            "INSERT INTO agent_mail_remote_identities(id,host_key,agent_name,remote_project_key) VALUES (1,'Primus','RoseStone',?)",
            (remote_identity_project,),
        )
    if with_legacy_references:
        conn.executescript(
            """
            CREATE TABLE agent_links(
                id INTEGER PRIMARY KEY, a_project_id INTEGER NOT NULL, a_agent_id INTEGER NOT NULL,
                b_project_id INTEGER NOT NULL, b_agent_id INTEGER NOT NULL, status TEXT NOT NULL,
                reason TEXT NOT NULL, created_ts TEXT NOT NULL, updated_ts TEXT NOT NULL, expires_ts TEXT
            );
            """
        )
        conn.execute(
            "INSERT INTO agent_links VALUES (13,1,12,1,10,'approved',?,?,?,?)",
            (
                "Agent Mail Twin Link cross-system delivery",
                "2026-11-23 13:03:57.345801",
                "2026-11-23 13:03:57.345801",
                link_expires_ts,
            ),
        )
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
    if with_legacy_references:
        reply_body = """Status update
- Work-order assignee/recipient: PurpleCanyon (Datacube)
- Requester/owner: RoseStone (Primus)
- Original Agent Mail transport sender: TealCove
"""
        if malformed_reply:
            reply_body = reply_body.replace("RoseStone (Primus)", "OtherAgent (Primus)")
        conn.execute(
            "INSERT INTO messages(id,project_id,sender_id,thread_id,topic,subject,body_md,ack_required) "
            "VALUES (200,1,10,'18125','cross-system',?,?,0)",
            (
                "Re: [work-order:RWO-20261205T141459Z-resolve-stalled-memory-fabric-update-041eba] "
                "Resolve stalled Memory Fabric update and reconcile goal checkpoint",
                reply_body,
            ),
        )
        conn.execute(
            "INSERT INTO message_recipients(message_id,agent_id,kind,read_ts,ack_ts) VALUES (200,12,'to',NULL,NULL)"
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


def test_preflight_classifies_only_expired_link_and_structured_misroute(tmp_path: Path) -> None:
    path = tmp_path / "mail.sqlite3"
    make_database(path, with_legacy_references=True)
    conn = connect(path)
    report = migration.inspect_database(conn)
    assert report["status"] == "ready"
    assert report["agent_id_references"] == [
        {"table": "agent_links", "column": "a_agent_id", "count": 1},
        {"table": "message_recipients", "column": "agent_id", "count": 1},
        {"table": "messages", "column": "sender_id", "count": 2},
    ]
    assert report["archived_expired_transport_links"][0]["id"] == 13
    assert report["recipient_reassignments"][0]["message_id"] == 200
    assert report["recipient_reassignments"][0]["to_agent_id"] == 11
    assert conn.execute("SELECT agent_id FROM message_recipients WHERE message_id=200").fetchone()[0] == 12
    assert conn.execute("SELECT count(*) FROM agent_links WHERE id=13").fetchone()[0] == 1
    conn.close()


def test_migration_archives_expired_link_and_corrects_only_exact_reply(tmp_path: Path) -> None:
    path = tmp_path / "mail.sqlite3"
    make_database(path, with_legacy_references=True)
    conn = connect(path)
    before_reply = conn.execute("SELECT body_md FROM messages WHERE id=200").fetchone()[0]
    result = migration.migrate_rows(conn, expected_message_count=2)
    assert result["status"] == "complete"
    assert result["recipient_reassignment_count"] == 1
    assert result["archived_expired_transport_links"][0]["id"] == 13
    assert conn.execute("SELECT count(*) FROM agent_links WHERE id=13").fetchone()[0] == 0
    assert tuple(conn.execute(
        "SELECT agent_id,kind,read_ts,ack_ts FROM message_recipients WHERE message_id=200"
    ).fetchone()) == (11, "to", None, None)
    assert conn.execute("SELECT body_md FROM messages WHERE id=200").fetchone()[0] == before_reply
    assert migration._agent_id_references(conn, 12) == []
    assert [tuple(row) for row in conn.execute("PRAGMA foreign_key_check")] == []
    conn.close()


@pytest.mark.parametrize(
    ("link_expires_ts", "malformed_reply"),
    [("2999-11-30 13:03:57.345801", False), ("2000-11-30 13:03:57.345801", True)],
)
def test_unexpired_or_unverifiable_legacy_references_block_without_mutation(
    tmp_path: Path, link_expires_ts: str, malformed_reply: bool
) -> None:
    path = tmp_path / "mail.sqlite3"
    make_database(
        path,
        with_legacy_references=True,
        link_expires_ts=link_expires_ts,
        malformed_reply=malformed_reply,
    )
    conn = connect(path)
    report = migration.inspect_database(conn)
    assert report["status"] == "blocked"
    with pytest.raises(migration.MigrationError, match="preflight failed"):
        migration.migrate_rows(conn, expected_message_count=2)
    assert conn.execute("SELECT count(*) FROM agents WHERE id=12").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM messages WHERE sender_id=12").fetchone()[0] == 2
    assert conn.execute("SELECT agent_id FROM message_recipients WHERE message_id=200").fetchone()[0] == 12
    assert conn.execute("SELECT count(*) FROM agent_links WHERE id=13").fetchone()[0] == 1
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


def test_migration_repairs_only_the_known_blank_remote_owner_project(tmp_path: Path) -> None:
    path = tmp_path / "mail.sqlite3"
    make_database(path, with_remote_identity=True)
    conn = connect(path)

    report = migration.inspect_database(conn)
    assert report["status"] == "ready"
    assert report["remote_identity_project_updates"] == [
        {
            "id": 1,
            "host_key": "Primus",
            "agent_name": "RoseStone",
            "old_project_key": "",
            "new_project_key": "/home/antigravity",
        }
    ]
    result = migration.migrate_rows(conn, expected_message_count=2)
    assert result["status"] == "complete"
    assert result["remote_identity_project_update_count"] == 1
    assert conn.execute("SELECT remote_project_key FROM agent_mail_remote_identities WHERE id=1").fetchone()[0] == "/home/antigravity"
    conn.close()


def test_conflicting_remote_owner_project_blocks_without_mutation(tmp_path: Path) -> None:
    path = tmp_path / "mail.sqlite3"
    make_database(path, with_remote_identity=True, remote_identity_project="/home/other-project")
    conn = connect(path)
    report = migration.inspect_database(conn)
    assert report["status"] == "blocked"
    assert any("conflicting project key" in item for item in report["errors"])
    with pytest.raises(migration.MigrationError, match="preflight failed"):
        migration.migrate_rows(conn, expected_message_count=2)
    assert conn.execute("SELECT remote_project_key FROM agent_mail_remote_identities WHERE id=1").fetchone()[0] == "/home/other-project"
    assert conn.execute("SELECT count(*) FROM messages WHERE sender_id=12").fetchone()[0] == 2
    conn.close()


def test_idempotent_repair_updates_remote_project_after_messages_were_migrated(tmp_path: Path) -> None:
    path = tmp_path / "mail.sqlite3"
    make_database(path, with_remote_identity=True)
    conn = connect(path)
    conn.execute(
        "UPDATE messages SET sender_id=11,external_sender_host='Primus',external_sender_name='RoseStone',"
        "external_project_key='/home/antigravity',external_transport_mailbox='TealCove'"
    )
    conn.execute("DELETE FROM agents WHERE id=12")
    conn.commit()

    report = migration.inspect_database(conn)
    assert report["status"] == "ready"
    result = migration.migrate_rows(conn, expected_message_count=2)
    assert result["status"] == "complete"
    assert result["reattributed_count"] == 0
    assert result["remote_identity_project_update_count"] == 1
    assert conn.execute("SELECT remote_project_key FROM agent_mail_remote_identities WHERE id=1").fetchone()[0] == "/home/antigravity"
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
    with pytest.raises(migration.MigrationError, match="unclassified local identity references"):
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
