#!/usr/bin/env python3
"""Safely reattribute legacy TealCove bridge rows to their RoseStone author.

Dry-run is the default. Applying the migration requires a maintenance-window
assertion, an exact expected row count, and a protected SQLite backup. Message
bodies, IDs, recipient rows, timestamps, and read/ack state are preserved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


CANONICAL_PROJECT = "/home/antigravity"
TRANSPORT_NAME = "TealCove"
AUTHOR_NAME = "RoseStone"
RECIPIENT_NAME = "PurpleCanyon"
SOURCE_HOST = "Primus"
PROVENANCE_MARKER = (
    "Cross-system request from Primus agent `RoseStone` to `PurpleCanyon`."
)
EXPECTED_TRANSPORT_PROGRAM = "agent-mail-link"
EXPECTED_TRANSPORT_MODEL = "bridge-v1"
EXPECTED_LINK_REASON = "Agent Mail Twin Link cross-system delivery"
EXPECTED_MISROUTED_FIELDS = (
    "Work-order assignee/recipient: PurpleCanyon (Datacube)",
    "Requester/owner: RoseStone (Primus)",
    "Original Agent Mail transport sender: TealCove",
)


class MigrationError(RuntimeError):
    """The database does not satisfy the closed migration contract."""


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    quoted = '"' + table.replace('"', '""') + '"'
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({quoted})")}


def _table_names(conn: sqlite3.Connection) -> list[str]:
    return [
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]


def _identity_rows(
    conn: sqlite3.Connection,
    *,
    name: str,
    project_id: int,
) -> list[sqlite3.Row]:
    return list(
        conn.execute(
            "SELECT id, name, project_id, program, model FROM agents "
            "WHERE project_id=? AND lower(name)=lower(?) ORDER BY id",
            (project_id, name),
        )
    )


def _agent_id_references(conn: sqlite3.Connection, agent_id: int) -> list[dict[str, Any]]:
    """Find remaining local agent-ID references by schema column names."""
    references: list[dict[str, Any]] = []
    for table in _table_names(conn):
        if table == "agents":
            continue
        columns = _columns(conn, table)
        candidates = {
            col
            for col in columns
            if col == "sender_id"
            or col == "agent_id"
            or col.endswith("_agent_id")
        }
        for column in sorted(candidates):
            qt = '"' + table.replace('"', '""') + '"'
            qc = '"' + column.replace('"', '""') + '"'
            count = int(
                conn.execute(f"SELECT count(*) FROM {qt} WHERE {qc}=?", (agent_id,)).fetchone()[0]
            )
            if count:
                references.append({"table": table, "column": column, "count": count})
    return references


def _expired_transport_links(
    conn: sqlite3.Connection, *, project_id: int, transport_id: int, recipient_id: int
) -> tuple[list[dict[str, Any]], list[str]]:
    """Classify only the known expired transport-to-owner link for archival."""
    if "agent_links" not in _table_names(conn):
        return [], []
    required = {
        "id", "a_project_id", "a_agent_id", "b_project_id", "b_agent_id",
        "status", "reason", "created_ts", "updated_ts", "expires_ts",
    }
    if not required.issubset(_columns(conn, "agent_links")):
        return [], ["agent_links has an unknown schema; transport references cannot be classified"]
    rows = list(
        conn.execute(
            "SELECT id,a_project_id,a_agent_id,b_project_id,b_agent_id,status,reason,created_ts,updated_ts,expires_ts "
            "FROM agent_links WHERE a_agent_id=? OR b_agent_id=? ORDER BY id",
            (transport_id, transport_id),
        )
    )
    if not rows:
        return [], []
    if len(rows) != 1:
        return [], [f"expected at most one legacy transport link; found {len(rows)}"]
    row = dict(rows[0])
    try:
        expires = datetime.fromisoformat(str(row["expires_ts"]).replace("Z", "+00:00"))
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return [], ["legacy transport link has no parseable expiry; it cannot be archived safely"]
    exact = (
        int(row["a_project_id"]) == project_id
        and int(row["a_agent_id"]) == transport_id
        and int(row["b_project_id"]) == project_id
        and int(row["b_agent_id"]) == recipient_id
        and str(row["status"]) == "approved"
        and str(row["reason"]) == EXPECTED_LINK_REASON
        and expires < datetime.now(timezone.utc)
    )
    if not exact:
        return [], ["TealCove is referenced by a link that is not the exact known expired transport approval"]
    return [row], []


def _misrouted_transport_replies(
    conn: sqlite3.Connection,
    *,
    project_id: int,
    transport_id: int,
    expected_sender_id: int,
    new_recipient_id: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Find only structured cross-system work-order replies addressed to TealCove."""
    if "message_recipients" not in _table_names(conn):
        return [], []
    recipient_rows = list(
        conn.execute(
            "SELECT mr.message_id,mr.agent_id,mr.kind,mr.read_ts,mr.ack_ts,"
            "m.project_id,m.sender_id,m.topic,m.subject,m.body_md,m.thread_id "
            "FROM message_recipients mr JOIN messages m ON m.id=mr.message_id "
            "WHERE mr.agent_id=? ORDER BY mr.message_id",
            (transport_id,),
        )
    )
    if not recipient_rows:
        return [], []
    remediations: list[dict[str, Any]] = []
    errors: list[str] = []
    for row in recipient_rows:
        body_lines = [line.strip().removeprefix("- ") for line in str(row["body_md"] or "").splitlines()]
        subject = str(row["subject"] or "")
        exact = (
            int(row["project_id"]) == project_id
            and int(row["sender_id"]) == expected_sender_id
            and str(row["topic"] or "") == "cross-system"
            and str(row["kind"]) == "to"
            and subject.startswith("Re: [work-order:")
            and re.search(r"\[work-order:RWO-\d{8}T\d{6}Z-[A-Za-z0-9-]+-[A-Fa-f0-9]{6,}\]", subject) is not None
            and all(body_lines.count(field) == 1 for field in EXPECTED_MISROUTED_FIELDS)
        )
        if not exact:
            errors.append(
                f"message recipient reference {int(row['message_id'])} is not the exact structured cross-system reply"
            )
            continue
        duplicate = conn.execute(
            "SELECT 1 FROM message_recipients WHERE message_id=? AND agent_id=?",
            (int(row["message_id"]), new_recipient_id),
        ).fetchone()
        if duplicate:
            errors.append(f"message {int(row['message_id'])} already has a PurpleCanyon recipient")
            continue
        remediations.append(
            {
                "message_id": int(row["message_id"]),
                "from_agent_id": int(row["agent_id"]),
                "to_agent_id": new_recipient_id,
                "kind": str(row["kind"]),
                "read_ts": row["read_ts"],
                "ack_ts": row["ack_ts"],
                "thread_id": row["thread_id"],
                "subject": subject,
                "body_sha256": hashlib.sha256(str(row["body_md"] or "").encode("utf-8")).hexdigest(),
            }
        )
    return remediations, errors


def _remote_owner_project_updates(conn: sqlite3.Connection) -> tuple[list[dict[str, Any]], list[str]]:
    """Classify only the known Primus/RoseStone remote identity project drift."""
    if "agent_mail_remote_identities" not in _table_names(conn):
        return [], []
    required = {"id", "host_key", "agent_name", "remote_project_key"}
    if not required.issubset(_columns(conn, "agent_mail_remote_identities")):
        return [], ["remote identity table has an unknown schema; canonical project cannot be verified"]
    rows = list(
        conn.execute(
            "SELECT id,host_key,agent_name,remote_project_key FROM agent_mail_remote_identities "
            "WHERE lower(host_key)=lower(?) AND lower(agent_name)=lower(?) ORDER BY id",
            (SOURCE_HOST, AUTHOR_NAME),
        )
    )
    if len(rows) > 1:
        return [], [f"expected at most one Primus/RoseStone remote identity; found {len(rows)}"]
    if not rows:
        return [], []
    row = rows[0]
    raw_current = row["remote_project_key"]
    current = "" if raw_current is None else str(raw_current)
    if current == CANONICAL_PROJECT:
        return [], []
    if not current or current.casefold() == CANONICAL_PROJECT.casefold():
        return [
            {
                "id": int(row["id"]),
                "host_key": str(row["host_key"]),
                "agent_name": str(row["agent_name"]),
                "old_project_key": raw_current,
                "new_project_key": CANONICAL_PROJECT,
            }
        ], []
    return [], [
        "Primus/RoseStone remote identity has a conflicting project key; "
        "only blank or case-drifted canonical-home keys are repairable"
    ]


def _apply_remote_owner_project_updates(
    conn: sqlite3.Connection, updates: list[dict[str, Any]]
) -> int:
    for item in updates:
        result = conn.execute(
            "UPDATE agent_mail_remote_identities SET remote_project_key=? "
            "WHERE id=? AND lower(host_key)=lower(?) AND lower(agent_name)=lower(?) "
            "AND remote_project_key IS ?",
            (
                item["new_project_key"],
                int(item["id"]),
                item["host_key"],
                item["agent_name"],
                item["old_project_key"],
            ),
        )
        if result.rowcount != 1:
            raise MigrationError(
                f"updated {result.rowcount} Primus/RoseStone project rows; expected 1"
            )
        verified = conn.execute(
            "SELECT remote_project_key FROM agent_mail_remote_identities WHERE id=?",
            (int(item["id"]),),
        ).fetchone()
        if verified is None or str(verified[0] or "") != CANONICAL_PROJECT:
            raise MigrationError("Primus/RoseStone canonical project update did not verify")
    return len(updates)


def inspect_database(conn: sqlite3.Connection) -> dict[str, Any]:
    """Return a non-mutating, body-free preflight report."""
    conn.row_factory = sqlite3.Row
    required_tables = {"projects", "agents", "messages", "message_recipients"}
    missing_tables = sorted(required_tables - set(_table_names(conn)))
    if missing_tables:
        return {"status": "blocked", "errors": [f"missing tables: {', '.join(missing_tables)}"]}

    required_message_columns = {
        "id",
        "project_id",
        "sender_id",
        "subject",
        "body_md",
        "ack_required",
        "external_sender_host",
        "external_sender_name",
        "external_project_key",
    }
    message_columns = _columns(conn, "messages")
    missing_columns = sorted(required_message_columns - message_columns)
    if missing_columns:
        return {
            "status": "blocked",
            "errors": [f"messages table lacks required columns: {', '.join(missing_columns)}"],
        }

    errors: list[str] = []
    projects = list(
        conn.execute("SELECT id FROM projects WHERE human_key=? ORDER BY id", (CANONICAL_PROJECT,))
    )
    if len(projects) != 1:
        return {
            "status": "blocked",
            "errors": [f"expected one canonical project row; found {len(projects)}"],
        }
    project_id = int(projects[0][0])
    remote_project_updates, remote_project_errors = _remote_owner_project_updates(conn)
    errors.extend(remote_project_errors)
    transport_rows = _identity_rows(conn, name=TRANSPORT_NAME, project_id=project_id)
    all_transport_rows = list(
        conn.execute("SELECT id, project_id, program, model FROM agents WHERE lower(name)=lower(?)", (TRANSPORT_NAME,))
    )

    if not transport_rows:
        if "external_transport_mailbox" not in message_columns:
            return {
                "status": "blocked",
                "project": CANONICAL_PROJECT,
                "message_count": 0,
                "errors": [
                    "transport identity is absent and the transport metadata column is unavailable; "
                    "prior migration cannot be verified"
                ],
            }
        migrated = int(
            conn.execute(
                "SELECT count(*) FROM messages WHERE project_id=? AND lower(coalesce(external_transport_mailbox,''))=lower(?) "
                "AND lower(coalesce(external_sender_name,''))=lower(?) AND lower(coalesce(external_sender_host,''))=lower(?)",
                (project_id, TRANSPORT_NAME, AUTHOR_NAME, SOURCE_HOST),
            ).fetchone()[0]
        )
        if not all_transport_rows and migrated:
            if errors:
                return {
                    "status": "blocked",
                    "project": CANONICAL_PROJECT,
                    "message_count": migrated,
                    "remote_identity_project_updates": remote_project_updates,
                    "errors": errors,
                }
            return {
                "status": "ready" if remote_project_updates else "already_migrated",
                "project": CANONICAL_PROJECT,
                "message_count": migrated,
                "remote_identity_project_updates": remote_project_updates,
                "errors": [],
            }
        return {
            "status": "blocked",
            "project": CANONICAL_PROJECT,
            "message_count": 0,
            "errors": ["transport identity is absent but no complete prior migration is verifiable"],
        }

    if len(transport_rows) != 1:
        errors.append(f"expected one TealCove identity in canonical project; found {len(transport_rows)}")
    if len(all_transport_rows) != 1:
        errors.append(f"expected one TealCove identity in the database; found {len(all_transport_rows)}")
    transport = transport_rows[0]
    transport_id = int(transport["id"])
    if str(transport["program"] or "") != EXPECTED_TRANSPORT_PROGRAM:
        errors.append("TealCove program does not match the known bridge transport identity")
    if str(transport["model"] or "") != EXPECTED_TRANSPORT_MODEL:
        errors.append("TealCove model does not match the known bridge transport identity")

    owner_rows = _identity_rows(conn, name=AUTHOR_NAME, project_id=project_id)
    if len(owner_rows) != 1:
        errors.append(f"expected one RoseStone author identity in canonical project; found {len(owner_rows)}")
        owner_id = None
    else:
        owner_id = int(owner_rows[0]["id"])
    recipient_rows = _identity_rows(conn, name=RECIPIENT_NAME, project_id=project_id)
    if len(recipient_rows) != 1:
        errors.append(f"expected one PurpleCanyon recipient identity in canonical project; found {len(recipient_rows)}")
        recipient_id = None
    else:
        recipient_id = int(recipient_rows[0]["id"])

    metadata_columns = [
        "external_sender_host",
        "external_sender_name",
        "external_project_key",
    ]
    if "external_transport_mailbox" in message_columns:
        metadata_columns.append("external_transport_mailbox")
    messages = list(
        conn.execute(
            "SELECT id, subject, body_md, " + ", ".join(metadata_columns) + " "
            "FROM messages WHERE project_id=? AND sender_id=? ORDER BY id",
            (project_id, transport_id),
        )
    )
    message_ids = [int(row["id"]) for row in messages]
    body_mismatches = 0
    metadata_conflicts = 0
    for row in messages:
        body = str(row["body_md"] or "")
        if PROVENANCE_MARKER not in body:
            body_mismatches += 1
        expected_values = {
            "external_sender_host": SOURCE_HOST,
            "external_sender_name": AUTHOR_NAME,
            "external_project_key": CANONICAL_PROJECT,
        }
        if "external_transport_mailbox" in message_columns:
            expected_values["external_transport_mailbox"] = TRANSPORT_NAME
        if any(row[key] not in (None, "", value) for key, value in expected_values.items()):
            metadata_conflicts += 1
    if body_mismatches:
        errors.append(f"{body_mismatches} message bodies lack the exact canonical provenance marker")
    if metadata_conflicts:
        errors.append(f"{metadata_conflicts} messages contain conflicting external-sender metadata")

    recipient_mismatches = 0
    for message_id in message_ids:
        recipients = list(
            conn.execute(
                "SELECT a.name, mr.kind FROM message_recipients mr JOIN agents a ON a.id=mr.agent_id "
                "WHERE mr.message_id=? ORDER BY a.name, mr.kind",
                (message_id,),
            )
        )
        if len(recipients) != 1 or str(recipients[0]["name"]) != RECIPIENT_NAME or str(recipients[0]["kind"]) != "to":
            recipient_mismatches += 1
    if recipient_mismatches:
        errors.append(f"{recipient_mismatches} messages do not have exactly one PurpleCanyon `to` recipient")

    remote_identity_conflicts = 0
    if "agent_mail_remote_identities" in _table_names(conn):
        remote_cols = _columns(conn, "agent_mail_remote_identities")
        if "agent_name" in remote_cols:
            remote_identity_conflicts = int(
                conn.execute(
                    "SELECT count(*) FROM agent_mail_remote_identities WHERE lower(agent_name)=lower(?)",
                    (TRANSPORT_NAME,),
                ).fetchone()[0]
            )
            if remote_identity_conflicts:
                errors.append(f"{remote_identity_conflicts} remote-identity records still name TealCove")

    references = _agent_id_references(conn, transport_id)
    link_archives: list[dict[str, Any]] = []
    recipient_reassignments: list[dict[str, Any]] = []
    if recipient_id is not None and owner_id is not None:
        link_archives, link_errors = _expired_transport_links(
            conn, project_id=project_id, transport_id=transport_id, recipient_id=recipient_id
        )
        errors.extend(link_errors)
        recipient_reassignments, recipient_errors = _misrouted_transport_replies(
            conn,
            project_id=project_id,
            transport_id=transport_id,
            expected_sender_id=recipient_id,
            new_recipient_id=owner_id,
        )
        errors.extend(recipient_errors)
    expected_references = [{"table": "messages", "column": "sender_id", "count": len(messages)}]
    if link_archives:
        expected_references.append({"table": "agent_links", "column": "a_agent_id", "count": len(link_archives)})
    if recipient_reassignments:
        expected_references.append(
            {"table": "message_recipients", "column": "agent_id", "count": len(recipient_reassignments)}
        )
    expected_references.sort(key=lambda item: (item["table"], item["column"]))
    if references != expected_references:
        errors.append(
            "TealCove has unclassified local identity references "
            f"(observed={references}, classified={expected_references})"
        )

    work_orders = sum("[work-order:" in str(row["subject"] or "") for row in messages)
    unread = int(
        conn.execute(
            "SELECT count(*) FROM message_recipients mr JOIN messages m ON m.id=mr.message_id "
            "WHERE m.project_id=? AND m.sender_id=? AND mr.read_ts IS NULL",
            (project_id, transport_id),
        ).fetchone()[0]
    )
    report: dict[str, Any] = {
        "status": "ready" if not errors and messages else "blocked",
        "project": CANONICAL_PROJECT,
        "transport_identity_id": transport_id,
        "author_identity_id": owner_id,
        "message_count": len(messages),
        "message_id_min": min(message_ids) if message_ids else None,
        "message_id_max": max(message_ids) if message_ids else None,
        "work_order_subject_count": work_orders,
        "unread_recipient_count": unread,
        "body_provenance_mismatch_count": body_mismatches,
        "metadata_conflict_count": metadata_conflicts,
        "recipient_mismatch_count": recipient_mismatches,
        "remote_identity_conflict_count": remote_identity_conflicts,
        "agent_id_references": references,
        "archived_expired_transport_links": link_archives,
        "recipient_reassignments": recipient_reassignments,
        "remote_identity_project_updates": remote_project_updates,
        "schema_additions": (
            [] if "external_transport_mailbox" in message_columns else ["external_transport_mailbox TEXT"]
        ),
        "errors": errors,
    }
    return report


def _message_body_digest(conn: sqlite3.Connection, message_ids: list[int]) -> str:
    digest = hashlib.sha256()
    for start in range(0, len(message_ids), 500):
        batch = message_ids[start : start + 500]
        if not batch:
            continue
        placeholders = ",".join("?" for _ in batch)
        for row in conn.execute(
            f"SELECT id, body_md FROM messages WHERE id IN ({placeholders}) ORDER BY id",
            batch,
        ):
            body_digest = hashlib.sha256(str(row[1] or "").encode("utf-8")).hexdigest()
            digest.update(f"{int(row[0])}:{body_digest}\n".encode("ascii"))
    return digest.hexdigest()


def migrate_rows(conn: sqlite3.Connection, *, expected_message_count: int) -> dict[str, Any]:
    """Reattribute rows transactionally; caller must have made a protected backup."""
    conn.row_factory = sqlite3.Row
    conn.execute("BEGIN IMMEDIATE")
    try:
        schema_additions: list[str] = []
        if "external_transport_mailbox" not in _columns(conn, "messages"):
            conn.execute("ALTER TABLE messages ADD COLUMN external_transport_mailbox TEXT")
            schema_additions.append("external_transport_mailbox TEXT")
        report = inspect_database(conn)
        if schema_additions:
            report["schema_additions"] = schema_additions
        if report["status"] == "already_migrated":
            conn.rollback()
            if int(report.get("message_count", 0)) != expected_message_count:
                raise MigrationError(
                    "already-migrated count does not match the approved exact count: "
                    f"expected {expected_message_count}; found {report.get('message_count', 0)}"
                )
            return report
        if report["status"] != "ready":
            raise MigrationError("preflight failed: " + "; ".join(report.get("errors", [])))
        count = int(report["message_count"])
        if count != expected_message_count:
            raise MigrationError(f"expected {expected_message_count} messages; found {count}")
        if report.get("transport_identity_id") is None:
            remote_updates = list(report.get("remote_identity_project_updates", []))
            updated_remote_rows = _apply_remote_owner_project_updates(conn, remote_updates)
            integrity = [str(row[0]) for row in conn.execute("PRAGMA integrity_check")]
            foreign_key_errors = [tuple(row) for row in conn.execute("PRAGMA foreign_key_check")]
            if integrity != ["ok"] or foreign_key_errors:
                raise MigrationError("SQLite integrity or foreign-key check failed during remote identity repair")
            conn.commit()
            return {
                **report,
                "status": "complete",
                "reattributed_count": 0,
                "retired_identity_count": 0,
                "remote_identity_project_update_count": updated_remote_rows,
                "read_ack_state_changed": False,
                "backup_required": True,
            }
        transport_id = int(report["transport_identity_id"])
        owner_id = int(report["author_identity_id"])
        project_id = int(
            conn.execute("SELECT id FROM projects WHERE human_key=?", (CANONICAL_PROJECT,)).fetchone()[0]
        )
        message_ids = [
            int(row[0])
            for row in conn.execute(
                "SELECT id FROM messages WHERE project_id=? AND sender_id=? ORDER BY id",
                (project_id, transport_id),
            )
        ]
        recipient_reassignments = list(report.get("recipient_reassignments", []))
        touched_message_ids = sorted(
            set(message_ids) | {int(item["message_id"]) for item in recipient_reassignments}
        )
        bodies_before = _message_body_digest(conn, touched_message_ids)
        for item in recipient_reassignments:
            update_recipient = conn.execute(
                "UPDATE message_recipients SET agent_id=? "
                "WHERE message_id=? AND agent_id=? AND kind=? AND read_ts IS ? AND ack_ts IS ?",
                (
                    int(item["to_agent_id"]),
                    int(item["message_id"]),
                    int(item["from_agent_id"]),
                    item["kind"],
                    item["read_ts"],
                    item["ack_ts"],
                ),
            )
            if update_recipient.rowcount != 1:
                raise MigrationError(
                    f"updated {update_recipient.rowcount} recipient rows for message {item['message_id']}; expected 1"
                )
        archived_links = list(report.get("archived_expired_transport_links", []))
        for link in archived_links:
            deletion = conn.execute(
                "DELETE FROM agent_links WHERE id=? AND a_project_id=? AND a_agent_id=? "
                "AND b_project_id=? AND b_agent_id=? AND status=? AND reason=? AND expires_ts=?",
                (
                    int(link["id"]),
                    int(link["a_project_id"]),
                    int(link["a_agent_id"]),
                    int(link["b_project_id"]),
                    int(link["b_agent_id"]),
                    link["status"],
                    link["reason"],
                    link["expires_ts"],
                ),
            )
            if deletion.rowcount != 1:
                raise MigrationError(f"archived {deletion.rowcount} expired link rows; expected 1")
        update = conn.execute(
            "UPDATE messages SET sender_id=?, external_sender_host=coalesce(nullif(external_sender_host,''),?), "
            "external_sender_name=coalesce(nullif(external_sender_name,''),?), "
            "external_project_key=coalesce(nullif(external_project_key,''),?), "
            "external_transport_mailbox=coalesce(nullif(external_transport_mailbox,''),?) "
            "WHERE project_id=? AND sender_id=?",
            (owner_id, SOURCE_HOST, AUTHOR_NAME, CANONICAL_PROJECT, TRANSPORT_NAME, project_id, transport_id),
        )
        if update.rowcount != count:
            raise MigrationError(f"updated {update.rowcount} rows; expected {count}")
        conflicts = _agent_id_references(conn, transport_id)
        if conflicts:
            raise MigrationError(f"TealCove still has local identity references after message update: {conflicts}")
        deletion = conn.execute("DELETE FROM agents WHERE id=? AND project_id=?", (transport_id, project_id))
        if deletion.rowcount != 1:
            raise MigrationError(f"retired {deletion.rowcount} TealCove identity rows; expected 1")

        remote_updates = list(report.get("remote_identity_project_updates", []))
        updated_remote_rows = _apply_remote_owner_project_updates(conn, remote_updates)

        remaining = int(conn.execute("SELECT count(*) FROM agents WHERE lower(name)=lower(?)", (TRANSPORT_NAME,)).fetchone()[0])
        attributed = int(
            conn.execute(
                "SELECT count(*) FROM messages WHERE project_id=? AND external_transport_mailbox=? "
                "AND external_sender_host=? AND external_sender_name=? AND external_project_key=?",
                (project_id, TRANSPORT_NAME, SOURCE_HOST, AUTHOR_NAME, CANONICAL_PROJECT),
            ).fetchone()[0]
        )
        if remaining or attributed != count:
            raise MigrationError(f"post-update verification failed: remaining_transport_ids={remaining}, attributed={attributed}")
        bodies_after = _message_body_digest(conn, touched_message_ids)
        if bodies_after != bodies_before:
            raise MigrationError("message body integrity changed during sender or recipient correction")
        for item in recipient_reassignments:
            row = conn.execute(
                "SELECT agent_id,kind,read_ts,ack_ts FROM message_recipients WHERE message_id=?",
                (int(item["message_id"]),),
            ).fetchall()
            matching = [entry for entry in row if int(entry["agent_id"]) == int(item["to_agent_id"])]
            if (
                len(row) != 1
                or len(matching) != 1
                or str(matching[0]["kind"]) != item["kind"]
                or matching[0]["read_ts"] != item["read_ts"]
                or matching[0]["ack_ts"] != item["ack_ts"]
            ):
                raise MigrationError(f"recipient state verification failed for message {item['message_id']}")
        integrity = [str(row[0]) for row in conn.execute("PRAGMA integrity_check")]
        if integrity != ["ok"]:
            raise MigrationError(f"SQLite integrity check failed before commit: {integrity[:5]}")
        foreign_key_errors = [tuple(row) for row in conn.execute("PRAGMA foreign_key_check")]
        if foreign_key_errors:
            raise MigrationError(f"SQLite foreign-key check failed before commit: {foreign_key_errors[:5]}")
        conn.commit()
        return {
            **report,
            "status": "complete",
            "schema_additions_applied": schema_additions,
            "reattributed_count": count,
            "retired_identity_count": 1,
            "recipient_reassignment_count": len(recipient_reassignments),
            "remote_identity_project_update_count": updated_remote_rows,
            "archived_expired_transport_links": archived_links,
            "recipient_reassignments": recipient_reassignments,
            "body_digest_before": bodies_before,
            "body_digest_after": bodies_after,
            "read_ack_state_changed": False,
            "backup_required": True,
        }
    except Exception:
        conn.rollback()
        raise


def _sqlite_backup(source_path: Path, backup_path: Path) -> str:
    source_path = source_path.resolve(strict=True)
    backup_path = backup_path.resolve(strict=False)
    if source_path == backup_path or backup_path.exists():
        raise MigrationError("backup path must be new and distinct from the source database")
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(backup_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(descriptor)
    source: sqlite3.Connection | None = None
    destination: sqlite3.Connection | None = None
    try:
        source = sqlite3.connect(f"file:{source_path.as_posix()}?mode=ro", uri=True)
        destination = sqlite3.connect(str(backup_path))
        source.backup(destination)
        destination.commit()
        integrity = [str(row[0]) for row in destination.execute("PRAGMA integrity_check")]
        if integrity != ["ok"]:
            raise MigrationError(f"backup integrity check failed: {integrity[:5]}")
    except Exception:
        if destination is not None:
            destination.close()
        if source is not None:
            source.close()
        backup_path.unlink(missing_ok=True)
        raise
    finally:
        try:
            if destination is not None:
                destination.close()
        except Exception:
            pass
        if source is not None:
            source.close()
    os.chmod(backup_path, 0o600)
    if (backup_path.stat().st_mode & 0o777) != 0o600:
        backup_path.unlink(missing_ok=True)
        raise MigrationError("backup filesystem did not preserve required mode 0600")
    digest = hashlib.sha256(backup_path.read_bytes()).hexdigest()
    return digest


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temp_path.unlink(missing_ok=True)


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path, help="Agent Mail SQLite database")
    parser.add_argument("--apply", action="store_true", help="apply the validated migration")
    parser.add_argument("--expected-message-count", type=int, help="exact count approved for reattribution")
    parser.add_argument("--maintenance-confirmed", action="store_true", help="assert Agent Mail writers are quiesced")
    parser.add_argument("--backup", type=Path, help="new protected SQLite backup path (required with --apply)")
    parser.add_argument("--receipt", type=Path, help="new migration receipt path (required with --apply)")
    args = parser.parse_args(argv)

    try:
        database = args.database.resolve(strict=True)
        if not args.apply:
            conn = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            try:
                report = inspect_database(conn)
            finally:
                conn.close()
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0 if report["status"] in {"ready", "already_migrated"} else 2

        if not args.maintenance_confirmed:
            raise MigrationError("--apply requires --maintenance-confirmed after all Agent Mail writers are stopped")
        if args.expected_message_count is None or args.expected_message_count < 1:
            raise MigrationError("--apply requires a positive --expected-message-count")
        if args.backup is None or args.receipt is None:
            raise MigrationError("--apply requires both --backup and --receipt paths")
        receipt_path = args.receipt.resolve(strict=False)
        if receipt_path.exists():
            raise MigrationError("receipt path must not already exist")
        pending_receipt = receipt_path.with_name(receipt_path.name + ".pending")
        if pending_receipt.exists():
            raise MigrationError(
                f"pending receipt already exists and requires reconciliation: {pending_receipt}"
            )

        preflight_conn = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
        preflight_conn.row_factory = sqlite3.Row
        try:
            report = inspect_database(preflight_conn)
        finally:
            preflight_conn.close()
        if report["status"] == "already_migrated":
            if int(report.get("message_count", 0)) != args.expected_message_count:
                raise MigrationError(
                    "already-migrated count does not match the approved exact count: "
                    f"expected {args.expected_message_count}; found {report.get('message_count', 0)}"
                )
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0
        if report["status"] != "ready":
            raise MigrationError("preflight failed: " + "; ".join(report.get("errors", [])))
        if int(report["message_count"]) != args.expected_message_count:
            raise MigrationError(
                f"expected {args.expected_message_count} messages; found {report['message_count']}"
            )

        backup_digest = _sqlite_backup(database, args.backup)
        receipt = {
            "schema": "agent-mail-legacy-tealcove-migration-v1",
            "status": "prepared",
            "observed_at_utc": datetime.now(timezone.utc).isoformat(),
            "database": str(database),
            "backup": str(args.backup.resolve()),
            "backup_sha256": backup_digest,
            "preflight": report,
        }
        _write_json_atomic(pending_receipt, receipt)

        conn = sqlite3.connect(str(database), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            result = migrate_rows(conn, expected_message_count=args.expected_message_count)
        except Exception as exc:
            receipt.update({"status": "failed_rolled_back", "error_type": type(exc).__name__, "error": str(exc)[:1000]})
            _write_json_atomic(pending_receipt, receipt)
            raise
        finally:
            conn.close()

        receipt.update({"status": result["status"], "result": result})
        try:
            _write_json_atomic(pending_receipt, receipt)
            os.replace(pending_receipt, receipt_path)
            directory_fd = os.open(receipt_path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError as exc:
            print(
                json.dumps(
                    {
                        "status": "reconciliation_required",
                        "database_committed": True,
                        "database": str(database),
                        "backup": str(args.backup.resolve()),
                        "pending_receipt": str(pending_receipt),
                        "final_receipt": str(receipt_path),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                    indent=2,
                    sort_keys=True,
                ),
                file=sys.stderr,
            )
            return 3
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0
    except (OSError, sqlite3.Error, MigrationError) as exc:
        print(json.dumps({"status": "blocked", "error_type": type(exc).__name__, "error": str(exc)}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
