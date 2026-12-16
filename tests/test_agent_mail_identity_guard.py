from __future__ import annotations

from types import SimpleNamespace

import pytest
from sqlalchemy.exc import IntegrityError

from mcp_agent_mail import app
from mcp_agent_mail.db import ensure_schema, get_engine


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["TealCove", "AmberGrove", "GreenStone", "SwiftCat"])
async def test_coerce_registration_rejects_reserved_identity_instead_of_generating_another(name, monkeypatch):
    async def unexpected_generation(*_args, **_kwargs):
        raise AssertionError("reserved identity must fail before random generation")

    monkeypatch.setattr(app, "_generate_unique_agent_name", unexpected_generation)
    project = SimpleNamespace(id=7)
    settings = SimpleNamespace(agent_name_enforcement_mode="coerce", window_identity_uuid="")

    with pytest.raises(app.ToolExecutionError, match="transport-mailbox metadata|retired Agent Mail identity"):
        await app._get_or_create_agent(project, name, "test-runner", "local", "", settings)


@pytest.mark.asyncio
async def test_sqlite_identity_triggers_reject_reserved_names_on_insert_and_update(isolated_env):
    await ensure_schema()
    engine = get_engine()
    async with engine.begin() as connection:
        await connection.exec_driver_sql(
            "INSERT INTO projects (slug, human_key, created_at) VALUES (?, ?, CURRENT_TIMESTAMP)",
            ("identity-guard", "/tmp/identity-guard"),
        )
        project_id = (
            await connection.exec_driver_sql("SELECT id FROM projects WHERE slug=?", ("identity-guard",))
        ).scalar_one()

        parameters = (
            project_id,
            "BlueLake",
            "test-runner",
            "local",
            "",
            "2026-12-16 00:00:00",
            "2026-12-16 00:00:00",
            "auto",
            "auto",
        )
        await connection.exec_driver_sql(
            "INSERT INTO agents "
            "(project_id,name,program,model,task_description,inception_ts,last_active_ts,attachments_policy,contact_policy) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            parameters,
        )
        agent_id = (
            await connection.exec_driver_sql(
                "SELECT id FROM agents WHERE project_id=? AND name='BlueLake'", (project_id,)
            )
        ).scalar_one()

        with pytest.raises(IntegrityError, match="AGENT_MAIL_RESERVED_IDENTITY"):
            await connection.exec_driver_sql(
                "INSERT INTO agents "
                "(project_id,name,program,model,task_description,inception_ts,last_active_ts,attachments_policy,contact_policy) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (*parameters[:1], "TealCove", *parameters[2:]),
            )
        with pytest.raises(IntegrityError, match="AGENT_MAIL_RESERVED_IDENTITY"):
            await connection.exec_driver_sql("UPDATE agents SET name='tealcove' WHERE id=?", (agent_id,))

