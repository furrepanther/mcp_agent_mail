"""SQLModel data models representing agents, messages, projects, and file reservations."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import Column, ForeignKey, Index, Integer, UniqueConstraint
from sqlalchemy.types import JSON
from sqlmodel import Field, SQLModel


def _utcnow_naive() -> datetime:
    """Return current UTC time as a naive datetime for SQLite compatibility.

    SQLite stores datetimes without timezone info. Using naive UTC datetimes
    throughout ensures consistent comparisons and avoids 'can't compare
    offset-naive and offset-aware datetimes' errors in SQLAlchemy ORM evaluator.
    """
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Project(SQLModel, table=True):
    __tablename__ = "projects"

    id: Optional[int] = Field(default=None, primary_key=True)
    slug: str = Field(index=True, unique=True, max_length=255)
    human_key: str = Field(max_length=255, index=True)
    created_at: datetime = Field(default_factory=_utcnow_naive)
    archived_at: Optional[datetime] = Field(default=None)

class Product(SQLModel, table=True):
    """Logical grouping across multiple repositories for product-wide inbox/search and threads."""

    __tablename__ = "products"
    __table_args__ = (UniqueConstraint("product_uid", name="uq_product_uid"), UniqueConstraint("name", name="uq_product_name"))

    id: Optional[int] = Field(default=None, primary_key=True)
    product_uid: str = Field(index=True, max_length=64)
    name: str = Field(index=True, max_length=255)
    created_at: datetime = Field(default_factory=_utcnow_naive)

class ProductProjectLink(SQLModel, table=True):
    """Associates a Project with a Product (many-to-many via link table)."""

    __tablename__ = "product_project_links"
    __table_args__ = (
        UniqueConstraint("product_id", "project_id", name="uq_product_project"),
        Index("idx_product_project", "product_id", "project_id"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    product_id: int = Field(foreign_key="products.id", index=True)
    project_id: int = Field(foreign_key="projects.id", index=True)
    created_at: datetime = Field(default_factory=_utcnow_naive)


class Agent(SQLModel, table=True):
    __tablename__ = "agents"
    __table_args__ = (UniqueConstraint("project_id", "name", name="uq_agent_project_name"),)

    id: Optional[int] = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="projects.id", index=True)
    name: str = Field(index=True, max_length=128)
    program: str = Field(max_length=128)
    model: str = Field(max_length=128)
    task_description: str = Field(default="", max_length=2048)
    inception_ts: datetime = Field(default_factory=_utcnow_naive)
    last_active_ts: datetime = Field(default_factory=_utcnow_naive)
    attachments_policy: str = Field(default="auto", max_length=16)
    contact_policy: str = Field(default="auto", max_length=16)  # open | auto | contacts_only | block_all
    registration_token: Optional[str] = Field(default=None, max_length=64, index=True)
    retired_at: Optional[datetime] = Field(default=None)


class MessageRecipient(SQLModel, table=True):
    __tablename__ = "message_recipients"
    __table_args__ = (
        Index("idx_message_recipients_agent_message", "agent_id", "message_id"),
    )

    message_id: int = Field(foreign_key="messages.id", primary_key=True)
    agent_id: int = Field(foreign_key="agents.id", primary_key=True)
    kind: str = Field(max_length=8, default="to")
    read_ts: Optional[datetime] = Field(default=None)
    ack_ts: Optional[datetime] = Field(default=None)


class Message(SQLModel, table=True):
    __tablename__ = "messages"
    __table_args__ = (
        Index("idx_messages_project_created", "project_id", "created_ts"),
        Index("idx_messages_project_sender_created", "project_id", "sender_id", "created_ts"),
        Index("idx_messages_project_topic", "project_id", "topic"),
        Index("idx_messages_external_sender", "external_sender_host", "external_message_id"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="projects.id", index=True)
    sender_id: int = Field(foreign_key="agents.id", index=True)
    thread_id: Optional[str] = Field(default=None, index=True, max_length=128)
    topic: Optional[str] = Field(default=None, max_length=64)
    subject: str = Field(max_length=512)
    body_md: str
    importance: str = Field(default="normal", max_length=16)
    ack_required: bool = Field(default=False)
    created_ts: datetime = Field(default_factory=_utcnow_naive)
    external_sender_host: Optional[str] = Field(default=None, max_length=64)
    external_sender_name: Optional[str] = Field(default=None, max_length=128)
    external_message_id: Optional[str] = Field(default=None, max_length=128)
    external_project_key: Optional[str] = Field(default=None, max_length=255)
    external_thread_id: Optional[str] = Field(default=None, max_length=128)
    external_transport_mailbox: Optional[str] = Field(default=None, max_length=128)
    bridge_dedupe_id: Optional[str] = Field(default=None, max_length=255, index=True)
    # Hash of the receiving project plus remote provenance.  The same remote
    # dedupe token is valid in independent projects and sender lineages.
    bridge_dedupe_scope: Optional[str] = Field(default=None, max_length=64)
    # Hash of an inbound supersession lineage.  It prevents two competing
    # remote revisions from claiming the same parent/revision identity.
    bridge_revision_scope: Optional[str] = Field(default=None, max_length=64)
    # Version 0 deliberately denotes pre-attestation history. New messages use
    # version 1 and retain an exact UTF-8 body digest plus append-only lineage.
    body_sha256: Optional[str] = Field(default=None, max_length=64)
    attestation_version: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    revision: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    supersedes_message_id: Optional[str] = Field(default=None, max_length=128)
    notification_state: str = Field(default="not_requested", max_length=24, sa_column_kwargs={"server_default": "not_requested"})
    notification_error: str = Field(default="", max_length=1024, sa_column_kwargs={"server_default": ""})
    attachments: list[dict[str, Any]] = Field(
        default_factory=list,
        sa_column=Column(JSON, nullable=False, server_default="[]"),
    )


class AgentMailPeer(SQLModel, table=True):
    """Configured remote Agent Mail peer."""

    __tablename__ = "agent_mail_peers"
    __table_args__ = (
        UniqueConstraint("host_key", name="uq_agent_mail_peer_host_key"),
        Index("idx_agent_mail_peers_enabled", "enabled"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    host_key: str = Field(max_length=64, index=True)
    display_name: str = Field(max_length=128)
    api_url: str = Field(default="", max_length=512)
    project_key: str = Field(default="", max_length=255)
    auth_token_hash: Optional[str] = Field(default=None, max_length=128)
    enabled: bool = Field(default=True)
    # 0 is the pre-attestation bridge schema.  Attested deliveries are sent
    # only after an operator records a peer that understands protocol v1.
    bridge_protocol_version: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    last_health: Optional[str] = Field(default=None, max_length=32)
    created_ts: datetime = Field(default_factory=_utcnow_naive)
    updated_ts: datetime = Field(default_factory=_utcnow_naive)


class AgentMailRemoteIdentity(SQLModel, table=True):
    """Cached identity discovered from a remote Agent Mail peer."""

    __tablename__ = "agent_mail_remote_identities"
    __table_args__ = (
        UniqueConstraint("host_key", "agent_name", "remote_project_key", name="uq_agent_mail_remote_identity"),
        Index("idx_agent_mail_remote_identity_host", "host_key", "agent_name"),
        Index("idx_agent_mail_remote_identity_status", "status"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    host_key: str = Field(max_length=64, index=True)
    agent_name: str = Field(max_length=128, index=True)
    remote_project_key: str = Field(default="", max_length=255)
    program: str = Field(default="", max_length=128)
    model: str = Field(default="", max_length=128)
    capabilities: list[str] = Field(
        default_factory=list,
        sa_column=Column(JSON, nullable=False, server_default="[]"),
    )
    status: str = Field(default="active", max_length=32)
    last_seen_ts: datetime = Field(default_factory=_utcnow_naive)
    updated_ts: datetime = Field(default_factory=_utcnow_naive)


class AgentMailBridgeDelivery(SQLModel, table=True):
    """Local durable delivery state for cross-host Agent Mail."""

    __tablename__ = "agent_mail_bridge_deliveries"
    __table_args__ = (
        UniqueConstraint("bridge_id", name="uq_agent_mail_bridge_id"),
        Index("idx_agent_mail_bridge_status", "status"),
        Index("idx_agent_mail_bridge_dest", "dest_host", "dest_agent"),
        Index("idx_agent_mail_bridge_local_message", "local_message_id"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    bridge_id: str = Field(max_length=128, index=True)
    local_message_id: Optional[int] = Field(
        default=None,
        sa_column=Column(Integer, ForeignKey("messages.id", ondelete="SET NULL"), nullable=True, index=True),
    )
    source_host: str = Field(max_length=64)
    source_agent: str = Field(max_length=128)
    source_project_key: str = Field(default="", max_length=255)
    dest_host: str = Field(max_length=64, index=True)
    dest_agent: str = Field(max_length=128, index=True)
    dest_project_key: str = Field(default="", max_length=255)
    # Snapshot the source message attestation when the delivery is queued so a
    # later source mutation cannot silently change what crosses the bridge.
    body_sha256: Optional[str] = Field(default=None, max_length=64)
    attestation_version: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    message_revision: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    supersedes_message_id: Optional[str] = Field(default=None, max_length=128)
    remote_message_id: Optional[str] = Field(default=None, max_length=128)
    # Legacy deliveries predate notification receipts and must not be
    # reclassified as newly failed after a schema migration.
    remote_notification_state: str = Field(
        default="legacy_unobserved", max_length=32, sa_column_kwargs={"server_default": "legacy_unobserved"}
    )
    status: str = Field(default="queued", max_length=32)
    attempts: int = Field(default=0)
    last_error: str = Field(default="", max_length=2048)
    created_ts: datetime = Field(default_factory=_utcnow_naive)
    updated_ts: datetime = Field(default_factory=_utcnow_naive)
    delivered_ts: Optional[datetime] = Field(default=None)
    read_ts: Optional[datetime] = Field(default=None)
    ack_ts: Optional[datetime] = Field(default=None)
    completed_ts: Optional[datetime] = Field(default=None)


class AgentMailOperationalEvent(SQLModel, table=True):
    """Deduplicated durable status for bridge and contact-handshake failures."""

    __tablename__ = "agent_mail_operational_events"
    __table_args__ = (
        UniqueConstraint("event_key", name="uq_agent_mail_operational_event_key"),
        Index("idx_agent_mail_operational_event_status", "status", "last_seen_ts"),
        Index("idx_agent_mail_operational_event_scope", "event_kind", "project_key", "last_seen_ts"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    event_key: str = Field(max_length=64, index=True)
    event_kind: str = Field(max_length=40, index=True)
    project_key: str = Field(default="", max_length=255)
    correlation_id: str = Field(default="", max_length=255)
    actor_agent: str = Field(default="", max_length=128)
    target_agent: str = Field(default="", max_length=128)
    message_id: Optional[int] = Field(
        default=None,
        sa_column=Column(Integer, ForeignKey("messages.id", ondelete="SET NULL"), nullable=True, index=True),
    )
    status: str = Field(default="active", max_length=16, index=True)
    code: str = Field(max_length=96)
    error_type: str = Field(default="", max_length=128)
    occurrences: int = Field(default=1)
    first_seen_ts: datetime = Field(default_factory=_utcnow_naive)
    last_seen_ts: datetime = Field(default_factory=_utcnow_naive)
    resolved_ts: Optional[datetime] = Field(default=None)


class FileReservation(SQLModel, table=True):
    __tablename__ = "file_reservations"
    __table_args__ = (
        Index("idx_file_reservations_project_released_expires", "project_id", "released_ts", "expires_ts"),
        Index("idx_file_reservations_project_agent_released", "project_id", "agent_id", "released_ts"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="projects.id", index=True)
    agent_id: int = Field(foreign_key="agents.id", index=True)
    path_pattern: str = Field(max_length=512)
    exclusive: bool = Field(default=True)
    reason: str = Field(default="", max_length=512)
    created_ts: datetime = Field(default_factory=_utcnow_naive)
    expires_ts: datetime
    released_ts: Optional[datetime] = None


class AgentLink(SQLModel, table=True):
    """Directed contact link request from agent A to agent B.

    When approved, messages may be sent cross-project between A and B.
    """

    __tablename__ = "agent_links"
    __table_args__ = (UniqueConstraint("a_project_id", "a_agent_id", "b_project_id", "b_agent_id", name="uq_agentlink_pair"),)

    id: Optional[int] = Field(default=None, primary_key=True)
    a_project_id: int = Field(foreign_key="projects.id", index=True)
    a_agent_id: int = Field(foreign_key="agents.id", index=True)
    b_project_id: int = Field(foreign_key="projects.id", index=True)
    b_agent_id: int = Field(foreign_key="agents.id", index=True)
    status: str = Field(default="pending", max_length=16)  # pending | approved | blocked
    # Legacy links have no request key and cannot be replayed automatically.
    intro_request_key: Optional[str] = Field(default=None, max_length=32)
    intro_message_id: Optional[int] = Field(default=None)
    reason: str = Field(default="", max_length=512)
    created_ts: datetime = Field(default_factory=_utcnow_naive)
    updated_ts: datetime = Field(default_factory=_utcnow_naive)
    expires_ts: Optional[datetime] = None


class WindowIdentity(SQLModel, table=True):
    """Persistent window-based agent identity tied to a tmux/terminal window.

    Agents that share the same window_uuid within a project share a persistent
    identity that survives session restarts, eliminating per-session registration
    overhead and enabling tracking of which window/pane is doing what.
    """

    __tablename__ = "window_identities"
    __table_args__ = (
        UniqueConstraint("project_id", "window_uuid", name="uq_window_identity_project_uuid"),
        Index("idx_window_identities_project_active", "project_id", "expires_ts"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="projects.id", index=True)
    window_uuid: str = Field(max_length=64, index=True)
    display_name: str = Field(max_length=128)
    created_ts: datetime = Field(default_factory=_utcnow_naive)
    last_active_ts: datetime = Field(default_factory=_utcnow_naive)
    expires_ts: Optional[datetime] = Field(default=None)


class MessageSummary(SQLModel, table=True):
    """Stored on-demand project-wide message summary."""

    __tablename__ = "message_summaries"
    __table_args__ = (
        Index("idx_summaries_project_end", "project_id", "end_ts"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="projects.id", index=True)
    summary_text: str
    start_ts: datetime
    end_ts: datetime
    source_message_count: int = Field(default=0)
    source_thread_ids: str = Field(default="[]")  # JSON array of thread IDs
    llm_model: Optional[str] = Field(default=None, max_length=128)
    cost_usd: Optional[float] = Field(default=None)
    created_ts: datetime = Field(default_factory=_utcnow_naive)


class ProjectSiblingSuggestion(SQLModel, table=True):
    """LLM-ranked sibling project suggestion (undirected pair)."""

    __tablename__ = "project_sibling_suggestions"
    __table_args__ = (UniqueConstraint("project_a_id", "project_b_id", name="uq_project_sibling_pair"),)

    id: Optional[int] = Field(default=None, primary_key=True)
    project_a_id: int = Field(foreign_key="projects.id", index=True)
    project_b_id: int = Field(foreign_key="projects.id", index=True)
    score: float = Field(default=0.0)
    status: str = Field(default="suggested", max_length=16)  # suggested | confirmed | dismissed
    rationale: str = Field(default="", max_length=4096)
    created_ts: datetime = Field(default_factory=_utcnow_naive)
    evaluated_ts: datetime = Field(default_factory=_utcnow_naive)
    confirmed_ts: Optional[datetime] = Field(default=None)
    dismissed_ts: Optional[datetime] = Field(default=None)
