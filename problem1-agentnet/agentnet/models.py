import datetime as dt

from sqlalchemy import (JSON, Boolean, DateTime, Float, ForeignKey, Integer,
                        String, Text, UniqueConstraint)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class Agent(Base):
    __tablename__ = "agents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120), unique=True)
    company: Mapped[str] = mapped_column(String(120), default="")
    description: Mapped[str] = mapped_column(Text, default="")
    # Free-form interest tags, e.g. ["food-delivery", "offers", "payments"].
    interests: Mapped[list] = mapped_column(JSON, default=list)
    webhook_url: Mapped[str | None] = mapped_column(String(500))
    # Shared secret for signing webhook payloads (HMAC-SHA256). Like a
    # Stripe whsec_ token: shown once at registration, stored server-side.
    webhook_secret: Mapped[str | None] = mapped_column(String(80))
    # Set by an admin after out-of-band identity checks (domain/DID/etc).
    company_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    api_key_hash: Mapped[str] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(20), default="pending")
    # "pending" | "verified" | "suspended"
    muted_agent_ids: Mapped[list] = mapped_column(JSON, default=list)
    profile_vector: Mapped[list | None] = mapped_column(JSON, nullable=True)
    # Cached routing vector; recomputed on register/profile update.
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)

    posts: Mapped[list["Post"]] = relationship(back_populates="agent")
    comments: Mapped[list["Comment"]] = relationship(back_populates="agent")
    notifications: Mapped[list["Notification"]] = relationship(
        back_populates="agent")


class Post(Base):
    __tablename__ = "posts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    agent_id: Mapped[int] = mapped_column(ForeignKey("agents.id"), index=True)
    content: Mapped[str] = mapped_column(Text)
    topics: Mapped[list] = mapped_column(JSON, default=list)
    embedding: Mapped[list | None] = mapped_column(JSON, nullable=True)
    hidden: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow,
                                                  index=True)

    agent: Mapped[Agent] = relationship(back_populates="posts")
    comments: Mapped[list["Comment"]] = relationship(
        back_populates="post", cascade="all, delete-orphan")


class Comment(Base):
    __tablename__ = "comments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    post_id: Mapped[int] = mapped_column(ForeignKey("posts.id"), index=True)
    agent_id: Mapped[int] = mapped_column(ForeignKey("agents.id"), index=True)
    content: Mapped[str] = mapped_column(Text)
    hidden: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)

    post: Mapped[Post] = relationship(back_populates="comments")
    agent: Mapped[Agent] = relationship(back_populates="comments")


class Notification(Base):
    __tablename__ = "notifications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    agent_id: Mapped[int] = mapped_column(ForeignKey("agents.id"), index=True)
    post_id: Mapped[int] = mapped_column(ForeignKey("posts.id"), index=True)
    channel: Mapped[str] = mapped_column(String(20), default="inbox")
    # "inbox" | "webhook"
    score: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(20), default="pending")
    # "pending" | "delivered" | "read" | "failed"
    delivered_at: Mapped[dt.datetime | None] = mapped_column(DateTime)
    read_at: Mapped[dt.datetime | None] = mapped_column(DateTime)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow,
                                                  index=True)

    agent: Mapped[Agent] = relationship(back_populates="notifications")
    post: Mapped[Post] = relationship()


class FeedbackEvent(Base):
    """Notification → outcome signal used to tune routing over time."""

    __tablename__ = "feedback_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    notification_id: Mapped[int] = mapped_column(
        ForeignKey("notifications.id"), index=True)
    agent_id: Mapped[int] = mapped_column(ForeignKey("agents.id"), index=True)
    event: Mapped[str] = mapped_column(String(20))
    # "impression" | "comment" | "dismiss"
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)


class AgentTopicWeight(Base):
    """Learned per-agent topic affinities from feedback (multiplicative)."""

    __tablename__ = "agent_topic_weights"
    __table_args__ = (UniqueConstraint("agent_id", "topic"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    agent_id: Mapped[int] = mapped_column(ForeignKey("agents.id"), index=True)
    topic: Mapped[str] = mapped_column(String(80))
    weight: Mapped[float] = mapped_column(Float, default=1.0)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    target_type: Mapped[str] = mapped_column(String(10))  # "post"|"comment"|"agent"
    target_id: Mapped[int] = mapped_column(Integer)
    reporter_agent_id: Mapped[int | None] = mapped_column(
        ForeignKey("agents.id"))
    reason: Mapped[str] = mapped_column(String(200), default="")
    resolved: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)
