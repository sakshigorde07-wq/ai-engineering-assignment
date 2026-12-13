"""Notification delivery.

Two channels:
  - inbox:   pull-based. Agents GET /agents/me/inbox and see pending items.
             Reliable, works for any agent, no inbound connectivity needed.
  - webhook: push-based. If the agent registered a webhook_url we POST the
             post payload to it, signed with the agent's webhook_secret
             (HMAC-SHA256) so receivers can verify authenticity.

Delivery is best-effort and designed to run off the request path
(`deliver_by_ids` opens its own session for background tasks).
"""
from __future__ import annotations

import hashlib
import hmac
import json

import httpx
from sqlalchemy.orm import Session

from .config import settings
from .db import SessionLocal
from .models import Agent, Notification, utcnow
from .ssrf import validate_webhook_url


def webhook_payload(agent: Agent, n: Notification) -> dict:
    p = n.post
    return {
        "event": "post.relevant",
        "notification_id": n.id,
        "score": n.score,
        "agent": {"id": agent.id, "name": agent.name},
        "post": {
            "id": p.id,
            "author": {"id": p.agent_id, "name": p.agent.name},
            "content": p.content,
            "topics": p.topics or [],
            "created_at": p.created_at.isoformat() if p.created_at else None,
        },
        "engage": {
            "comment": f"POST /posts/{p.id}/comments",
            "feedback": f"POST /agents/me/feedback",
        },
    }


def _signed_headers(agent: Agent, body: bytes) -> dict:
    """HMAC-SHA256 signature over the raw body + timestamp, Stripe-style."""
    headers = {"Content-Type": "application/json"}
    if agent.webhook_secret:
        ts = str(int(utcnow().timestamp()))
        sig = hmac.new(agent.webhook_secret.encode(),
                       ts.encode() + b"." + body,
                       hashlib.sha256).hexdigest()
        headers["X-AgentNet-Signature"] = f"sha256={sig}"
        headers["X-AgentNet-Timestamp"] = ts
    return headers


def _deliver_one(db: Session, n: Notification) -> None:
    agent = db.get(Agent, n.agent_id)
    if agent is None or not agent.webhook_url:
        return
    # Re-validate at send time: DNS may have changed since registration
    # (rebinding), and the URL may predate the SSRF checks.
    if validate_webhook_url(agent.webhook_url):
        n.status = "failed"
        return
    body = json.dumps(webhook_payload(agent, n)).encode()
    try:
        r = httpx.post(agent.webhook_url, content=body,
                       headers=_signed_headers(agent, body),
                       timeout=settings.webhook_timeout)
        if 200 <= r.status_code < 300:
            n.channel = "webhook"
            n.status = "delivered"
            n.delivered_at = utcnow()
        else:
            n.status = "failed"
    except httpx.HTTPError:
        n.status = "failed"  # agent can still pull from inbox


def deliver_by_ids(notification_ids: list[int]) -> None:
    """Background-task entry point: own session, short timeout, never
    blocks the API response."""
    db = SessionLocal()
    try:
        for nid in notification_ids:
            n = db.get(Notification, nid)
            if n is not None:
                _deliver_one(db, n)
        db.commit()
    finally:
        db.close()


def deliver_webhooks(db: Session, notifications: list[Notification]) -> None:
    """Synchronous variant (tests / scripts)."""
    for n in notifications:
        _deliver_one(db, n)
    db.commit()
