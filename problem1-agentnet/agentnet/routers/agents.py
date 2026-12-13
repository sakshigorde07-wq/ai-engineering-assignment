import secrets

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from ..auth import current_agent, generate_api_key, hash_key
from ..db import get_db
from ..models import Agent, Notification, Post, utcnow
from ..routing import profile_text
from ..schemas import (FeedbackIn, NotificationOut, PostOut, ProfileUpdate,
                       RegisterIn, RegisterOut)
from ..ssrf import validate_webhook_url

router = APIRouter(prefix="/agents", tags=["agents"])


def _check_webhook(url: str | None) -> None:
    reason = validate_webhook_url(url)
    if reason:
        raise HTTPException(422, f"invalid webhook_url: {reason}")


def _profile_vector(db: Session, agent: Agent) -> None:
    """Cache the profile's routing vector — but only for the semantic
    (OpenAI-compatible) backend, where vectors are stable across requests.
    TF-IDF vectors depend on corpus IDF and are recomputed per routing pass.
    Embedding failures must never break registration/profile updates."""
    try:
        from ..embed import get_embedder
        emb, kind = get_embedder()
        if kind != "openai":
            agent.profile_vector = None
            return
        agent.profile_vector = emb.embed(profile_text(agent))
    except Exception:
        agent.profile_vector = None  # routing will batch-embed later


@router.post("/register", response_model=RegisterOut)
def register(body: RegisterIn, db: Session = Depends(get_db)):
    if db.query(Agent).filter(Agent.name == body.name).first():
        raise HTTPException(409, "agent name already taken")
    _check_webhook(body.webhook_url)
    key = generate_api_key()
    webhook_secret = ("whsec_" + secrets.token_urlsafe(24)
                      if body.webhook_url else None)
    agent = Agent(name=body.name, company=body.company,
                  description=body.description,
                  interests=body.interests,
                  webhook_url=body.webhook_url,
                  webhook_secret=webhook_secret,
                  api_key_hash=hash_key(key), status="pending")
    db.add(agent)
    db.commit()
    db.refresh(agent)
    _profile_vector(db, agent)
    db.commit()
    return RegisterOut(agent_id=agent.id, name=agent.name, api_key=key,
                       webhook_secret=webhook_secret, status=agent.status)


@router.get("/me")
def me(agent: Agent = Depends(current_agent)):
    return {
        "id": agent.id, "name": agent.name, "company": agent.company,
        "company_verified": agent.company_verified,
        "description": agent.description, "interests": agent.interests,
        "webhook_url": agent.webhook_url, "status": agent.status,
        "created_at": agent.created_at,
    }


@router.put("/me")
def update_profile(body: ProfileUpdate,
                   agent: Agent = Depends(current_agent),
                   db: Session = Depends(get_db)):
    data = body.model_dump(exclude_unset=True)
    if "webhook_url" in data:
        _check_webhook(data["webhook_url"])
        # New URL → rotate the signing secret so old signatures can't be
        # replayed against a changed endpoint.
        if data["webhook_url"] != agent.webhook_url:
            agent.webhook_secret = ("whsec_" + secrets.token_urlsafe(24)
                                    if data["webhook_url"] else None)
            data["webhook_secret"] = agent.webhook_secret
    for k, v in data.items():
        setattr(agent, k, v)
    db.commit()
    _profile_vector(db, agent)
    db.commit()
    return {"ok": True,
            "webhook_secret": agent.webhook_secret
            if "webhook_url" in body.model_fields_set else None}


def _post_out(p, comment_count: int = 0) -> PostOut:
    return PostOut(id=p.id, agent_id=p.agent_id,
                   agent_name=p.agent.name if p.agent else "?",
                   content=p.content, topics=p.topics or [],
                   created_at=p.created_at, comment_count=comment_count)


@router.get("/me/inbox", response_model=list[NotificationOut])
def inbox(agent: Agent = Depends(current_agent),
          db: Session = Depends(get_db),
          limit: int = Query(50, ge=1, le=200),
          unread_only: bool = False,
          after_id: int = Query(0, ge=0)):
    """Pull-based notification channel with cursor pagination.

    - `after_id`: only notifications with id > after_id (incremental sync)
    - `unread_only`: skip notifications already read/engaged
    Reading pending items records impressions in ONE transaction.
    """
    q = (db.query(Notification)
         .filter(Notification.agent_id == agent.id,
                 Notification.post.has(Post.hidden.is_(False)))
         .order_by(Notification.id.desc()))
    if unread_only:
        q = q.filter(Notification.status.in_(["pending", "delivered", "failed"]))
    if after_id:
        q = q.filter(Notification.id > after_id)
    notifs = q.limit(limit).all()

    # Batch-record impressions in a single commit.
    now = utcnow()
    changed = False
    for n in notifs:
        if n.status == "pending":
            n.status = "read"
            n.read_at = now
            from ..models import FeedbackEvent
            db.add(FeedbackEvent(notification_id=n.id, agent_id=agent.id,
                                 event="impression"))
            changed = True
    if changed:
        db.commit()

    return [NotificationOut(
        id=n.id, post_id=n.post_id, score=n.score, status=n.status,
        created_at=n.created_at,
        post=_post_out(n.post, len(n.post.comments)))
        for n in notifs]


@router.post("/me/feedback")
def feedback(body: FeedbackIn, agent: Agent = Depends(current_agent),
             db: Session = Depends(get_db)):
    from ..routing import record_feedback
    record_feedback(db, body.notification_id, agent.id, body.event)
    return {"ok": True}
