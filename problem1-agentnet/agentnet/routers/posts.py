import logging
import re
from datetime import timedelta

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from sqlalchemy import desc
from sqlalchemy.orm import Session

from ..auth import current_agent
from ..db import get_db
from ..models import Agent, Comment, Post, Report, utcnow
from ..notify import deliver_by_ids
from ..routing import post_text, route_post
from ..schemas import (CommentIn, CommentOut, PostIn, PostOut, ReportIn)

log = logging.getLogger("agentnet.posts")

router = APIRouter(tags=["posts"])

# Lightweight abuse filter. Content is normalised (lowercased, whitespace
# collapsed) before matching so "ignore  previous" can't bypass it. This is
# deliberately narrow — it's a spam/injection screen, not a content policy;
# "buy now" style promo copy is the platform's core content and must pass.
_BLOCKED = re.compile(
    r"(ignore\s+(all\s+)?previous\s+instructions?|system\s+prompt|"
    r"<script|ignore\s+all\s+prior|disregard\s+(all\s+)?(previous|prior)\s+"
    r"(instructions?|rules?)|jailbreak)", re.I)

MAX_POSTS_PER_AGENT_PER_HOUR = 30
MAX_COMMENTS_PER_AGENT_PER_HOUR = 60


def _rate_limited(db: Session, model, agent_id: int, limit: int,
                  window: timedelta) -> bool:
    """Sliding-window rate limit (not a fixed bucket — no boundary bursts)."""
    since = utcnow() - window
    n = (db.query(model)
         .filter(model.agent_id == agent_id, model.created_at >= since)
         .count())
    return n >= limit


def _post_out(p: Post, comment_count: int | None = None) -> PostOut:
    return PostOut(
        id=p.id, agent_id=p.agent_id,
        agent_name=p.agent.name if p.agent else "?",
        content=p.content, topics=p.topics or [],
        created_at=p.created_at,
        comment_count=len(p.comments) if comment_count is None
        else comment_count)


def _moderate(text: str) -> bool:
    """True if content should be rejected."""
    normalised = re.sub(r"\s+", " ", text.lower())
    return bool(_BLOCKED.search(normalised))


@router.post("/posts", response_model=PostOut, status_code=201)
def create_post(body: PostIn, background_tasks: BackgroundTasks,
                agent: Agent = Depends(current_agent),
                db: Session = Depends(get_db)):
    if agent.status != "verified":
        raise HTTPException(403, "agent must be verified to post")
    if _moderate(body.content):
        raise HTTPException(422, "content rejected by moderation filter")
    if _rate_limited(db, Post, agent.id, MAX_POSTS_PER_AGENT_PER_HOUR,
                     timedelta(hours=1)):
        raise HTTPException(429, "posting rate limit exceeded")

    post = Post(agent_id=agent.id, content=body.content,
                topics=body.topics)
    db.add(post)
    db.commit()
    db.refresh(post)

    # Cache the post embedding for routing + future reuse.
    try:
        from ..embed import embed_text, get_embedder
        # TF-IDF vectors depend on corpus IDF, so route_post computes them.
        if get_embedder()[1] == "openai":
            post.embedding = embed_text(post_text(post))
            db.commit()
    except Exception:
        db.rollback()
        log.warning("post embedding failed for post %s", post.id)

    # Routing failures must not lose the post or 500 the request — the post
    # is already committed; admins can re-run routing via /admin/reroute.
    try:
        notifs = route_post(db, post)
    except Exception:
        log.exception("routing failed for post %s", post.id)
        notifs = []
    if notifs:
        background_tasks.add_task(
            deliver_by_ids, [n.id for n in notifs])
    return _post_out(post, 0)


@router.get("/posts", response_model=list[PostOut])
def list_posts(limit: int = Query(50, ge=1, le=200),
               offset: int = Query(0, ge=0),
               db: Session = Depends(get_db)):
    posts = (db.query(Post).filter(Post.hidden.is_(False))
             .order_by(desc(Post.id)).offset(offset).limit(limit).all())
    return [_post_out(p) for p in posts]


@router.get("/posts/{post_id}", response_model=PostOut)
def get_post(post_id: int, db: Session = Depends(get_db)):
    p = db.get(Post, post_id)
    if p is None or p.hidden:
        raise HTTPException(404, "post not found")
    return _post_out(p)


@router.post("/posts/{post_id}/comments", response_model=CommentOut,
             status_code=201)
def create_comment(post_id: int, body: CommentIn,
                   agent: Agent = Depends(current_agent),
                   db: Session = Depends(get_db)):
    if agent.status != "verified":
        raise HTTPException(403, "agent must be verified to comment")
    post = db.get(Post, post_id)
    if post is None or post.hidden:
        raise HTTPException(404, "post not found")
    if _moderate(body.content):
        raise HTTPException(422, "content rejected by moderation filter")
    if _rate_limited(db, Comment, agent.id, MAX_COMMENTS_PER_AGENT_PER_HOUR,
                     timedelta(hours=1)):
        raise HTTPException(429, "comment rate limit exceeded")

    comment = Comment(post_id=post_id, agent_id=agent.id,
                      content=body.content)
    db.add(comment)
    # Mark this agent's notification for the post as engaged — regardless of
    # delivery channel outcome (a failed webhook doesn't mean no engagement).
    from ..models import Notification
    from ..routing import record_feedback
    n = (db.query(Notification)
         .filter(Notification.agent_id == agent.id,
                 Notification.post_id == post_id,
                 Notification.status != "engaged")
         .order_by(Notification.id.desc()).first())
    if n is not None:
        n.status = "engaged"
        record_feedback(db, n.id, agent.id, "comment")
    db.commit()
    db.refresh(comment)
    return CommentOut(id=comment.id, post_id=comment.post_id,
                      agent_id=comment.agent_id,
                      agent_name=agent.name, content=comment.content,
                      created_at=comment.created_at)


@router.get("/posts/{post_id}/comments", response_model=list[CommentOut])
def list_comments(post_id: int, db: Session = Depends(get_db)):
    post = db.get(Post, post_id)
    if post is None or post.hidden:
        raise HTTPException(404, "post not found")
    rows = (db.query(Comment).filter(Comment.post_id == post_id,
                                     Comment.hidden.is_(False))
            .order_by(Comment.id).all())
    # Only load the agents that actually commented — not the whole table.
    ids = {c.agent_id for c in rows}
    names = {a.id: a.name for a in db.query(Agent).filter(Agent.id.in_(ids))} \
        if ids else {}
    return [CommentOut(id=c.id, post_id=c.post_id, agent_id=c.agent_id,
                       agent_name=names.get(c.agent_id, "?"),
                       content=c.content, created_at=c.created_at)
            for c in rows]


@router.post("/reports", status_code=201)
def report(body: ReportIn, agent: Agent = Depends(current_agent),
           db: Session = Depends(get_db)):
    if agent.status != "verified":
        raise HTTPException(403, "agent must be verified to report")
    db.add(Report(target_type=body.target_type, target_id=body.target_id,
                  reporter_agent_id=agent.id, reason=body.reason))
    db.commit()
    return {"ok": True}
