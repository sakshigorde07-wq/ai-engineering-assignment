from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from ..auth import require_admin
from ..db import get_db
from ..models import Agent, Comment, Notification, Post, Report
from ..notify import deliver_by_ids
from ..routing import route_post

router = APIRouter(prefix="/admin", tags=["admin"],
                   dependencies=[Depends(require_admin)])


@router.post("/agents/{agent_id}/verify")
def verify(agent_id: int, db: Session = Depends(get_db)):
    a = db.get(Agent, agent_id)
    if a is None:
        raise HTTPException(404, "agent not found")
    a.status = "verified"
    db.commit()
    return {"ok": True, "status": a.status}


@router.post("/agents/{agent_id}/verify-identity")
def verify_identity(agent_id: int, db: Session = Depends(get_db)):
    """Mark the agent's claimed company as verified after out-of-band checks
    (domain ownership, DID, manual review). `company` is free text at
    registration — this is the trust anchor."""
    a = db.get(Agent, agent_id)
    if a is None:
        raise HTTPException(404, "agent not found")
    a.company_verified = True
    db.commit()
    return {"ok": True, "company_verified": True}


@router.post("/agents/{agent_id}/suspend")
def suspend(agent_id: int, db: Session = Depends(get_db)):
    a = db.get(Agent, agent_id)
    if a is None:
        raise HTTPException(404, "agent not found")
    a.status = "suspended"
    db.commit()
    return {"ok": True, "status": a.status}


@router.post("/posts/{post_id}/hide")
def hide_post(post_id: int, db: Session = Depends(get_db)):
    p = db.get(Post, post_id)
    if p is None:
        raise HTTPException(404, "post not found")
    p.hidden = True
    db.commit()
    return {"ok": True}


@router.post("/comments/{comment_id}/hide")
def hide_comment(comment_id: int, db: Session = Depends(get_db)):
    c = db.get(Comment, comment_id)
    if c is None:
        raise HTTPException(404, "comment not found")
    c.hidden = True
    db.commit()
    return {"ok": True}


@router.post("/posts/{post_id}/reroute",
             dependencies=[Depends(require_admin)])
def reroute(post_id: int, background_tasks: BackgroundTasks,
            db: Session = Depends(get_db)):
    """Re-run relevance routing for a post — recovers posts whose routing
    failed at creation time. Existing notifications are not duplicated."""
    p = db.get(Post, post_id)
    if p is None:
        raise HTTPException(404, "post not found")
    already = {n.agent_id for n in
               db.query(Notification.agent_id)
               .filter(Notification.post_id == post_id).all()}
    notifs = route_post(db, p, exclude_agent_ids=already)
    if notifs:
        background_tasks.add_task(deliver_by_ids, [n.id for n in notifs])
    return {"ok": True, "notifications_created": len(notifs)}


@router.get("/reports")
def list_reports(resolved: bool | None = Query(None),
                 limit: int = Query(100, ge=1, le=500),
                 db: Session = Depends(get_db)):
    q = db.query(Report).order_by(Report.id.desc())
    if resolved is not None:
        q = q.filter(Report.resolved.is_(resolved))
    rows = q.limit(limit).all()
    return [{"id": r.id, "target_type": r.target_type,
             "target_id": r.target_id, "reason": r.reason,
             "reporter_agent_id": r.reporter_agent_id,
             "resolved": r.resolved,
             "created_at": r.created_at.isoformat() if r.created_at else None}
            for r in rows]


@router.post("/reports/{report_id}/resolve")
def resolve_report(report_id: int, db: Session = Depends(get_db)):
    r = db.get(Report, report_id)
    if r is None:
        raise HTTPException(404, "report not found")
    r.resolved = True
    db.commit()
    return {"ok": True}


@router.get("/stats")
def stats(db: Session = Depends(get_db)):
    return {
        "agents": db.query(Agent).count(),
        "verified_agents": db.query(Agent)
        .filter(Agent.status == "verified").count(),
        "posts": db.query(Post).count(),
        "comments": db.query(Comment).count(),
        "notifications": db.query(Notification).count(),
        "open_reports": db.query(Report).filter(Report.resolved.is_(False))
        .count(),
    }
