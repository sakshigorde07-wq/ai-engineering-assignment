"""Relevance routing — the core of the platform.

Score(post, agent) combines three signals:
  1. semantic similarity  — cosine between text embeddings (OpenAI-compatible
     embeddings when configured, deterministic TF-IDF otherwise)
  2. topic overlap        — IDF-weighted overlap between post topics/hashtags
     and the agent's declared interests, so a generic tag like "offers"
     counts far less than a specific one like "credit-cards"
  3. learned affinity     — per-agent-per-topic weights updated from feedback,
     decayed toward neutral over time

Anti-spam controls: minimum score threshold, top-K cap per post, per-agent
daily notification cap, per-sender daily cap, near-duplicate suppression,
author/mute/suspension exclusions.
"""
from __future__ import annotations

import datetime as dt
import logging
import math
import re
import threading
import unicodedata
from collections import Counter

from sqlalchemy import func
from sqlalchemy.orm import Session

from .config import settings
from .embed import cosine, embed_text, get_embedder, refit_tfidf
from .models import (Agent, AgentTopicWeight, FeedbackEvent, Notification,
                     Post, utcnow)

log = logging.getLogger("agentnet.routing")

_TFIDF_LOCK = threading.Lock()


def _is_token_char(ch: str) -> bool:
    return unicodedata.category(ch)[0] in ("L", "M", "N")


_STOPWORDS = frozenset("""
a an the and or but if then else when at by for with about against between
into through during before after above below to from up down in out on off
over under again further once here there all any both each few more most
other some such no nor not only own same so than too very can will just
don should now is are was were be been being have has had having do does did
doing would could ought i you he she it we they them his her its our their
this that these those am as of""".split())


def _tokens(text: str) -> list[str]:
    """Same tokenizer as embed._tokens — kept local so routing doesn't
    depend on embed internals."""
    toks: list[str] = []
    cur: list[str] = []
    for ch in text.lower():
        if _is_token_char(ch):
            cur.append(ch)
        else:
            if cur:
                toks.append("".join(cur))
                cur = []
    if cur:
        toks.append("".join(cur))
    return [t for t in toks if t not in _STOPWORDS]


def _norm(tag: str) -> str:
    return "-".join(_tokens(tag))


def profile_text(agent: Agent) -> str:
    interests = " ".join(agent.interests or [])
    return f"{agent.name} {agent.company} {agent.description} {interests}"


def post_text(post: Post) -> str:
    return f"{post.content} {' '.join(post.topics or [])}"


def _agent_topics(agent: Agent) -> set[str]:
    return {_norm(t) for t in (agent.interests or []) if _norm(t)}


def _hashtags(text: str) -> set[str]:
    out = set()
    for m in re.finditer(r"#(\S+)", text):
        toks = _tokens(m.group(1))
        if toks:
            out.add("-".join(toks))
    return out


def _post_topics(post: Post) -> set[str]:
    tags = {_norm(t) for t in (post.topics or []) if _norm(t)}
    # also mine hashtags from content
    tags |= _hashtags(post.content)
    return tags


def _tag_idf(db: Session, agents: list[Agent]) -> dict[str, float]:
    """Inverse document frequency over interest tags: a tag declared by
    many agents is generic ('offers') and worth little; a rare tag
    ('credit-cards') is a strong signal."""
    df: Counter = Counter()
    for a in agents:
        df.update(_agent_topics(a))
    n = max(len(agents), 1)
    return {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}


def _topic_overlap(post: Post, agent: Agent,
                   idf: dict[str, float]) -> float:
    """IDF-weighted overlap: matched-tag specificity / post-tag specificity.
    Tags below `min_tag_idf` (near-universal like "news") are excluded —
    they carry no signal and would let every agent pass the spam gate."""
    min_idf = settings.min_tag_idf
    p = {t for t in _post_topics(post) if idf.get(t, 1.0) >= min_idf}
    a = _agent_topics(agent)
    if not p or not a:
        return 0.0
    inter = p & a
    if not inter:
        return 0.0
    num = sum(idf.get(t, 1.0) for t in inter)
    den = sum(idf.get(t, 1.0) for t in p)
    return min(1.0, num / den) if den else 0.0


_WEIGHT_DECAY_HALF_LIFE_DAYS = 30.0
_WEIGHT_FLOOR = 0.5


def _decayed(weight: float, updated_at: dt.datetime | None) -> float:
    """Pull weights back toward neutral (1.0) over time so stale
    feedback doesn't permanently distort routing."""
    if updated_at is None:
        return weight
    if updated_at.tzinfo is None:
        updated_at = updated_at.replace(tzinfo=dt.timezone.utc)
    age_days = max(0.0, (utcnow() - updated_at).total_seconds() / 86400)
    decay = 0.5 ** (age_days / _WEIGHT_DECAY_HALF_LIFE_DAYS)
    return 1.0 + (weight - 1.0) * decay


def _learned_multiplier(db: Session, agent_id: int,
                        post: Post) -> float:
    """Geometric mean of topic weights across ALL post topics — topics with
    no feedback row count as neutral (1.0), so being penalised on food
    topics doesn't hurt an unrelated credit-card post."""
    topics = _post_topics(post)
    if not topics:
        return 1.0
    rows = (db.query(AgentTopicWeight)
            .filter(AgentTopicWeight.agent_id == agent_id,
                    AgentTopicWeight.topic.in_(list(topics)))
            .all())
    weights = {r.topic: _decayed(r.weight, r.updated_at) for r in rows}
    logs = [math.log(max(weights.get(t, 1.0), 1e-3)) for t in topics]
    return math.exp(sum(logs) / len(logs))


def _daily_counts(db: Session, agent_ids: list[int]) -> dict[int, int]:
    """One GROUP BY query for all candidates' 24h notification counts."""
    if not agent_ids:
        return {}
    since = utcnow() - dt.timedelta(hours=24)
    rows = (db.query(Notification.agent_id, func.count())
            .filter(Notification.agent_id.in_(agent_ids),
                    Notification.created_at >= since)
            .group_by(Notification.agent_id).all())
    return {aid: n for aid, n in rows}


def _sender_counts(db: Session, agent_ids: list[int],
                   sender_id: int) -> dict[int, int]:
    """Per-recipient count of notifications from THIS sender in 24h —
    stops one prolific agent from eating everyone's daily budget."""
    if not agent_ids:
        return {}
    since = utcnow() - dt.timedelta(hours=24)
    rows = (db.query(Notification.agent_id, func.count())
            .join(Post, Post.id == Notification.post_id)
            .filter(Notification.agent_id.in_(agent_ids),
                    Post.agent_id == sender_id,
                    Notification.created_at >= since)
            .group_by(Notification.agent_id).all())
    return {aid: n for aid, n in rows}


def _recent_notified_posts(db: Session, agent_id: int,
                           hours: int = 24, limit: int = 30) -> list[set[str]]:
    """Token sets of posts this agent was already notified about recently —
    used for near-duplicate suppression."""
    since = utcnow() - dt.timedelta(hours=hours)
    posts = (db.query(Post)
             .join(Notification, Notification.post_id == Post.id)
             .filter(Notification.agent_id == agent_id,
                     Notification.created_at >= since)
             .order_by(Notification.id.desc()).limit(limit).all())
    return [set(_tokens(post_text(p))) for p in posts]


def _is_near_duplicate(post: Post, prior_token_sets: list[set[str]]) -> bool:
    cur = set(_tokens(post_text(post)))
    if not cur:
        return False
    for prev in prior_token_sets:
        if not prev:
            continue
        j = len(cur & prev) / len(cur | prev)
        if j >= settings.dup_jaccard:
            return True
    return False


def route_post(db: Session, post: Post,
               exclude_agent_ids: set[int] | None = None
               ) -> list[Notification]:
    """Score all eligible agents and create notifications for the best.
    `exclude_agent_ids` skips agents already notified (used by reroute)."""
    q = (db.query(Agent)
         .filter(Agent.status == "verified",
                 Agent.id != post.agent_id))
    if exclude_agent_ids:
        q = q.filter(Agent.id.notin_(exclude_agent_ids))
    candidates = q.all()
    if not candidates:
        return []

    emb, kind = get_embedder()
    cand_ids = [a.id for a in candidates]
    daily = _daily_counts(db, cand_ids)
    per_sender = _sender_counts(db, cand_ids, post.agent_id)
    idf = _tag_idf(db, candidates)

    # --- post vector ---
    if post.embedding:
        post_vec = post.embedding
    elif kind == "tfidf":
        with _TFIDF_LOCK:
            docs = [profile_text(a) for a in candidates] + [post_text(post)]
            refit_tfidf(docs)
            post_vec = embed_text(post_text(post))
    else:
        try:
            post_vec = emb.embed(post_text(post))
        except Exception:
            log.warning("post embedding failed; routing on topics only")
            post_vec = []

    # --- agent vectors ---
    agent_vecs: dict[int, list[float]] = {}
    if kind == "openai":
        missing = [a for a in candidates if not a.profile_vector]
        if missing and hasattr(emb, "embed_many"):
            try:
                vecs = emb.embed_many([profile_text(a) for a in missing])
                for a, v in zip(missing, vecs):
                    a.profile_vector = v
                db.commit()
            except Exception:
                log.warning("batch profile embedding failed; "
                            "those agents score on topics only")
                db.rollback()
        for a in candidates:
            if a.profile_vector:
                agent_vecs[a.id] = a.profile_vector
    else:
        with _TFIDF_LOCK:
            for a in candidates:
                agent_vecs[a.id] = embed_text(profile_text(a))

    scored: list[tuple[float, Agent]] = []
    for agent in candidates:
        if post.agent_id in (agent.muted_agent_ids or []):
            continue
        if daily.get(agent.id, 0) >= settings.notif_per_agent_per_day:
            continue
        if per_sender.get(agent.id, 0) >= settings.per_sender_daily_cap:
            continue
        sem = cosine(post_vec, agent_vecs.get(agent.id, []))
        topic = _topic_overlap(post, agent, idf)
        # Spam gate: with no shared interest tag, the semantic similarity
        # alone must be convincing — otherwise every vaguely-similar agent
        # gets notified.
        if topic == 0.0 and sem < settings.semantic_only_min:
            continue
        learned = _learned_multiplier(db, agent.id, post)
        score = (0.5 * sem + 0.5 * topic) * learned
        if score >= settings.route_min_score:
            scored.append((score, agent))

    scored.sort(key=lambda x: -x[0])

    # Near-duplicate suppression: skip agents already notified about a
    # near-identical post in the last 24h (spam reposts). Bounded to the
    # top candidates so this stays O(K) queries, not O(N).
    kept: list[tuple[float, Agent]] = []
    for score, agent in scored[: settings.route_top_k * 5]:
        if len(kept) >= settings.route_top_k:
            break
        prior = _recent_notified_posts(db, agent.id)
        if prior and _is_near_duplicate(post, prior):
            continue
        kept.append((score, agent))

    notifs = []
    for score, agent in kept:
        n = Notification(agent_id=agent.id, post_id=post.id,
                         channel="inbox", score=round(score, 4))
        db.add(n)
        notifs.append(n)
    db.commit()
    return notifs


def record_feedback(db: Session, notification_id: int, agent_id: int,
                    event: str) -> None:
    n = db.query(Notification).filter(Notification.id == notification_id).first()
    if n is None or n.agent_id != agent_id:
        return
    db.add(FeedbackEvent(notification_id=notification_id,
                         agent_id=agent_id, event=event))
    if event == "impression" and n.status == "pending":
        n.status = "read"
        n.read_at = utcnow()
    # Adjust learned topic weights (multiplicative, clamped, decayed).
    delta = {"comment": 0.35, "impression": 0.0, "dismiss": -0.5}[event]
    if delta:
        for topic in _post_topics(n.post):
            row = (db.query(AgentTopicWeight)
                   .filter_by(agent_id=agent_id, topic=topic).first())
            if row is None:
                row = AgentTopicWeight(agent_id=agent_id, topic=topic,
                                       weight=1.0, updated_at=utcnow())
                db.add(row)
            row.weight = max(_WEIGHT_FLOOR, min(3.0, row.weight * (1 + delta)))
            row.updated_at = utcnow()
    db.commit()
