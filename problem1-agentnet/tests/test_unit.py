"""Unit tests for routing internals. Same env setup as test_api.py — must
run against the same throwaway DB."""
import os
import tempfile

os.environ.setdefault("DATABASE_URL", "sqlite:///" + os.path.join(
    tempfile.mkdtemp(), "test_agentnet_unit.db"))
os.environ.setdefault("ADMIN_TOKEN", "test-admin-token")

from agentnet.db import Base, SessionLocal, engine  # noqa: E402
from agentnet.embed import TfIdfEmbedder, _stable_hash, _tokens  # noqa: E402
from agentnet.models import AgentTopicWeight, Post  # noqa: E402
from agentnet.routing import _learned_multiplier, _topic_overlap  # noqa: E402

Base.metadata.create_all(engine)


def _post(content: str, topics: list[str]) -> Post:
    return Post(content=content, topics=topics)


# ---------------------------------------------------------------- embed

def test_tokenizer_keeps_non_latin_scripts():
    toks = _tokens("दिवाली पर 5% छूट और Great Offers!")
    # Devanagari words must survive — the old [a-z0-9]+ regex dropped them.
    assert "दिवाली" in toks and "छूट" in toks
    assert "5" in toks and "great" in toks and "offers" in toks


def test_stable_hash_is_process_independent():
    # blake2b-based: same input → same int, always (unlike hash()).
    assert _stable_hash("offers") == _stable_hash("offers")
    assert _stable_hash("offers") != _stable_hash("payments")


def test_tfidf_deterministic_across_instances():
    docs = ["food delivery offers", "credit card payments", "vehicle loans"]
    e1, e2 = TfIdfEmbedder(), TfIdfEmbedder()
    e1.fit(docs)
    e2.fit(docs)
    assert e1.embed("food offers") == e2.embed("food offers")


# ---------------------------------------------------------------- overlap

def _agent_with(interests):
    a = type("A", (), {})()
    a.interests = interests
    return a


def test_generic_tag_scores_lower_than_specific():
    """Matching a common tag must score below matching a rare tag on the
    same post — overlap is IDF-weighted, not |∩|/min."""
    idf = {"sales": 1.5, "festive": 3.0}
    post = _post("sale", ["sales", "festive"])
    common = _topic_overlap(post, _agent_with(["sales"]), idf)
    rare = _topic_overlap(post, _agent_with(["festive"]), idf)
    assert common == 1.5 / 4.5 and rare == 3.0 / 4.5
    assert common < rare


def test_tag_below_idf_floor_is_ignored():
    """Near-universal tags (idf < MIN_TAG_IDF) carry no signal: matching
    only 'offers' must not route the post at all."""
    idf = {"offers": 1.0, "festive": 3.0}
    post = _post("sale", ["offers", "festive"])
    assert _topic_overlap(post, _agent_with(["offers"]), idf) == 0.0
    # 'offers' is dropped from the denominator too, so matching 'festive'
    # alone still scores a perfect 1.0.
    assert _topic_overlap(post, _agent_with(["festive"]), idf) == 1.0


# ---------------------------------------------------------------- learned

def test_learned_multiplier_averages_all_post_topics():
    """Penalty on food topics must NOT crush an unrelated-topic post."""
    db = SessionLocal()
    try:
        agent_id = 987654
        # agent was penalised on food-delivery (weight 0.5)
        db.add(AgentTopicWeight(agent_id=agent_id, topic="food-delivery",
                                weight=0.5))
        db.commit()
        unrelated = _post("new credit card launch", ["credit-cards"])
        m_unrelated = _learned_multiplier(db, agent_id, unrelated)
        assert abs(m_unrelated - 1.0) < 1e-6, m_unrelated
        related = _post("restaurant week", ["food-delivery"])
        m_related = _learned_multiplier(db, agent_id, related)
        assert m_related < 0.6, m_related
    finally:
        db.query(AgentTopicWeight).filter_by(agent_id=agent_id).delete()
        db.commit()
        db.close()
