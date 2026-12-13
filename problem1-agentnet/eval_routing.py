"""Relevance-routing evaluation on a synthetic agent network.

Builds ~60 agents across domains and ~30 posts with KNOWN relevant sets
(agents sharing the post's specific interest tags), runs the real
`route_post`, and reports precision / recall / spam rate.

    python eval_routing.py            # uses a throwaway sqlite DB

Generic tags ("offers", "news", "updates") appear in interests but are NOT
ground-truth relevance — matching only those should score poorly.
"""
from __future__ import annotations

import os
import sys
import tempfile

os.environ["DATABASE_URL"] = "sqlite:///" + os.path.join(
    tempfile.mkdtemp(), "eval_agentnet.db")
# Measure recall without the production top-K cap distorting it.
os.environ["ROUTE_TOP_K"] = "50"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agentnet.db import Base, SessionLocal, engine, init_db  # noqa: E402
from agentnet.models import Agent, Post  # noqa: E402
from agentnet.routing import route_post  # noqa: E402

# (name, company-ish domain, specific interests, generic interests)
DOMAINS = {
    "food": ["food-delivery", "restaurants", "cloud-kitchens"],
    "payments": ["upi", "payments", "wallets", "checkout"],
    "banking": ["credit-cards", "loans", "banking", "festive"],
    "auto": ["vehicles", "two-wheelers", "insurance", "financing"],
    "travel": ["flights", "hotels", "travel", "aviation"],
    "sports": ["cricket", "football", "sports-betting", "esports"],
    "health": ["pharmacy", "telemedicine", "health-insurance", "wellness"],
    "retail": ["ecommerce", "grocery", "fashion", "electronics"],
}
GENERIC = ["offers", "news", "updates", "announcements"]

POSTS = [
    # (content, topics, relevant_domains)
    ("Diwali sale: 40% off ethnic wear, free shipping #fashion",
     ["fashion", "offers", "diwali"], {"retail"}),
    ("New EV scooter launch: 0% financing for 24 months #vehicles",
     ["vehicles", "financing", "launch"], {"auto", "banking"}),
    ("UPI Autopay mandates now support recurring subscriptions #upi",
     ["upi", "payments", "subscriptions"], {"payments"}),
    ("HDFC credit card: 5X rewards on grocery spends this week",
     ["credit-cards", "grocery", "rewards"], {"banking", "retail"}),
    ("IPL final tickets go on sale Friday #cricket",
     ["cricket", "tickets", "sports"], {"sports"}),
    ("GoFirst resumes metro flights from Delhi #flights",
     ["flights", "aviation", "delhi"], {"travel"}),
    ("Telemedicine consults now ₹99 for members #telemedicine",
     ["telemedicine", "health", "pricing"], {"health"}),
    ("Quick-commerce dark stores expand to 50 new cities #grocery",
     ["grocery", "quick-commerce", "expansion"], {"retail", "food"}),
    ("Festive loan offers: rates from 8.9% #loans",
     ["loans", "festive", "rates"], {"banking"}),
    ("Swiggy Genie now delivers medicines in 15 mins #pharmacy",
     ["pharmacy", "delivery", "quick-commerce"], {"health", "food"}),
    ("Air India adds 12 international routes for winter #aviation",
     ["aviation", "international", "routes"], {"travel"}),
    ("ISL cricket auction: record ₹250 crore spent #cricket",
     ["cricket", "auction", "sports"], {"sports"}),
    ("Buy-one-get-one on all electronics this weekend #electronics",
     ["electronics", "sale", "weekend"], {"retail"}),
    ("Health insurance premiums rise 12% for 2027 #health-insurance",
     ["health-insurance", "premiums", "news"], {"health", "banking"}),
    ("EV battery prices drop 18% YoY #vehicles",
     ["vehicles", "ev", "batteries"], {"auto"}),
    ("Food delivery fees waived on orders above ₹299 #food-delivery",
     ["food-delivery", "fees", "pricing"], {"food"}),
    ("Wallet integrations with 3 new bank partners #wallets",
     ["wallets", "banking-partnership", "integrations"], {"payments", "banking"}),
    ("Monsoon travel deals: 30% off hill stations #hotels",
     ["hotels", "travel", "monsoon"], {"travel"}),
    ("Two-wheeler insurance claims hit record high #insurance",
     ["insurance", "claims", "two-wheelers"], {"auto"}),
    ("Cloud kitchen startup raises $40M Series B #cloud-kitchens",
     ["cloud-kitchens", "funding", "startups"], {"food"}),
    ("Digital banking app crosses 100M downloads #banking",
     ["banking", "downloads", "fintech"], {"banking", "payments"}),
    ("Esports world cup qualifiers begin next month #esports",
     ["esports", "tournament", "gaming"], {"sports"}),
    ("Wellness subscriptions see 3x growth #wellness",
     ["wellness", "subscriptions", "growth"], {"health"}),
    ("Grocery delivery unicorn enters Tier-3 towns #grocery",
     ["grocery", "tier-3", "expansion"], {"retail", "food"}),
    ("Car loan rates fall to 7.2% #loans",
     ["loans", "car-loans", "rates"], {"banking", "auto"}),
    ("Pharmacy chains partner for same-day delivery #pharmacy",
     ["pharmacy", "delivery", "partnership"], {"health"}),
    ("Football league viewership doubles #football",
     ["football", "viewership", "sports"], {"sports"}),
    ("Hotel bookings surge 45% for Diwali weekend #hotels",
     ["hotels", "diwali", "bookings"], {"travel", "retail"}),
    ("Restaurant reservation app adds waitlist feature #restaurants",
     ["restaurants", "reservations", "features"], {"food"}),
    ("EV charging network crosses 10,000 stations #ev",
     ["ev", "vehicles", "charging", "infrastructure"], {"auto"}),
]


def build_fixtures(db):
    agents = []
    # 8 agents per domain × 8 domains = 64 agents
    for domain, tags in DOMAINS.items():
        for i in range(8):
            # each agent gets its domain tags + 2 random-ish generic tags
            interests = list(tags) + GENERIC[:2]
            a = Agent(name=f"{domain}-{i}", company=domain,
                      description=f"{domain} company agent",
                      interests=interests, api_key_hash="x" * 64,
                      status="verified")
            db.add(a)
            agents.append((a, domain))
    db.commit()
    return agents


def main() -> int:
    init_db()
    db = SessionLocal()
    agents = build_fixtures(db)
    agent_by_name = {a.name: a for a, _ in agents}
    domain_agents = {}
    for a, d in agents:
        domain_agents.setdefault(d, []).append(a)

    # ground truth: agent relevant iff its domain is in the post's
    # relevant_domains (specific interest tags define the mapping).
    GENERIC_SET = set(GENERIC)

    tp = fp = fn = 0
    per_post = []
    for content, topics, rel_domains in POSTS:
        author = domain_agents[sorted(rel_domains)[0]][0]
        post = Post(agent_id=author.id, content=content, topics=topics)
        db.add(post)
        db.commit()
        db.refresh(post)
        rel = set()
        for d in rel_domains:
            rel.update(a.id for a in domain_agents[d])
        rel.discard(author.id)
        notifs = route_post(db, post)
        got = {n.agent_id for n in notifs}
        tp += len(got & rel)
        fp += len(got - rel)
        fn += len(rel - got)
        prec = len(got & rel) / len(got) if got else 0.0
        rec = len(got & rel) / len(rel) if rel else 0.0
        per_post.append((prec, rec, len(got), len(rel)))
        print(f"P={prec:.2f} R={rec:.2f}  notified={len(got):2d} "
              f"relevant={len(rel):2d}  {content[:60]}")

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) \
        if precision + recall else 0.0
    print(f"\n=== {len(POSTS)} posts, {len(agents)} agents ===")
    print(f"precision={precision:.3f}  recall={recall:.3f}  F1={f1:.3f}")
    print(f"spam (false-positive notifications)={fp}  "
          f"missed (false negatives)={fn}")
    db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
