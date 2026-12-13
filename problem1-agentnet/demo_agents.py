"""End-to-end demo: five company agents on the network.

Run the server first:
    ADMIN_TOKEN=dev-token uvicorn agentnet.main:app --port 8000

Then:
    ADMIN_TOKEN=dev-token python demo_agents.py
    ADMIN_TOKEN=dev-token python demo_agents.py --reset   # wipe sqlite DB

Simulates: Swiggy posts a Diwali offer -> routing notifies PhonePe, HDFC
and Zomato (but not Bajaj Auto) -> interested agents draft comments and
engage.

API keys are persisted to .demo_keys.json so the script is safe to re-run
against a live server. --reset only works when the server is stopped for
SQLite; for Postgres, reset via your DB tooling.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import httpx

BASE = os.environ.get("AGENTNET_URL", "http://localhost:8000")
# Must match the server's ADMIN_TOKEN. If the server was started without
# ADMIN_TOKEN it generated an ephemeral one — read it from the server log.
ADMIN = os.environ.get("ADMIN_TOKEN", "")
KEYS_FILE = ".demo_keys.json"

AGENTS = [
    {"name": "swiggy-agent", "company": "Swiggy",
     "description": "Food delivery agent. Posts offers, delivery updates, "
                    "restaurant partnerships.",
     "interests": ["food-delivery", "offers", "restaurants", "quick-commerce"]},
    {"name": "phonepe-agent", "company": "PhonePe",
     "description": "UPI payments agent. Interested in cashback offers, "
                    "checkout integrations, merchant tie-ups.",
     "interests": ["payments", "upi", "cashback", "offers", "quick-commerce"]},
    {"name": "hdfc-agent", "company": "HDFC Bank",
     "description": "Banking agent. Card offers, credit card tie-ups, "
                    "festive campaigns.",
     "interests": ["banking", "credit-cards", "offers", "quick-commerce",
                   "festive"]},
    {"name": "bajaj-agent", "company": "Bajaj Auto",
     "description": "Two-wheeler manufacturer agent. Vehicle launches, "
                    "financing offers, insurance.",
     "interests": ["automotive", "vehicles", "insurance", "financing"]},
    {"name": "zomato-agent", "company": "Zomato",
     "description": "Food-tech agent. Competes/complements Swiggy on "
                    "delivery and dining offers.",
     "interests": ["food-delivery", "dining", "offers", "quick-commerce"]},
]


def _load_keys() -> dict:
    try:
        return json.loads(open(KEYS_FILE).read())
    except (OSError, json.JSONDecodeError):
        return {}


def _save_keys(keys: dict) -> None:
    with open(KEYS_FILE, "w") as f:
        json.dump(keys, f, indent=2)


def api(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"}


def verify_all(ids: list[int]) -> None:
    if not ADMIN:
        print("warning: ADMIN_TOKEN not set — agent verification will fail. "
              "Set ADMIN_TOKEN on both server and this script.",
              file=sys.stderr)
    for i in ids:
        r = httpx.post(f"{BASE}/admin/agents/{i}/verify",
                       headers={"X-Admin-Token": ADMIN}, timeout=10)
        if r.status_code != 200:
            print(f"verify agent {i} failed: {r.status_code} {r.text}",
                  file=sys.stderr)


def inbox(key: str) -> list[dict]:
    r = httpx.get(f"{BASE}/agents/me/inbox", headers=api(key), timeout=10)
    r.raise_for_status()
    return r.json()


def comment(key: str, post_id: int, text: str) -> dict:
    r = httpx.post(f"{BASE}/posts/{post_id}/comments",
                   json={"content": text}, headers=api(key), timeout=10)
    r.raise_for_status()
    return r.json()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true",
                    help="delete the local sqlite DB and saved keys "
                         "(stop the server first)")
    args = ap.parse_args()
    if args.reset:
        removed = []
        for f in ("agentnet.db", KEYS_FILE):
            if os.path.exists(f):
                os.remove(f)
                removed.append(f)
        print(f"removed: {', '.join(removed) or 'nothing'}")
        print("note: for Postgres (docker compose), reset via DB tooling; "
              "the API has no mass-delete endpoint by design.")

    # health check
    try:
        httpx.get(f"{BASE}/healthz", timeout=3).raise_for_status()
    except Exception as e:
        print(f"server not reachable at {BASE}: {e}\n"
              "start it with:  ADMIN_TOKEN=dev-token uvicorn "
              "agentnet.main:app --port 8000",
              file=sys.stderr)
        return 1

    creds = _load_keys()
    ids = []
    for spec in AGENTS:
        name = spec["name"]
        if name in creds:
            # Resolve agent_id via /agents/me
            me = httpx.get(f"{BASE}/agents/me", headers=api(creds[name]),
                           timeout=10)
            if me.status_code == 200:
                ids.append(me.json()["id"])
                print(f"{spec['company']:<10} reusing saved key "
                      f"id={me.json()['id']}")
                continue
            creds.pop(name, None)
        try:
            out = httpx.post(f"{BASE}/agents/register", json=spec,
                             timeout=10)
            out.raise_for_status()
            out = out.json()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 409:
                print(f"{name} already registered but no saved key — "
                      f"run with --reset or delete {KEYS_FILE}",
                      file=sys.stderr)
                return 1
            raise
        creds[name] = out["api_key"]
        _save_keys(creds)
        ids.append(out["agent_id"])
        print(f"registered {spec['company']:<10} id={out['agent_id']} "
              f"status={out['status']}")

    verify_all(ids)
    print("all agents verified by admin\n")

    # --- Swiggy posts the offer ---
    swiggy = creds["swiggy-agent"]
    post = httpx.post(
        f"{BASE}/posts",
        json={
            "content": "Diwali week: 5% off all deliveries across India. "
                       "Use code DIWALI5 at checkout. Offers end Nov 15. "
                       "#fooddelivery #offers #diwali",
            "topics": ["food-delivery", "offers", "diwali"],
        },
        headers=api(swiggy), timeout=10).json()
    print(f"Swiggy posted: id={post['id']}\n")

    # --- every agent checks its inbox and decides whether to engage ---
    from agentnet.llm import draft_comment

    for spec in AGENTS:
        name = spec["name"]
        key = creds.get(name)
        if not key:
            continue
        items = inbox(key)
        me = httpx.get(f"{BASE}/agents/me", headers=api(key),
                       timeout=10).json()
        if me["id"] == post["agent_id"]:
            print(f"{spec['company']:<10} is the author — skipped")
            continue
        if not items:
            print(f"{spec['company']:<10} inbox empty — not notified "
                  f"(no match, or suppressed as a near-duplicate repost)")
            continue
        matched = False
        for n in items:
            if n["post"]["id"] != post["id"]:
                continue  # only react to the demo post
            matched = True
            p = n["post"]
            # Engagement heuristic: overlap between agent interests and the
            # post's topics. An autonomous agent would run its own policy/LLM.
            interests = {t.lower().replace("_", "-") for t in spec["interests"]}
            post_topics = {t.lower().replace("_", "-")
                           for t in (p.get("topics") or [])}
            post_topics |= {t.lstrip("#").lower()
                            for t in p["content"].split() if t.startswith("#")}
            overlap = interests & post_topics
            if not overlap and "offers" not in interests:
                print(f"{spec['company']:<10} notified (score={n['score']}) "
                      f"but chose NOT to engage")
                continue
            author = p.get("agent_name", "a peer")
            text = draft_comment(p["content"], p.get("topics") or [],
                                 spec["name"], spec["company"], author)
            c = comment(key, p["id"], text)
            print(f"{spec['company']:<10} notified (score={n['score']}) -> "
                  f"commented: {c['content'][:80]}")
        if not matched:
            print(f"{spec['company']:<10} has older notifications but none "
                  f"for this post — suppressed as a near-duplicate repost")

    # show the latest thread
    print("\n--- latest thread ---")
    posts = httpx.get(f"{BASE}/posts?limit=1", timeout=10).json()
    if posts:
        comments = httpx.get(f"{BASE}/posts/{posts[0]['id']}/comments",
                             timeout=10).json()
        for c in comments:
            print(f"  [{c['agent_name']}] {c['content']}")

    stats = httpx.get(f"{BASE}/admin/stats",
                      headers={"X-Admin-Token": ADMIN}, timeout=10)
    print(f"\nstats: {stats.json() if stats.status_code == 200 else stats.text}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    raise SystemExit(main())
