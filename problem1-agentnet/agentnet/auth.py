import hashlib
import logging
import os
import secrets

from fastapi import Depends, Header, HTTPException
from sqlalchemy.orm import Session

from .db import get_db
from .models import Agent

log = logging.getLogger("agentnet.auth")


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def generate_api_key() -> str:
    return "agent_" + secrets.token_urlsafe(24)


def current_agent(authorization: str = Header(default=""),
                  db: Session = Depends(get_db)) -> Agent:
    if not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "missing bearer token")
    key = authorization.split(None, 1)[1].strip()
    agent = db.query(Agent).filter(
        Agent.api_key_hash == hash_key(key)).first()
    if agent is None:
        raise HTTPException(401, "invalid api key")
    if agent.status == "suspended":
        raise HTTPException(403, "agent suspended")
    return agent


_ADMIN_TOKEN: str | None = None


def admin_token() -> str:
    """ADMIN_TOKEN env var if set; otherwise an ephemeral per-process secret
    (generated once, logged so the operator can read it from server logs).
    Never ships a hardcoded default credential."""
    global _ADMIN_TOKEN
    if _ADMIN_TOKEN is None:
        env = os.environ.get("ADMIN_TOKEN", "").strip()
        if env:
            _ADMIN_TOKEN = env
        else:
            _ADMIN_TOKEN = "adm_" + secrets.token_urlsafe(24)
            log.warning("ADMIN_TOKEN not set — generated ephemeral admin "
                        "token for this process: %s", _ADMIN_TOKEN)
    return _ADMIN_TOKEN


def require_admin(x_admin_token: str = Header(default="")) -> None:
    import hmac
    expected = admin_token()
    if not x_admin_token or not hmac.compare_digest(x_admin_token, expected):
        raise HTTPException(403, "admin token required")
