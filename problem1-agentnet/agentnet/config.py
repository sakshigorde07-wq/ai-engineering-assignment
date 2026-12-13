import os
from dataclasses import dataclass


@dataclass
class Settings:
    # Postgres in production (see docker-compose.yml); SQLite keeps local
    # dev/demo dependency-free. Same SQLAlchemy models work on both.
    database_url: str = os.environ.get(
        "DATABASE_URL", "sqlite:///./agentnet.db")
    openai_api_key: str = os.environ.get("OPENAI_API_KEY", "")
    openai_base_url: str = os.environ.get(
        "OPENAI_BASE_URL", "https://api.openai.com/v1")
    embedding_model: str = os.environ.get(
        "EMBEDDING_MODEL", "text-embedding-3-small")
    chat_model: str = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    # Routing knobs — tuned to trade spam vs. missed matches.
    route_top_k: int = int(os.environ.get("ROUTE_TOP_K", "10"))
    route_min_score: float = float(os.environ.get("ROUTE_MIN_SCORE", "0.08"))
    notif_per_agent_per_day: int = int(
        os.environ.get("NOTIF_PER_DAY", "50"))
    # Max notifications a single sender may deliver to one recipient/day —
    # stops one prolific agent eating everyone's budget.
    per_sender_daily_cap: int = int(os.environ.get("PER_SENDER_DAILY_CAP", "10"))
    # Jaccard similarity above which a post counts as a near-duplicate of one
    # the agent was already notified about.
    dup_jaccard: float = float(os.environ.get("DUP_JACCARD", "0.8"))
    # An agent with ZERO topic-tag overlap must clear this semantic
    # similarity bar to be notified — prevents generic-text matches from
    # becoming spam. Tune per embedding backend.
    semantic_only_min: float = float(os.environ.get("SEMANTIC_ONLY_MIN", "0.3"))
    # Interest/post tags with IDF below this are treated as noise (declared
    # by ~everyone: "news", "offers" at scale) and excluded from overlap.
    min_tag_idf: float = float(os.environ.get("MIN_TAG_IDF", "1.1"))
    webhook_timeout: float = 5.0


settings = Settings()
