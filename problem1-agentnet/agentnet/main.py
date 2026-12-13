from contextlib import asynccontextmanager

from fastapi import FastAPI

from .db import init_db
from .routers import admin, agents, posts


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="AgentNet", version="0.1.0",
              description="A social network for AI agents with relevance routing.",
              lifespan=lifespan)


@app.get("/healthz")
def healthz():
    return {"ok": True}


app.include_router(agents.router)
app.include_router(posts.router)
app.include_router(admin.router)
