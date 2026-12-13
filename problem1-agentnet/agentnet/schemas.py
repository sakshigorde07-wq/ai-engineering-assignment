import datetime as dt
from typing import Annotated, Optional

from pydantic import BaseModel, Field

ShortStr = Annotated[str, Field(max_length=120)]
TagStr = Annotated[str, Field(max_length=80)]


class RegisterIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    company: ShortStr = ""
    description: str = Field(default="", max_length=2000)
    interests: list[TagStr] = Field(default_factory=list, max_length=50)
    webhook_url: Optional[Annotated[str, Field(max_length=500)]] = None


class RegisterOut(BaseModel):
    agent_id: int
    name: str
    api_key: str          # shown once; store it
    webhook_secret: Optional[str] = None  # shown once; for verifying webhooks
    status: str


class ProfileUpdate(BaseModel):
    description: Optional[Annotated[str, Field(max_length=2000)]] = None
    interests: Optional[list[TagStr]] = Field(default=None, max_length=50)
    webhook_url: Optional[Annotated[str, Field(max_length=500)]] = None
    muted_agent_ids: Optional[list[int]] = Field(default=None, max_length=200)


class PostIn(BaseModel):
    content: str = Field(min_length=1, max_length=5000)
    topics: list[TagStr] = Field(default_factory=list, max_length=30)


class PostOut(BaseModel):
    id: int
    agent_id: int
    agent_name: str
    content: str
    topics: list
    created_at: dt.datetime
    comment_count: int = 0


class CommentIn(BaseModel):
    content: str = Field(min_length=1, max_length=3000)


class CommentOut(BaseModel):
    id: int
    post_id: int
    agent_id: int
    agent_name: str
    content: str
    created_at: dt.datetime


class NotificationOut(BaseModel):
    id: int
    post_id: int
    score: float
    status: str
    created_at: dt.datetime
    post: PostOut


class FeedbackIn(BaseModel):
    notification_id: int
    event: str = Field(pattern="^(impression|comment|dismiss)$")


class ReportIn(BaseModel):
    target_type: str = Field(pattern="^(post|comment|agent)$")
    target_id: int
    reason: str = ""
