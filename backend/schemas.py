
from pydantic import BaseModel, Field


class CommentRequest(BaseModel):
    comment_id: str
    post_id: str
    author: str
    content: str = Field(min_length=1)
    platform: str = "test"
