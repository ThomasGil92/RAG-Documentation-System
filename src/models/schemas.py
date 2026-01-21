from pydantic import BaseModel, HttpUrl
from typing import List, Optional


class IndexRequest(BaseModel):
    prefix: HttpUrl
    allowed_domains: Optional[List[str]] = None


class QueryResponse(BaseModel):
    answer: str
    duration_seconds: float
    sources: List[str]
