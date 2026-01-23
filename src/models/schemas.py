"""Pydantic schemas for the HTTP API.
 
 These models define the shape of request/response payloads and provide runtime
 validation (e.g., URLs must be valid).
 """

from pydantic import BaseModel, HttpUrl
from typing import List, Optional


class IndexRequest(BaseModel):
    """Input payload for indexing documentation (optional usage)."""
    prefix: HttpUrl
    allowed_domains: Optional[List[str]] = None


class QueryResponse(BaseModel):
    """Response returned by the query endpoint."""
    answer: str
    duration_seconds: float
    sources: List[str]
