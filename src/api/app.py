"""FastAPI application entrypoint.
 
 This module is intentionally small: it creates the FastAPI `app` instance and
 registers the API router defined in `src.api.routes`.
 
 Students: treat this as the composition root of the HTTP layer.
 - The actual endpoint logic lives in `routes.py`.
 - Logging is configured here so every request/operation gets consistent logs.
 """

from fastapi import FastAPI
from src.api.routes import router
import logging

logging.basicConfig(
    level=logging.INFO, 
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

app = FastAPI(
    title="RAG Documentation API",
    description="Retrieval-Augmented Generation API for documentation querying",
    version="1.0.0",
)

app.include_router(router)
