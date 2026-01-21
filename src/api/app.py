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
