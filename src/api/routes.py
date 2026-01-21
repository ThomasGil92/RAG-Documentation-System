from fastapi import APIRouter, HTTPException, Query
from datetime import datetime
from typing import List, Optional
from pathlib import Path

from src.models.schemas import QueryResponse
from src.core.scraping.crawler import discover_pages
from src.core.scraping.fetcher import fetch_html_pages
from src.core.parsing.html_parser import parse_doc_sections
from src.core.parsing.chunker import refine_chunks
from src.core.vectorstore.manager import VectorStoreManager
from src.core.rag.chain import create_rag_chain
from src.utils.validation import validate_url
from config_settings import settings
import logging

logger = logging.getLogger(__name__)

router = APIRouter()

DB_PATH = Path("./doc_db")
ALLOWED_DOMAINS = ["nextjs.org"]

vectorstore_manager = VectorStoreManager(DB_PATH, settings.OPENAI_API_KEY)


@router.get("/", response_model=QueryResponse)
async def query_documentation(
    question: str = Query(
        ..., min_length=3, description="Question about the documentation"
    )
):
    start_time = datetime.now()

    try:
        logger.info(f"Query received: {question[:150]}")

        vectorstore = vectorstore_manager.load()
        rag_chain, get_sources = create_rag_chain(vectorstore, settings.OPENAI_API_KEY)

        answer = rag_chain.invoke(question)
        sources = get_sources()

        duration = (datetime.now() - start_time).total_seconds()
        logger.info(f"Query answered in {duration:.2f}s with {len(sources)} sources")

        return QueryResponse(
            answer=answer,
            duration_seconds=round(duration, 2),
            sources=[doc.metadata.get("url", "N/A") for doc in sources],
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error processing query: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/urls")
async def index_documentation(
    prefix: str = Query(
        description="Base URL prefix to crawl",
        default="https://nextjs.org/docs/app/getting-started/fetching-data"
    ),
    allowed_domains: Optional[List[str]] = Query(
        None, description="Override allowed domains"
    ),
):
    start_time = datetime.now()

    try:
        domains = allowed_domains or ALLOWED_DOMAINS
        if not validate_url(prefix, domains):
            raise HTTPException(
                status_code=400, detail=f"URL must be from allowed domains: {domains}"
            )

        logger.info(f"Starting indexation from: {prefix}")

        pages = discover_pages(prefix)
        logger.info(f"Discovered {len(pages)} pages")

        if not pages:
            raise HTTPException(status_code=404, detail="No pages found to index")

        valid_pages = [url for url in pages if validate_url(url, domains)]
        logger.info(f"Validated {len(valid_pages)}/{len(pages)} pages")

        html_by_url = fetch_html_pages(valid_pages)

        all_sections = []
        for url, html in html_by_url.items():
            sections = parse_doc_sections(html, url)
            all_sections.extend(sections)

        if not all_sections:
            raise HTTPException(status_code=500, detail="No content could be extracted")

        logger.info(f"Extracted {len(all_sections)} sections")

        chunks = refine_chunks(
            all_sections, 
            chunk_size=settings.MAX_CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP
        )

        vectorstore_manager.build(chunks)

        duration = (datetime.now() - start_time).total_seconds()

        return {
            "status": "success",
            "pages_indexed": len(valid_pages),
            "chunks_created": len(chunks),
            "duration_seconds": round(duration, 2),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during indexation: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Indexation failed: {str(e)}")


@router.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "vectorstore_exists": vectorstore_manager.exists(),
        "timestamp": datetime.now().isoformat(),
    }


@router.delete("/index")
async def clear_index():
    try:
        if vectorstore_manager.exists():
            vectorstore_manager.clear()
            return {"status": "success", "message": "Vector store cleared"}
        else:
            return {"status": "success", "message": "No vector store to clear"}
    except Exception as e:
        logger.error(f"Error clearing index: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to clear index: {str(e)}")
