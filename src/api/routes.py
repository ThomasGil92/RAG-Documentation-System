"""HTTP endpoints (FastAPI router) for the RAG documentation system.
 
 This file is the "orchestrator" of the app:
 - It exposes endpoints to index documentation into a vector database.
 - It exposes an endpoint to query that database using a RAG (Retrieval-Augmented
   Generation) chain.
 
 High-level pipeline (indexing):
 1) Crawl URLs (discover_pages)
 2) Fetch HTML content (fetch_html_pages)
 3) Parse HTML into semantic sections (parse_doc_sections)
 4) Split sections into smaller chunks (refine_chunks)
 5) Embed + persist chunks into a vector store (VectorStoreManager)
 
 High-level pipeline (querying):
 1) Load vector store (VectorStoreManager.load)
 2) Retrieve relevant chunks (retrieve_with_threshold)
 3) Ask the LLM to answer *only* from retrieved context (create_rag_chain)
 """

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
    """Answer a natural-language question using the already-indexed documentation.
 
     Students: this endpoint does not crawl anything.
     It assumes the vector store exists and focuses on:
     - loading the persisted embeddings,
     - retrieving relevant chunks,
     - generating an answer grounded in those chunks.
     """
    start_time = datetime.now()

    try:
        logger.info(f"Query received: {question[:150]}")

        # Load persisted vector DB and create the RAG chain (prompt + LLM + retriever).
        vectorstore = vectorstore_manager.load()
        rag_chain, get_sources = create_rag_chain(vectorstore, settings.OPENAI_API_KEY)

        # The chain internally retrieves context and feeds it to the LLM.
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
    """Crawl a documentation site and build (or rebuild) the vector store.
 
     Students: this is the heaviest endpoint.
     It crawls pages under `prefix`, extracts text sections from HTML, chunks them,
     and persists embeddings to disk (Chroma DB).
 
     Note: rebuilding removes any previous DB at `DB_PATH`.
     """
    start_time = datetime.now()

    try:
        domains = allowed_domains or ALLOWED_DOMAINS
        if not validate_url(prefix, domains):
            raise HTTPException(
                status_code=400, detail=f"URL must be from allowed domains: {domains}"
            )

        logger.info(f"Starting indexation from: {prefix}")

        # 1) Discover URLs to index (using a headless browser for JS-heavy doc sites).
        pages = discover_pages(prefix)
        logger.info(f"Discovered {len(pages)} pages")

        if not pages:
            raise HTTPException(status_code=404, detail="No pages found to index")

        # 2) Safety filter: only keep pages that match allowed domains.
        valid_pages = [url for url in pages if validate_url(url, domains)]
        logger.info(f"Validated {len(valid_pages)}/{len(pages)} pages")

        # 3) Fetch raw HTML content.
        html_by_url = fetch_html_pages(valid_pages)

        # 4) Parse each page into semantic sections (h2/h3/h4 + paragraphs/code).
        all_sections = []
        for url, html in html_by_url.items():
            sections = parse_doc_sections(html, url)
            all_sections.extend(sections)

        if not all_sections:
            raise HTTPException(status_code=500, detail="No content could be extracted")

        logger.info(f"Extracted {len(all_sections)} sections")

        # 5) Chunking improves retrieval quality and keeps context sizes reasonable.
        chunks = refine_chunks(
            all_sections, 
            chunk_size=settings.MAX_CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP
        )

        # 6) Create embeddings and persist them to a local vector DB.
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
