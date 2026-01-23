"""HTTP fetching helpers.
 
 This module provides:
 - a simple synchronous batch fetcher (`fetch_html_pages`) used during indexing,
 - an async single-page fetcher (`fetch_html`) that can be used in async flows.
 
 Students: in a real crawler you might prefer async concurrency for speed.
 This project keeps things straightforward and focuses on the RAG pipeline.
 """

import requests
import httpx
from fastapi import HTTPException
import logging

logger = logging.getLogger(__name__)


def fetch_html_pages(urls: list[str], timeout: int = 10) -> dict[str, str]:
    """Fetch multiple pages (synchronously) and return a mapping url -> HTML."""
    html_pages = {}
    
    for url in urls:
        print(f"Fetching HTML: {url}")
        
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            html_pages[url] = response.text
        except requests.RequestException as e:
            print(f"Error fetching {url}: {e}")
    
    return html_pages


async def fetch_html(url: str, timeout: int = 10) -> str:
    """Fetch a single page asynchronously and return its HTML.
 
     Raises FastAPI `HTTPException` so the API layer can return proper HTTP errors.
     """
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(url, timeout=timeout)
            response.raise_for_status()
            logger.info(f"Successfully fetched: {url}")
            return response.text
    except httpx.HTTPError as e:
        logger.error(f"HTTP error fetching {url}: {str(e)}")
        raise HTTPException(status_code=502, detail=f"Failed to fetch URL: {str(e)}")
    except Exception as e:
        logger.error(f"Unexpected error fetching {url}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")
