"""Retriever utilities for RAG.
 
 In a RAG pipeline, retrieval is the step that selects which chunks of text will
 be passed to the LLM as "ground truth" context.
 
 This module wraps Chroma similarity search and applies a simple distance
 threshold so we only keep results that are close enough to the query.
 """

from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from typing import List
import logging

logger = logging.getLogger(__name__)


def retrieve_with_threshold(
    query: str, 
    vectorstore: Chroma, 
    k: int = 5, 
    max_distance: float = 0.6
) -> List[Document]:
    """Retrieve up to `k` documents and keep only those within `max_distance`.
 
     Notes for students:
     - `similarity_search_with_score` returns (Document, score) pairs.
     - With Chroma + embeddings, the score is typically a distance (lower is
       better). We keep documents whose distance is <= `max_distance`.
 
     If you notice the system hallucinating, one lever is to tighten
     `max_distance` so the LLM sees fewer irrelevant chunks.
     """
    try:
        results = vectorstore.similarity_search_with_score(query, k=k)
        filtered = [doc for doc, score in results if score <= max_distance]

        logger.info(
            f"Retrieved {len(filtered)}/{len(results)} documents above threshold"
        )
        for doc, score in results[:3]:
            logger.debug(
                f"Score: {score:.3f} | Section: {doc.metadata.get('h2', 'N/A')}"
            )

        return filtered

    except Exception as e:
        logger.error(f"Error during retrieval: {str(e)}")
        return []
