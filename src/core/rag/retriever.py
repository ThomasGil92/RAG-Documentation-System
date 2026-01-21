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
