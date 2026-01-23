"""Text chunking utilities.
 
 In a RAG system, we rarely embed entire pages as one big document.
 Instead, we split content into overlapping chunks so that:
 - retrieval is more precise (the vector search can find the exact relevant part),
 - prompts stay within model context limits,
 - sources can be traced back to smaller sections.
 
 This module provides a single helper that uses LangChain's
 `RecursiveCharacterTextSplitter`.
 """

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List
import logging

logger = logging.getLogger(__name__)


def refine_chunks(
    documents: List[Document], 
    chunk_size: int = 900, 
    chunk_overlap: int = 120
) -> List[Document]:
    """Split a list of `Document` objects into smaller, overlapping chunks.
 
     Parameters
     - documents: Parsed sections extracted from HTML.
     - chunk_size: Target size (in characters) for each chunk.
     - chunk_overlap: Overlap (in characters) between consecutive chunks.
 
     The overlap helps preserve continuity when an important idea sits on the
     boundary between two chunks.
     """
    if not documents:
        return []

    try:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
        refined = splitter.split_documents(documents)
        logger.info(f"Refined {len(documents)} documents into {len(refined)} chunks")
        return refined
    except Exception as e:
        logger.error(f"Error refining chunks: {str(e)}")
        return documents
