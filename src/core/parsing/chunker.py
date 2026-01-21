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
