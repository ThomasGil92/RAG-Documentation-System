from pathlib import Path
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from typing import List
from fastapi import HTTPException
import logging
import shutil

logger = logging.getLogger(__name__)


class VectorStoreManager:
    def __init__(self, db_path: Path, openai_api_key: str):
        self.db_path = db_path
        self.openai_api_key = openai_api_key
        self.embeddings = OpenAIEmbeddings(api_key=openai_api_key)
    
    def exists(self) -> bool:
        return self.db_path.exists() and any(self.db_path.iterdir())
    
    def build(self, documents: List[Document]) -> Chroma:
        if not documents:
            raise ValueError("No documents to index")

        try:
            logger.info(f"Building vector store with {len(documents)} documents")

            if self.exists():
                shutil.rmtree(self.db_path)
                logger.info("Removed existing vector store")

            self.db_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created directory: {self.db_path}")

            vectorstore = Chroma.from_documents(
                documents=documents, 
                embedding=self.embeddings, 
                persist_directory=str(self.db_path)
            )
            logger.info("Vector store created and persisted successfully")
            return vectorstore

        except Exception as e:
            logger.error(f"Error building vector store: {str(e)}")
            raise HTTPException(
                status_code=500, detail=f"Failed to build vector store: {str(e)}"
            )
    
    def load(self) -> Chroma:
        if not self.exists():
            raise HTTPException(
                status_code=404,
                detail="Vector store not found. Please index documents first using /urls endpoint",
            )

        try:
            vectorstore = Chroma(
                persist_directory=str(self.db_path), 
                embedding_function=self.embeddings
            )
            logger.info("Vector store loaded successfully")
            return vectorstore
        except Exception as e:
            logger.error(f"Error loading vector store: {str(e)}")
            raise HTTPException(
                status_code=500, detail=f"Failed to load vector store: {str(e)}"
            )
    
    def clear(self) -> None:
        if self.exists():
            shutil.rmtree(self.db_path)
            logger.info("Vector store cleared")
