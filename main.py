"""RAG (Retrieval-Augmented Generation) Documentation System

This script implements a complete RAG pipeline for documentation querying:
1. Web scraping: Crawls and fetches documentation pages
2. Document processing: Parses HTML and creates structured chunks
3. Vector storage: Embeds documents and stores them in Chroma vector database
4. Semantic search: Retrieves relevant context based on user queries
5. LLM generation: Uses OpenAI GPT to generate answers from retrieved context

The system exposes a FastAPI REST API with endpoints for:
- Indexing documentation (POST /urls)
- Querying documentation (GET /)
- Health checks (GET /health)
- Clearing the index (DELETE /index)
"""

import logging
import httpx
from bs4 import BeautifulSoup
from typing import List, Optional
from pathlib import Path
from datetime import datetime
from urllib.parse import urlparse

# LangChain components for RAG pipeline
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Application configuration and dependencies
from config_settings import settings
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, HttpUrl

# Custom modules for page discovery and HTML fetching
from find_all_pages import discover_pages, fetch_html_pages

# Configure structured logging for tracking system operations
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# System Configuration
DB_PATH = Path("./doc_db")  # Local directory for persisting the Chroma vector database
ALLOWED_DOMAINS = ["nextjs.org"]  # Whitelist of domains allowed for crawling (security measure)


# Initialize FastAPI application with metadata
app = FastAPI(
    title="Movie SQL Agent API",
    description="Natural language to SQL query API for movie database",
    version="1.0.0",
)

# ---------------------------------------------------------
# Pydantic Models for API Request/Response Validation
# ---------------------------------------------------------


class IndexRequest(BaseModel):
    """Request model for indexing documentation."""
    prefix: HttpUrl  # Base URL to start crawling from
    allowed_domains: Optional[List[str]] = None  # Optional domain whitelist override


class QueryResponse(BaseModel):
    """Response model for documentation queries."""
    answer: str  # Generated answer from the LLM
    duration_seconds: float  # Query processing time
    sources: List[str]  # URLs of documents used to generate the answer


# ---------------------------------------------------------
# 1. HTML Fetching with Error Handling
# ---------------------------------------------------------


async def fetch_html(url: str, timeout: int = 10) -> str:
    """Fetch HTML content from a URL with proper error handling.
    
    Args:
        url: The URL to fetch
        timeout: Request timeout in seconds (default: 10)
        
    Returns:
        str: Raw HTML content of the page
        
    Raises:
        HTTPException: If the request fails or times out
    """
    try:
        # Use async HTTP client for non-blocking requests
        async with httpx.AsyncClient() as client:
            response = await client.get(url, timeout=timeout)
            response.raise_for_status()  # Raise exception for 4xx/5xx status codes
            logger.info(f"Successfully fetched: {url}")
            return response.text
    except httpx.HTTPError as e:
        logger.error(f"HTTP error fetching {url}: {str(e)}")
        raise HTTPException(status_code=502, detail=f"Failed to fetch URL: {str(e)}")
    except Exception as e:
        logger.error(f"Unexpected error fetching {url}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")


# ---------------------------------------------------------
# 2. URL Validation (Security Layer)
# ---------------------------------------------------------


def validate_url(url: str, allowed_domains: List[str]) -> bool:
    """Validate that a URL belongs to an allowed domain.
    
    This is a security measure to prevent crawling arbitrary websites.
    Only URLs with http/https schemes and matching allowed domains are accepted.
    
    Args:
        url: The URL to validate
        allowed_domains: List of allowed domain names
        
    Returns:
        bool: True if URL is valid and allowed, False otherwise
    """
    try:
        parsed = urlparse(url)
        # Check: Must use http/https AND domain must match allowed list
        is_valid = parsed.scheme in ["http", "https"] and any(
            parsed.netloc.endswith(domain) for domain in allowed_domains
        )
        if not is_valid:
            logger.warning(f"URL rejected: {url} (domain not in allowed list)")
        return is_valid
    except Exception as e:
        logger.error(f"Error validating URL {url}: {str(e)}")
        return False


# ---------------------------------------------------------
# 3. HTML Parsing and Structured Document Creation
# ---------------------------------------------------------


def parse_doc_sections(html: str, url: str) -> List[Document]:
    """Parse HTML content and create structured document chunks.
    
    This function:
    1. Cleans the HTML by removing navigation, footer, scripts, etc.
    2. Extracts the page title from the h1 tag
    3. Processes content hierarchically (h2, h3, h4, paragraphs, code blocks)
    4. Creates Document objects with rich metadata (page title, section headers, URL)
    5. Buffers content between headers to create coherent chunks
    
    Args:
        html: Raw HTML content to parse
        url: Source URL (stored in metadata for citation)
        
    Returns:
        List[Document]: List of structured document chunks with metadata
    """
    try:
        soup = BeautifulSoup(html, "html.parser")

        # Clean HTML: Remove non-content elements (navigation, footer, scripts, etc.)
        for tag in soup(["nav", "footer", "aside", "script", "style"]):
            tag.decompose()

        # Extract page title from h1 tag
        h1 = soup.find("h1")
        page_title = h1.get_text(strip=True) if h1 else "Documentation"

        # Initialize document collection and tracking variables
        documents: List[Document] = []
        current_h2 = None  # Track current section (h2)
        current_h3 = None  # Track current subsection (h3)
        current_h4 = None  # Track current sub-subsection (h4)
        buffer: List[str] = []  # Buffer to accumulate content between headers

        def flush_buffer():
            """Create a Document from the current buffer and reset it.
            
            This is called when we encounter a new section header or reach the end.
            It creates a Document with all accumulated content and hierarchical metadata.
            """
            if not buffer:
                return
            content = "\n".join(buffer)
            # Skip empty or very short chunks (less than 20 characters)
            if len(content.strip()) < 20:
                return

            # Create Document with content and hierarchical metadata
            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "page": page_title,
                        "h2": current_h2 or "Introduction",
                        "h3": current_h3,
                        "h4": current_h4,
                        "url": url,
                    },
                )
            )
            buffer.clear()

        # Process all relevant HTML tags in document order
        for tag in soup.find_all(["h2", "h3", "h4", "p", "li", "pre", "code"]):
            # H2: Major section - flush previous content and start new section
            if tag.name == "h2":
                flush_buffer()
                current_h2 = tag.get_text(strip=True)
                current_h3 = None  # Reset subsections
                current_h4 = None
                buffer.append(f"Section: {current_h2}")
                continue

            # H3: Subsection - update tracking and add to buffer
            if tag.name == "h3":
                current_h3 = tag.get_text(strip=True)
                current_h4 = None  # Reset sub-subsections
                buffer.append(f"Subsection: {current_h3}")
                continue

            # H4: Sub-subsection - update tracking and add to buffer
            if tag.name == "h4":
                current_h4 = tag.get_text(strip=True)
                buffer.append(f"Sub-subsection: {current_h4}")
                continue

            # PRE: Code blocks - preserve formatting and label as examples
            if tag.name == "pre":
                code_text = tag.get_text()
                if code_text.strip():
                    buffer.append(f"Example:\n{code_text}")
                continue

            # CODE: Inline code snippets (not inside pre tags)
            if tag.name == "code" and tag.parent.name != "pre":
                code_text = tag.get_text()
                if code_text.strip():
                    buffer.append(f"Code: {code_text}")
                continue

            # LI: List items - format with bullet points
            if tag.name == "li":
                li_text = tag.get_text(strip=True)
                if li_text:
                    buffer.append(f"- {li_text}")
                continue

            # P: Paragraphs - skip very short ones (likely noise)
            text = tag.get_text(" ", strip=True)
            if text and len(text) > 10:
                buffer.append(text)

        # Flush any remaining content in the buffer
        flush_buffer()
        logger.info(f"Parsed {len(documents)} sections from {url}")
        return documents

    except Exception as e:
        logger.error(f"Error parsing HTML from {url}: {str(e)}")
        return []  # Return empty list on error to allow processing to continue


# ---------------------------------------------------------
# 4. Document Chunking (Text Splitting)
# ---------------------------------------------------------


def refine_chunks(documents: List[Document]) -> List[Document]:
    """Split large documents into smaller, overlapping chunks.
    
    This is crucial for RAG systems because:
    1. Embeddings work better on focused, coherent text segments
    2. Smaller chunks improve retrieval precision
    3. Overlapping ensures context isn't lost at chunk boundaries
    
    Args:
        documents: List of parsed documents (potentially large)
        
    Returns:
        List[Document]: List of smaller, overlapping chunks with preserved metadata
    """
    if not documents:
        return []

    try:
        # RecursiveCharacterTextSplitter splits text intelligently:
        # - Tries to split on paragraph breaks first (\n\n)
        # - Falls back to line breaks (\n), then sentences (. ), then words ( )
        # - Maintains chunk_overlap to preserve context across boundaries
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=(
                settings.MAX_CHUNK_SIZE if hasattr(settings, "MAX_CHUNK_SIZE") else 900
            ),
            chunk_overlap=(
                settings.CHUNK_OVERLAP if hasattr(settings, "CHUNK_OVERLAP") else 120
            ),
            separators=["\n\n", "\n", ". ", " ", ""],  # Priority order for splitting
            length_function=len,
        )
        refined = splitter.split_documents(documents)
        logger.info(f"Refined {len(documents)} documents into {len(refined)} chunks")
        return refined
    except Exception as e:
        logger.error(f"Error refining chunks: {str(e)}")
        return documents  # Return original documents if splitting fails


# ---------------------------------------------------------
# 5. Vector Store Management (Chroma Database)
# ---------------------------------------------------------


def vectorstore_exists() -> bool:
    """Check if the vector store database already exists on disk.
    
    Returns:
        bool: True if the database directory exists and is not empty
    """
    return DB_PATH.exists() and any(DB_PATH.iterdir())


def build_vectorstore(documents: List[Document]) -> Chroma:
    """Build and persist a vector store from document chunks.
    
    This function:
    1. Creates embeddings for each document using OpenAI's embedding model
    2. Stores the embeddings in a Chroma vector database
    3. Persists the database to disk for reuse
    
    The vector store enables semantic search: queries are embedded and compared
    to document embeddings using cosine similarity (or L2 distance).
    
    Args:
        documents: List of document chunks to embed and store
        
    Returns:
        Chroma: The created vector store instance
        
    Raises:
        ValueError: If no documents are provided
        HTTPException: If vector store creation fails
    """
    if not documents:
        raise ValueError("No documents to index")

    try:
        logger.info(f"Building vector store with {len(documents)} documents")
        # Initialize OpenAI embeddings (converts text to high-dimensional vectors)
        embeddings = OpenAIEmbeddings(api_key=settings.OPENAI_API_KEY)

        # Remove existing vector store if present (fresh indexing)
        if vectorstore_exists():
            import shutil

            shutil.rmtree(DB_PATH)
            logger.info("Removed existing vector store")

        # Create database directory
        DB_PATH.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {DB_PATH}")

        # Create Chroma vector store: embeds all documents and persists to disk
        vectorstore = Chroma.from_documents(
            documents=documents, embedding=embeddings, persist_directory=str(DB_PATH)
        )
        logger.info("Vector store created and persisted successfully")
        return vectorstore

    except Exception as e:
        logger.error(f"Error building vector store: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Failed to build vector store: {str(e)}"
        )


def load_vectorstore() -> Chroma:
    """Load an existing vector store from disk.
    
    Returns:
        Chroma: The loaded vector store instance
        
    Raises:
        HTTPException: If vector store doesn't exist or loading fails
    """
    if not vectorstore_exists():
        raise HTTPException(
            status_code=404,
            detail="Vector store not found. Please index documents first using /urls endpoint",
        )

    try:
        # Must use the same embedding function that was used during indexing
        embeddings = OpenAIEmbeddings(api_key=settings.OPENAI_API_KEY)
        vectorstore = Chroma(
            persist_directory=str(DB_PATH), embedding_function=embeddings
        )
        logger.info("Vector store loaded successfully")
        return vectorstore
    except Exception as e:
        logger.error(f"Error loading vector store: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Failed to load vector store: {str(e)}"
        )

# ---------------------------------------------------------
# 6. Semantic Retrieval with Similarity Threshold
# ---------------------------------------------------------


def retrieve_with_threshold(
    query: str, vectorstore: Chroma, k: int = 5, max_distance: float = 0.6
) -> List[Document]:
    """Retrieve the most relevant documents for a query using semantic search.
    
    How it works:
    1. Query is embedded into a vector using the same embedding model
    2. Vector database finds the k nearest document embeddings (using L2 distance)
    3. Results are filtered by a distance threshold to ensure quality
    
    Important: With Chroma's L2 distance, LOWER scores mean MORE similar.
    A score of 0 = identical, higher scores = less similar.
    
    Args:
        query: User's question or search query
        vectorstore: Chroma vector database to search
        k: Number of top results to retrieve (default: 5)
        max_distance: Maximum L2 distance threshold (default: 0.6)
        
    Returns:
        List[Document]: Filtered list of relevant documents
    """
    try:
        # Perform similarity search with scores (L2 distance)
        results = vectorstore.similarity_search_with_score(query, k=k)

        # Filter: Keep only documents with LOW distance (high similarity)
        # Lower L2 distance = more similar
        filtered = [doc for doc, score in results if score <= max_distance]

        logger.info(
            f"Retrieved {len(filtered)}/{len(results)} documents above threshold"
        )
        # Log top 3 results for debugging
        for doc, score in results[:3]:
            logger.debug(
                f"Score: {score:.3f} | Section: {doc.metadata.get('h2', 'N/A')}"
            )

        return filtered

    except Exception as e:
        logger.error(f"Error during retrieval: {str(e)}")
        return []  # Return empty list on error


# ---------------------------------------------------------
# 7. RAG Chain (Retrieval-Augmented Generation Pipeline)
# ---------------------------------------------------------

# Prompt template that instructs the LLM to answer ONLY from provided context
# This prevents hallucination and ensures answers are grounded in the documentation
PROMPT_TEMPLATE = """Tu es un assistant technique spécialisé dans la documentation.

RÈGLES STRICTES:
1. Réponds UNIQUEMENT à partir du contexte fourni ci-dessous
2. Tu peux reformuler et synthétiser, mais n'ajoute AUCUNE information externe
3. Si le contexte ne permet pas de répondre, dis exactement:
   "Cette information n'est pas présente dans la documentation fournie."
4. Cite les sections pertinentes quand c'est utile
5. Sois précis et concis

Contexte:
{context}

Question: {question}

Réponse:"""

prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)


def create_rag_chain(vectorstore: Chroma):
    """Create a complete RAG (Retrieval-Augmented Generation) chain.
    
    The RAG chain combines:
    1. Retrieval: Semantic search to find relevant context
    2. Augmentation: Inject retrieved context into the prompt
    3. Generation: LLM generates answer based on context
    
    This architecture ensures answers are grounded in actual documentation
    rather than relying on the LLM's training data (which may be outdated).
    
    Args:
        vectorstore: Chroma vector database for retrieval
        
    Returns:
        tuple: (rag_chain, get_sources_function)
            - rag_chain: Callable that takes a question and returns an answer
            - get_sources_function: Callable that returns the documents used
    """
    try:
        # Initialize OpenAI LLM with temperature=0 for deterministic outputs
        llm = ChatOpenAI(
            model="gpt-4o-mini", temperature=0, api_key=settings.OPENAI_API_KEY
        )

        retrieved_docs = []  # Track retrieved documents for source attribution

        def retrieve(question: str) -> str:
            """Retrieve relevant context for the question.
            
            This function is called automatically by the RAG chain.
            It performs semantic search and formats the results as context.
            """
            nonlocal retrieved_docs
            docs = retrieve_with_threshold(question, vectorstore)
            retrieved_docs = docs  # Save for source attribution

            if not docs:
                logger.warning(f"No relevant context for: {question[:100]}")
                return "AUCUN_CONTEXTE_PERTINENT"

            # Format retrieved documents with source citations
            context = "\n\n---\n\n".join(
                f"[Source: {d.metadata.get('page', 'N/A')} - {d.metadata.get('h2', 'N/A')}]\n{d.page_content}"
                for d in docs
            )
            return context

        # Build the RAG chain using LangChain's pipe operator (|)
        # Flow: question -> retrieve context -> format prompt -> LLM -> parse output
        rag_chain = (
            {"context": retrieve, "question": lambda x: x}
            | prompt
            | llm
            | StrOutputParser()
        )

        return rag_chain, lambda: retrieved_docs

    except Exception as e:
        logger.error(f"Error creating RAG chain: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Failed to create RAG chain: {str(e)}"
        )


# ---------------------------------------------------------
# 8. FastAPI REST API Endpoints
# ---------------------------------------------------------


@app.get("/", response_model=QueryResponse)
async def query_documentation(
    question: str = Query(
        ..., min_length=3, description="Question about the documentation"
    )
):
    """Main endpoint: Query the documentation using RAG.
    
    This endpoint:
    1. Loads the vector store
    2. Creates a RAG chain
    3. Retrieves relevant context for the question
    4. Generates an answer using the LLM
    5. Returns the answer with sources and timing
    
    Example:
        GET /?question=How do I fetch data in Next.js?
        
    Returns:
        QueryResponse: Answer, processing time, and source URLs
    """
    start_time = datetime.now()

    try:
        logger.info(f"Query received: {question[:150]}")

        # Load the persisted vector store from disk
        vectorstore = load_vectorstore()
        # Create the RAG chain (retriever + LLM)
        rag_chain, get_sources = create_rag_chain(vectorstore)

        # Execute the RAG chain: retrieve context and generate answer
        answer = rag_chain.invoke(question)
        sources = get_sources()  # Get the documents that were used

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


@app.post("/urls")
async def index_documentation(
    prefix: str = Query(description="Base URL prefix to crawl",default="https://nextjs.org/docs/app/getting-started/fetching-data"),
    allowed_domains: Optional[List[str]] = Query(
        None, description="Override allowed domains"
    ),
):
    """Index documentation pages into the vector store.
    
    This endpoint performs the complete indexing pipeline:
    1. Discovers all pages starting from the prefix URL
    2. Validates URLs against allowed domains
    3. Fetches HTML content from all pages
    4. Parses HTML and creates structured documents
    5. Splits documents into chunks
    6. Embeds chunks and stores them in the vector database
    
    Example:
        POST /urls?prefix=https://nextjs.org/docs
        
    Returns:
        dict: Status, number of pages indexed, chunks created, and duration
    """
    start_time = datetime.now()

    try:
        # Step 1: Validate the prefix URL against allowed domains
        domains = allowed_domains or ALLOWED_DOMAINS
        if not validate_url(prefix, domains):
            raise HTTPException(
                status_code=400, detail=f"URL must be from allowed domains: {domains}"
            )

        logger.info(f"Starting indexation from: {prefix}")

        # Step 2: Discover all documentation pages (crawling)
        pages = discover_pages(prefix)
        logger.info(f"Discovered {len(pages)} pages")

        if not pages:
            raise HTTPException(status_code=404, detail="No pages found to index")

        # Step 3: Filter URLs to only include allowed domains
        valid_pages = [url for url in pages if validate_url(url, domains)]
        logger.info(f"Validated {len(valid_pages)}/{len(pages)} pages")

        # Step 4: Fetch HTML content from all valid pages
        html_by_url = fetch_html_pages(valid_pages)

        # Step 5: Parse HTML and create structured documents
        all_sections = []
        for url, html in html_by_url.items():
            sections = parse_doc_sections(html, url)
            all_sections.extend(sections)

        if not all_sections:
            raise HTTPException(status_code=500, detail="No content could be extracted")

        logger.info(f"Extracted {len(all_sections)} sections")

        # Step 6: Split large documents into smaller chunks
        chunks = refine_chunks(all_sections)

        # Step 7: Build vector store (embed and persist)
        build_vectorstore(chunks)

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


@app.get("/health")
async def health_check():
    """Health check endpoint to verify system status.
    
    Returns:
        dict: System status and vector store availability
    """
    return {
        "status": "healthy",
        "vectorstore_exists": vectorstore_exists(),
        "timestamp": datetime.now().isoformat(),
    }


@app.delete("/index")
async def clear_index():
    """Clear the vector store database.
    
    This removes all indexed documents and embeddings.
    Use this before re-indexing or to free up disk space.
    
    Returns:
        dict: Status message
    """
    try:
        if vectorstore_exists():
            import shutil

            shutil.rmtree(DB_PATH)
            logger.info("Vector store cleared")
            return {"status": "success", "message": "Vector store cleared"}
        else:
            return {"status": "success", "message": "No vector store to clear"}
    except Exception as e:
        logger.error(f"Error clearing index: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to clear index: {str(e)}")
