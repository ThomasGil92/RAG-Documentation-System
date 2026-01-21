# RAG Documentation System

A production-ready **Retrieval-Augmented Generation (RAG)** system for querying documentation using semantic search and LLM-powered answers. Built with FastAPI, LangChain, ChromaDB, and OpenAI.

**Modular architecture** with clean separation of concerns for maintainability and extensibility.

## 🚀 Features

- **Intelligent Web Crawling**: Automatically discovers and indexes documentation pages using Selenium
- **Semantic Search**: Uses OpenAI embeddings and ChromaDB for accurate context retrieval
- **LLM-Powered Answers**: Generates natural language answers using GPT-4o-mini
- **REST API**: Clean FastAPI endpoints for indexing and querying
- **Smart Document Processing**: Hierarchical HTML parsing with section-aware chunking
- **Source Attribution**: Returns source URLs for transparency and verification
- **Configurable**: Environment-based configuration for API keys and parameters

## 📋 Table of Contents

- [Architecture](#architecture)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [API Endpoints](#api-endpoints)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Development](#development)
- [Troubleshooting](#troubleshooting)

## 🏗️ Architecture

The system follows a **modular architecture** with clear separation of responsibilities:

```
┌─────────────────────────────────────────────────────────┐
│                      API Layer                          │
│              (FastAPI Routes & App)                     │
└───────────────────────┬─────────────────────────────────┘
                        │
        ┌───────────────┼───────────────┐
        │               │               │
        ▼               ▼               ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│   Scraping   │ │   Parsing    │ │     RAG      │
│              │ │              │ │              │
│ • Crawler    │ │ • HTML Parser│ │ • Retriever  │
│ • Fetcher    │ │ • Chunker    │ │ • Chain      │
└──────────────┘ └──────────────┘ └──────┬───────┘
                                          │
                                          ▼
                                  ┌──────────────┐
                                  │ VectorStore  │
                                  │   Manager    │
                                  └──────────────┘
```

### Pipeline Flow

**Indexing:**
```
Web Crawling → HTML Fetching → HTML Parsing → Text Chunking → Embedding → Vector Store
```

**Querying:**
```
User Question → Semantic Search → Context Retrieval → LLM Generation → Answer + Sources
```

## 📦 Installation

### Prerequisites

- Python 3.8+
- Chrome/Chromium browser (for Selenium)(tuto: `https://www.youtube.com/watch?v=Yh4CnDL44O8`)
- OpenAI API key

### Steps

1. **Clone the repository**
```bash
git clone <repository-url>
cd RAG-test
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure environment variables**
```bash
cp .env.model .env
# Edit .env and add your OpenAI API key
```

## ⚙️ Configuration

Create a `.env` file in the project root:

```env
# Required
OPENAI_API_KEY=sk-your-openai-api-key-here

# Optional (defaults provided)
MAX_CHUNK_SIZE=900
CHUNK_OVERLAP=120
SIMILARITY_THRESHOLD=0.6
```

### Configuration Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `OPENAI_API_KEY` | Your OpenAI API key | **Required** |
| `MAX_CHUNK_SIZE` | Maximum characters per chunk | 900 |
| `CHUNK_OVERLAP` | Overlap between chunks | 120 |
| `SIMILARITY_THRESHOLD` | Minimum similarity score (0-1) | 0.6 |

## 🎯 Usage

### Start the Server

```bash
uvicorn app:app --reload
```

Or using Python directly:
```bash
python app.py
```

The API will be available at `http://localhost:8000`

### Interactive API Documentation

Visit `http://localhost:8000/docs` for Swagger UI documentation.

### Quick Start Example

1. **Index documentation** (first time only):
```bash
curl -X POST "http://localhost:8000/urls?prefix=https://nextjs.org/docs/app/getting-started/fetching-data"
```

2. **Query the documentation**:
```bash
curl "http://localhost:8000/?question=How%20do%20I%20fetch%20data%20in%20Next.js?"
```

## 🔌 API Endpoints

### `POST /urls` - Index Documentation

Crawls and indexes documentation pages into the vector store.

**Query Parameters:**
- `prefix` (string, required): Base URL to start crawling from
- `allowed_domains` (array, optional): Override allowed domains

**Example:**
```bash
curl -X POST "http://localhost:8000/urls?prefix=https://nextjs.org/docs"
```

**Response:**
```json
{
  "status": "success",
  "pages_indexed": 42,
  "chunks_created": 387,
  "duration_seconds": 45.23
}
```

### `GET /` - Query Documentation

Query the indexed documentation using natural language.

**Query Parameters:**
- `question` (string, required, min 3 chars): Your question

**Example:**
```bash
curl "http://localhost:8000/?question=How%20to%20use%20server%20components?"
```

**Response:**
```json
{
  "answer": "Server Components in Next.js allow you to...",
  "duration_seconds": 1.23,
  "sources": [
    "https://nextjs.org/docs/app/building-your-application/rendering/server-components",
    "https://nextjs.org/docs/app/building-your-application/data-fetching"
  ]
}
```

### `GET /health` - Health Check

Check system status and vector store availability.

**Example:**
```bash
curl "http://localhost:8000/health"
```

**Response:**
```json
{
  "status": "healthy",
  "vectorstore_exists": true,
  "timestamp": "2026-01-21T14:15:30.123456"
}
```

### `DELETE /index` - Clear Index

Remove all indexed documents and embeddings.

**Example:**
```bash
curl -X DELETE "http://localhost:8000/index"
```

**Response:**
```json
{
  "status": "success",
  "message": "Vector store cleared"
}
```

## 🔍 How It Works

### 1. Web Crawling (`src/core/scraping/`)

**Crawler** (`crawler.py`):
- Uses **Selenium** with headless Chrome to discover pages
- Executes JavaScript to find dynamically loaded links
- Implements **BFS (Breadth-First Search)** for systematic exploration
- Filters URLs by domain and prefix for security
- Returns deduplicated list of discovered pages

**Fetcher** (`fetcher.py`):
- Fetches HTML content using requests (sync) or httpx (async)
- Handles errors gracefully with proper logging
- Supports timeout configuration

### 2. HTML Parsing (`src/core/parsing/`)

**HTML Parser** (`html_parser.py`):
- Uses **BeautifulSoup** to parse HTML content
- Removes non-content elements (nav, footer, scripts)
- Extracts hierarchical structure (h1, h2, h3, h4)
- Creates structured documents with rich metadata:
  - Page title
  - Section headers (h2, h3, h4)
  - Source URL
  - Content

**Chunker** (`chunker.py`):
- Uses **RecursiveCharacterTextSplitter** from LangChain
- Splits large documents into semantic chunks
- Maintains context with configurable overlap
- Preserves metadata across chunks

### 3. Vector Storage (`src/core/vectorstore/`)

**VectorStore Manager** (`manager.py`):
- Centralized class for managing ChromaDB operations
- Embeds chunks using **OpenAI Embeddings** (text-embedding-3-small)
- Stores vectors in **ChromaDB** (local, persistent)
- Enables fast similarity search
- Database persisted to `./doc_db` directory
- Provides methods: `build()`, `load()`, `exists()`, `clear()`

### 4. RAG Pipeline (`src/core/rag/`)

**Retriever** (`retriever.py`):
- Converts user question to embedding
- Performs semantic search in ChromaDB
- Filters results by similarity threshold
- Retrieves top-k most relevant chunks

**Chain** (`chain.py`):
- Uses **GPT-4o-mini** for cost-effective generation
- Constructs prompt with retrieved context
- Generates natural language answer using LangChain LCEL
- Returns answer with source attribution

### 5. API Layer (`src/api/`)

**Routes** (`routes.py`):
- Defines all REST endpoints
- Orchestrates the complete pipeline
- Handles errors and validation

**App** (`app.py`):
- FastAPI application configuration
- Includes router and middleware

## 📁 Project Structure

```
RAG-test/
├── app.py                      # Main entry point
├── config_settings.py          # Configuration management
├── requirements.txt            # Python dependencies
├── .env.model                  # Environment template
├── .env                        # Your environment variables (gitignored)
├── doc_db/                     # ChromaDB vector store (gitignored)
├── src/                        # Source code (modular architecture)
│   ├── api/                    # API Layer
│   │   ├── app.py              # FastAPI application
│   │   └── routes.py           # API endpoints
│   ├── core/                   # Business Logic Layer
│   │   ├── scraping/           # Web crawling
│   │   │   ├── crawler.py      # Page discovery (Selenium)
│   │   │   └── fetcher.py      # HTML fetching
│   │   ├── parsing/            # Content processing
│   │   │   ├── html_parser.py  # HTML parsing
│   │   │   └── chunker.py      # Text chunking
│   │   ├── vectorstore/        # Vector database
│   │   │   └── manager.py      # VectorStore manager class
│   │   └── rag/                # RAG pipeline
│   │       ├── retriever.py    # Semantic retrieval
│   │       └── chain.py        # RAG chain (LangChain)
│   ├── models/                 # Data models
│   │   └── schemas.py          # Pydantic schemas
│   └── utils/                  # Utilities
│       └── validation.py       # URL validation
└── README.md                   # This file
```

### Key Components

**Entry Point:**
- **`app.py`**: Main application entry point

**API Layer:**
- **`src/api/app.py`**: FastAPI application configuration
- **`src/api/routes.py`**: REST API endpoints

**Core Business Logic:**
- **`src/core/scraping/`**: Web crawling and HTML fetching
- **`src/core/parsing/`**: HTML parsing and text chunking
- **`src/core/vectorstore/`**: ChromaDB management
- **`src/core/rag/`**: RAG pipeline (retrieval + generation)

**Supporting Modules:**
- **`src/models/schemas.py`**: Pydantic request/response models
- **`src/utils/validation.py`**: URL validation utilities
- **`config_settings.py`**: Environment-based configuration

## 🛠️ Development

### Running Tests

```bash
pytest
```

### Code Style

```bash
# Format code
black .

# Lint code
flake8 .
```

### Adding New Features

1. **Custom Domains**: Modify `ALLOWED_DOMAINS` in `src/api/routes.py`
2. **Different LLM**: Change model in `src/core/rag/chain.py` (`create_rag_chain()`)
3. **Chunk Size**: Adjust `MAX_CHUNK_SIZE` in `.env`
4. **Similarity Threshold**: Modify `SIMILARITY_THRESHOLD` in `.env`
5. **New Endpoints**: Add routes in `src/api/routes.py`
6. **Custom Parsing**: Extend `src/core/parsing/html_parser.py`

### Architecture Benefits

- **Modularity**: Each module has a single responsibility
- **Testability**: Easy to test components in isolation
- **Maintainability**: Clear code organization
- **Extensibility**: Simple to add new features
- **Reusability**: Independent modules can be reused

## 🐛 Troubleshooting

### ChromeDriver Issues

If Selenium fails to find ChromeDriver:
```bash
pip install --upgrade webdriver-manager
```

### OpenAI API Errors

- Verify your API key is correct in `.env`
- Check your OpenAI account has credits
- Ensure API key has proper permissions

### Vector Store Not Found

If you get "Vector store not found" error:
1. Index documentation first using `POST /urls`
2. Check that `./doc_db` directory exists
3. Verify write permissions on the directory

### Memory Issues

If indexing large documentation:
- Reduce `max_pages` parameter in `discover_pages()`
- Decrease `MAX_CHUNK_SIZE` in `.env`
- Process documentation in smaller batches

### Slow Crawling

To speed up page discovery:
- Reduce `wait_time` in `src/core/scraping/crawler.py` (`discover_pages()`, default: 1 second)
- Use parallel fetching (modify `src/core/scraping/fetcher.py`)

## 📊 Performance Tips

1. **Indexing**: First-time indexing can take several minutes for large documentation sites
2. **Queries**: Typical query response time is 1-3 seconds
3. **Caching**: ChromaDB caches embeddings for fast subsequent queries
4. **Batch Processing**: Index multiple pages at once for efficiency

## 🔒 Security

- **Domain Whitelist**: Only allowed domains can be crawled
- **URL Validation**: All URLs validated before fetching
- **API Key**: Never commit `.env` file to version control
- **Rate Limiting**: Consider adding rate limiting for production

## 📝 License

This project is provided as-is for educational and development purposes.

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📧 Support

For issues and questions:
- Open an issue on GitHub
- Check existing issues for solutions
- Review the troubleshooting section

---

**Built with ❤️ using FastAPI, LangChain, ChromaDB, and OpenAI**
