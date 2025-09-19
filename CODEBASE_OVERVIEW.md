# Local AI Research Assistant - Codebase Overview

This document provides a comprehensive overview of the codebase structure, architecture, and setup requirements for the Local AI Research Assistant.

## 🏗️ Architecture Overview

The Local AI Research Assistant is a sophisticated FastAPI-based application that integrates with Zotero to provide AI-powered document analysis, semantic search, and research insights. It's built with modern 2025 technologies and optimized for RTX 5070 Ti hardware.

### Key Components:
- **FastAPI Backend**: High-performance async API with comprehensive endpoints
- **AI/ML Stack**: Local LLM (Qwen3-8B) + BGE-M3 embeddings via vLLM
- **Vector Database**: Qdrant for semantic search capabilities
- **Document Processing**: Multi-format support with OCR and scientific paper parsing
- **Zotero Integration**: Bidirectional sync with Zotero libraries
- **Background Processing**: Redis Queue (RQ) for async document processing

## 📁 Project Structure

```
research/
├── src/                          # Main application code
│   ├── api/                      # API layer
│   │   ├── endpoints/            # API endpoint definitions
│   │   │   ├── documents.py      # Document management endpoints
│   │   │   ├── insights.py       # Research insights endpoints
│   │   │   ├── zotero.py         # Zotero integration endpoints
│   │   │   ├── health.py         # Health check endpoints
│   │   │   └── search.py         # Search endpoints (placeholder)
│   │   ├── routes/               # Route handlers
│   │   │   ├── analysis.py       # Research analysis routes
│   │   │   └── search.py         # Semantic search routes
│   │   └── api.py                # Main API router
│   ├── core/                     # Core application components
│   │   ├── config.py             # Configuration management
│   │   ├── logging.py            # Logging setup
│   │   └── security/             # Security utilities
│   ├── models/                   # Data models and schemas
│   │   ├── database.py           # Database connection and base
│   │   ├── document.py           # Document data models
│   │   ├── embedding.py          # Embedding models
│   │   ├── insight.py            # Research insight models
│   │   ├── zotero.py             # Zotero data models
│   │   └── schemas/              # Pydantic schemas for API
│   │       ├── document.py       # Document schemas
│   │       ├── health.py         # Health check schemas
│   │       ├── insight.py        # Insight schemas
│   │       └── zotero.py         # Zotero schemas
│   ├── services/                 # Business logic services
│   │   ├── document.py           # Document processing service
│   │   ├── embedding.py          # Embedding generation service
│   │   ├── llm.py                # LLM interaction service
│   │   ├── vector_store.py       # Vector database service
│   │   ├── zotero.py             # Zotero integration service
│   │   ├── search.py             # Semantic search service
│   │   ├── research_analysis.py  # Research analysis orchestration
│   │   ├── prompt_templates.py   # LLM prompt templates
│   │   ├── tasks.py              # Background task definitions
│   │   └── cache_manager.py      # Caching service
│   ├── utils/                    # Utility modules
│   │   ├── text_analysis.py      # Text processing utilities
│   │   └── monitoring.py         # Monitoring and metrics
│   └── main.py                   # Application entry point
├── tests/                        # Test suite
│   ├── unit/                     # Unit tests
│   ├── integration/              # Integration tests
│   └── conftest.py               # Test configuration
├── alembic/                      # Database migrations
├── scripts/                      # Setup and utility scripts
│   └── setup.sh                  # Automated setup script
├── docs/                         # Documentation
├── docker-compose.yml            # Docker services configuration
├── Dockerfile                    # Container definition
├── requirements.txt              # Python dependencies
└── worker.py                     # Background worker entry point
```

## 🚀 Available API Endpoints

The application provides a comprehensive REST API organized into several categories:

### Health & Monitoring
- `GET /health` - Basic health check
- `GET /api/v1/health/` - Basic health status
- `GET /api/v1/health/detailed` - Detailed system health
- `GET /metrics` - Prometheus metrics (if enabled)

### Document Management (`/api/v1/documents/`)
- `GET /` - List documents with filtering and pagination
- `POST /upload` - Upload and process new documents
- `GET /{document_id}` - Get specific document details
- `PUT /{document_id}` - Update document metadata
- `DELETE /{document_id}` - Delete document
- `GET /{document_id}/chunks` - Get document chunks
- `GET /{document_id}/metadata` - Get document metadata

### Semantic Search (`/api/v1/search/`)
- `POST /documents` - Search documents using semantic similarity
- `GET /similar/{document_id}` - Find similar documents
- `POST /hybrid` - Hybrid search (vector + keyword)

### Research Analysis (`/api/v1/analysis/`)
- `POST /analyze` - Analyze single document
- `POST /compare` - Compare multiple documents
- `POST /synthesize` - Synthesize insights across documents
- `POST /gaps` - Identify research gaps
- `POST /trends` - Analyze research trends

### Research Insights (`/api/v1/insights/`)
- `GET /` - List insights with filtering
- `POST /` - Create new insight
- `GET /{insight_id}` - Get specific insight
- `PUT /{insight_id}` - Update insight
- `DELETE /{insight_id}` - Delete insight
- `POST /analyze` - Generate insights for document
- `POST /connections` - Create research connections
- `POST /discover` - Discover connections between documents

### Zotero Integration (`/api/v1/zotero/`)
- `GET /items` - List Zotero items
- `GET /items/{item_key}` - Get specific Zotero item
- `GET /collections` - List Zotero collections
- `GET /collections/{collection_key}` - Get specific collection
- `POST /sync` - Sync with Zotero library
- `GET /sync/status` - Get sync status

## 🔧 Core Services

### 1. Document Processing Service
**Location**: `src/services/document.py`
- Multi-format document processing (PDF, DOCX, HTML, TXT)
- OCR with PaddleOCR for scanned documents
- Scientific paper parsing with Nougat
- Semantic chunking with context enrichment
- Metadata extraction and validation

### 2. Embedding Service
**Location**: `src/services/embedding.py`
- BGE-M3 model for multilingual embeddings
- Batch processing for efficiency
- Caching and optimization features
- FP16 precision for memory efficiency

### 3. LLM Service
**Location**: `src/services/llm.py`
- vLLM deployment with Qwen3-8B model
- Q4_K_M quantization for memory efficiency
- Structured output parsing
- Chain-of-thought reasoning capabilities

### 4. Vector Store Service
**Location**: `src/services/vector_store.py`
- Qdrant integration for vector storage
- Hybrid search capabilities
- Collection management
- Performance optimizations

### 5. Zotero Service
**Location**: `src/services/zotero.py`
- PyZotero integration for API access
- Bidirectional synchronization
- Attachment download and processing
- Metadata mapping and validation

### 6. Research Analysis Service
**Location**: `src/services/research_analysis.py`
- Orchestrates AI-powered research workflows
- Multi-document analysis and comparison
- Research gap identification
- Trend analysis and pattern recognition

## 💾 Database Schema

The application uses PostgreSQL with the following main entities:

### Core Tables:
- **documents**: Document metadata and content
- **document_chunks**: Text chunks with embeddings
- **document_metadata**: Extended metadata fields
- **insights**: AI-generated research insights
- **research_connections**: Relationships between documents
- **zotero_items**: Synced Zotero items
- **zotero_collections**: Zotero collections
- **zotero_sync_state**: Synchronization tracking

### Vector Storage:
- **Qdrant Collections**: Vector embeddings for semantic search

## 🛠️ Technology Stack

### Backend Framework
- **FastAPI**: Modern, high-performance web framework
- **Uvicorn**: ASGI server with async support
- **SQLAlchemy**: ORM with async support
- **Alembic**: Database migrations
- **Pydantic**: Data validation and serialization

### AI/ML Stack
- **vLLM**: High-performance LLM inference
- **Transformers**: Hugging Face model integration
- **Sentence Transformers**: Embedding model support
- **PyTorch**: Deep learning framework
- **BGE-M3**: Multilingual embedding model

### Data Storage
- **PostgreSQL**: Primary database
- **Redis**: Caching and task queue
- **Qdrant**: Vector database for embeddings

### Document Processing
- **PyMuPDF**: PDF parsing and text extraction
- **PaddleOCR**: OCR for scanned documents
- **BeautifulSoup**: HTML processing
- **python-docx**: DOCX file support

### Integration
- **PyZotero**: Zotero API integration
- **httpx**: Async HTTP client
- **aiofiles**: Async file operations

### Monitoring & Deployment
- **Prometheus**: Metrics collection
- **Docker**: Containerization
- **RQ**: Background task processing

## 🚦 Getting Started

### Prerequisites
- **Hardware**: RTX 5070 Ti 16GB (or equivalent)
- **Software**: Docker, Docker Compose, Python 3.11+, CUDA 12.0+

### Quick Setup
1. **Clone and setup environment:**
   ```bash
   git clone <repository-url>
   cd research
   cp .env.example .env  # Configure your environment variables
   ```

2. **Get Zotero API credentials:**
   - Visit https://www.zotero.org/settings/keys
   - Create a private key with read/write permissions
   - Add credentials to your `.env` file

3. **Start services:**
   ```bash
   # Use the automated setup script
   bash scripts/setup.sh
   
   # Or manually start services
   docker-compose up -d
   ```

4. **Access the application:**
   - API Documentation: http://localhost:8000/api/v1/docs
   - Health Check: http://localhost:8000/health
   - Metrics: http://localhost:8000/metrics

### Development Setup
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start database services only
docker-compose up -d postgres redis qdrant

# Run migrations
alembic upgrade head

# Start development server
export DEBUG=true
export RELOAD=true
python -m src.main
```

## 📊 Performance Characteristics

### Expected Performance (RTX 5070 Ti):
- **LLM Inference**: 25-35 tokens/second
- **Document Processing**: <30 seconds per academic paper
- **Embedding Generation**: <5 seconds per document chunk
- **API Response Time**: <200ms for standard queries
- **Concurrent Users**: 50+ simultaneous users

### Memory Usage:
- **GPU VRAM**: ~5GB for Qwen3-8B model
- **System RAM**: 8-16GB typical usage
- **Storage**: ~100GB for models and processed documents

## 🔍 Key Features

### AI-Powered Research
- **Document Analysis**: Automatic summarization and insight extraction
- **Semantic Search**: Vector-based similarity search across documents
- **Cross-Document Intelligence**: Find connections and contradictions
- **Research Gap Analysis**: Identify opportunities and missing areas
- **Trend Detection**: Analyze patterns across research literature

### Zotero Integration
- **Bidirectional Sync**: Keep Zotero library in sync with local analysis
- **Attachment Processing**: Automatically process PDF attachments
- **Metadata Enhancement**: Enrich Zotero items with AI-generated insights
- **Collection Management**: Organize and analyze document collections

### Advanced Processing
- **Multi-Format Support**: PDF, DOCX, HTML, TXT with OCR capabilities
- **Scientific Paper Parsing**: Specialized handling for academic papers
- **Context-Aware Chunking**: Intelligent text segmentation
- **Multilingual Support**: Process documents in 100+ languages

## 🐛 Troubleshooting

### Common Issues:

1. **GPU Memory Errors**:
   - Reduce `VLLM_GPU_MEMORY_UTILIZATION` in `.env`
   - Use smaller model: `MODEL_NAME=Qwen/Qwen3-4B-Instruct`

2. **Database Connection Issues**:
   - Ensure PostgreSQL is running: `docker-compose up -d postgres`
   - Check connection string in `.env`

3. **Zotero API Errors**:
   - Verify API key and permissions
   - Check rate limits and connection

4. **Service Startup Issues**:
   - Check logs: `docker-compose logs -f app`
   - Verify all required environment variables are set

### Useful Commands:
```bash
# Check service status
docker-compose ps

# View logs
docker-compose logs -f app

# Run tests
pytest tests/

# Check database
docker-compose exec postgres psql -U research_user -d research_db

# Monitor GPU usage
nvidia-smi
```

## 📚 Additional Resources

- **Environment Setup**: See `ENVIRONMENT_SETUP_GUIDE.md`
- **Implementation Roadmap**: See `IMPLEMENTATION_ROADMAP.md`
- **API Documentation**: http://localhost:8000/api/v1/docs (when running)
- **Setup Script**: `scripts/setup.sh`

This codebase represents a production-ready AI research assistant with comprehensive features for document processing, semantic search, and research analysis, all optimized for local deployment on modern GPU hardware.
