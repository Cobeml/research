# Local AI Research Assistant

A sophisticated local AI research assistant that integrates deeply with Zotero to provide AI-powered document analysis, insight generation, and research connections. Built with cutting-edge 2025 technologies and optimized for RTX 5070 Ti hardware.

## =€ Features

### Core Capabilities
- **Local AI Processing**: Runs Qwen3-8B model locally with vLLM for privacy and performance
- **Zotero Integration**: Seamless bidirectional sync with Zotero libraries
- **Document Processing**: Multi-format support (PDF, DOCX, HTML, TXT) with advanced OCR
- **Semantic Search**: Vector-based similarity search using BGE-M3 embeddings
- **Insight Generation**: AI-powered research insights, summaries, and analysis
- **Research Connections**: Automatic discovery of relationships between documents
- **Real-time Processing**: Asynchronous document processing with progress tracking

### Advanced Features
- **Cross-Document Analysis**: Find contradictions, gaps, and connections across your library
- **Citation Network Analysis**: Visualize and analyze citation relationships
- **Research Trend Detection**: Identify emerging topics and declining areas
- **Multi-language Support**: OCR and processing in 100+ languages
- **Performance Monitoring**: Built-in metrics and health monitoring

## <× Architecture

### Technology Stack
- **Backend**: FastAPI with AsyncIO for high-performance API
- **Database**: PostgreSQL for metadata + Redis for caching/tasks
- **Vector Database**: Qdrant for semantic search (2-3x faster than alternatives)
- **AI Models**:
  - **LLM**: Qwen3-8B with Q4_K_M quantization (~5GB VRAM)
  - **Embeddings**: BGE-M3 for multi-language support
- **Document Processing**: PyMuPDF + Nougat for scientific papers + PaddleOCR
- **Deployment**: Docker with production-ready configuration

### Performance Optimizations
- **vLLM Deployment**: 3.23x faster than Ollama for production workloads
- **PagedAttention**: Efficient memory management for large context windows
- **RQ Task Queue**: 10x faster than Celery for background processing
- **Connection Pooling**: Optimized database connections
- **Caching Strategy**: Redis-based result caching

## =Ë Prerequisites

### Hardware Requirements
- **GPU**: RTX 5070 Ti 16GB (or equivalent with 16GB+ VRAM)
- **CPU**: 8+ cores (modern architecture)
- **RAM**: 32GB minimum (64GB recommended)
- **Storage**: NVMe SSD with 100GB+ free space
- **PSU**: 850W Gold-rated minimum

### Software Requirements
- Docker and Docker Compose
- Python 3.11+ (for development)
- Git
- CUDA 12.0+ drivers

## =€ Quick Start

### 1. Clone the Repository
```bash
git clone <repository-url>
cd research
```

### 2. Configure Environment
```bash
cp .env.example .env
# Edit .env with your configuration
```

**Required Configuration:**
```env
# Zotero API Configuration
ZOTERO_API_KEY=your_zotero_api_key_here
ZOTERO_USER_ID=your_user_id_here
ZOTERO_LIBRARY_TYPE=user

# Database URLs (using Docker defaults)
DATABASE_URL=postgresql+asyncpg://research_user:research_pass@localhost:5432/research_db
REDIS_URL=redis://localhost:6379/0

# Security
SECRET_KEY=your-super-secret-key-change-this-in-production
```

### 3. Start Services
```bash
# Start all services (PostgreSQL, Redis, Qdrant, Application)
docker-compose up -d

# View logs
docker-compose logs -f app
```

### 4. Access the Application
- **API Documentation**: http://localhost:8000/api/v1/docs
- **Health Check**: http://localhost:8000/health
- **Metrics**: http://localhost:8000/metrics

## =' Development Setup

### 1. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\\Scripts\\activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Set Up Database
```bash
# Start only database services
docker-compose up -d postgres redis qdrant

# Run database migrations
alembic upgrade head
```

### 4. Run Development Server
```bash
# Set development environment
export DEBUG=true
export RELOAD=true

# Start the application
python -m src.main
```

## =Ú API Usage

### Document Management
```python
import httpx

# Upload a document
async with httpx.AsyncClient() as client:
    with open("paper.pdf", "rb") as f:
        response = await client.post(
            "http://localhost:8000/api/v1/documents/upload",
            files={"file": f},
            data={"title": "Research Paper"}
        )
    document = response.json()
```

### Semantic Search
```python
# Search documents
search_request = {
    "query": "machine learning applications",
    "limit": 10,
    "include_content": True
}

response = await client.post(
    "http://localhost:8000/api/v1/search/documents",
    json=search_request
)
results = response.json()
```

### Zotero Integration
```python
# Sync with Zotero
sync_request = {
    "full_sync": False,
    "sync_attachments": True,
    "background": True
}

response = await client.post(
    "http://localhost:8000/api/v1/zotero/sync",
    json=sync_request
)
```

## =' Configuration

### Environment Variables

#### Core Settings
- `DATABASE_URL`: PostgreSQL connection string
- `REDIS_URL`: Redis connection string
- `SECRET_KEY`: JWT signing key

#### Zotero Configuration
- `ZOTERO_API_KEY`: Your Zotero API key
- `ZOTERO_USER_ID`: Your Zotero user ID
- `ZOTERO_LIBRARY_TYPE`: "user" or "group"
- `ZOTERO_GROUP_ID`: Group ID (if using group library)

#### AI Model Configuration
- `MODEL_NAME`: LLM model name (default: Qwen/Qwen3-8B-Instruct)
- `MODEL_QUANTIZATION`: Quantization method (default: q4_k_m)
- `EMBEDDING_MODEL`: Embedding model (default: BAAI/bge-m3)
- `VLLM_GPU_MEMORY_UTILIZATION`: GPU memory usage (default: 0.8)

#### Performance Settings
- `MAX_WORKERS`: Number of worker processes
- `CHUNK_SIZE`: Document chunk size for processing
- `EMBEDDING_BATCH_SIZE`: Batch size for embedding generation

### Getting Zotero API Credentials

1. Go to https://www.zotero.org/settings/keys
2. Create a new private key with read/write permissions
3. Note your User ID from the "Your userID for use in API calls" section
4. Add both to your `.env` file

## =3 Docker Deployment

### Production Deployment
```bash
# Build and start production services
docker-compose -f docker-compose.yml -f docker-compose.prod.yml up -d

# Scale workers
docker-compose up -d --scale worker=3
```

### Environment-Specific Configurations
- **Development**: Full logging, code reloading, debug endpoints
- **Production**: Optimized for performance, security hardening, monitoring

## =Ê Monitoring and Metrics

### Health Checks
```bash
# Basic health check
curl http://localhost:8000/health

# Detailed health check
curl http://localhost:8000/api/v1/health/detailed
```

### Prometheus Metrics
- Request latency and throughput
- Document processing times
- LLM inference performance
- Vector database operations
- Zotero API call statistics

### Logging
- Structured JSON logging in production
- Configurable log levels and rotation
- Error tracking and alerting

## = Troubleshooting

### Common Issues

#### GPU Memory Issues
```bash
# Check GPU memory usage
nvidia-smi

# Reduce memory utilization in .env
VLLM_GPU_MEMORY_UTILIZATION=0.6
```

#### Database Connection Issues
```bash
# Check database status
docker-compose logs postgres

# Reset database
docker-compose down -v
docker-compose up -d postgres
```

#### Zotero Sync Issues
```bash
# Check Zotero service logs
docker-compose logs app | grep -i zotero

# Test API connection
curl -H "Zotero-API-Key: YOUR_KEY" "https://api.zotero.org/users/YOUR_ID/items?limit=1"
```

### Performance Optimization

#### For Lower-End Hardware
```env
# Use smaller model
MODEL_NAME=Qwen/Qwen3-4B-Instruct

# Reduce batch sizes
EMBEDDING_BATCH_SIZE=16
CHUNK_SIZE=512

# Lower GPU utilization
VLLM_GPU_MEMORY_UTILIZATION=0.5
```

#### For High-End Hardware
```env
# Use larger model
MODEL_NAME=Qwen/Qwen3-14B-Instruct

# Increase batch sizes
EMBEDDING_BATCH_SIZE=64
CHUNK_SIZE=2048

# Higher GPU utilization
VLLM_GPU_MEMORY_UTILIZATION=0.9
```

## >ê Testing

### Run Tests
```bash
# Unit tests
pytest tests/unit/

# Integration tests
pytest tests/integration/

# With coverage
pytest --cov=src tests/
```

### Load Testing
```bash
# Install testing tools
pip install locust

# Run load tests
locust -f tests/load/test_api.py --host=http://localhost:8000
```

## > Contributing

### Development Workflow
1. Fork the repository
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Make your changes
4. Add tests for new functionality
5. Run the test suite: `pytest`
6. Commit your changes: `git commit -m 'Add amazing feature'`
7. Push to the branch: `git push origin feature/amazing-feature`
8. Open a Pull Request

### Code Style
- Follow PEP 8 guidelines
- Use type hints for all functions
- Add docstrings for public methods
- Run `black` and `isort` for formatting

## =Ä License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## =O Acknowledgments

- **Qwen Team**: For the excellent Qwen3 models
- **vLLM Team**: For the high-performance inference engine
- **Zotero**: For the powerful reference management platform
- **BGE Team**: For state-of-the-art embedding models
- **Qdrant**: For the fast vector database
- **FastAPI**: For the modern Python web framework

## =Þ Support

### Documentation
- [Implementation Roadmap](IMPLEMENTATION_ROADMAP.md)
- [API Documentation](http://localhost:8000/api/v1/docs) (when running)
- [Architecture Guide](docs/architecture.md) (planned)

### Getting Help
- = **Bug Reports**: Open an issue with detailed reproduction steps
- =¡ **Feature Requests**: Describe your use case and proposed solution
- =¬ **Questions**: Use discussions for general questions
- =ç **Security Issues**: Report privately to maintainers

### Roadmap
See [IMPLEMENTATION_ROADMAP.md](IMPLEMENTATION_ROADMAP.md) for detailed development phases and upcoming features.

---

**Built with d for researchers who want to leverage AI while maintaining control over their data.**