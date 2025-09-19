# Environment Variables Setup Guide

This guide provides a comprehensive overview of all environment variables needed to set up and run the Local AI Research Assistant.

## 🚀 Quick Start

1. **Create your environment file:**
   ```bash
   cp .env.example .env  # Note: .env.example doesn't exist yet - see template below
   ```

2. **Get Zotero API credentials** (required):
   - Go to https://www.zotero.org/settings/keys
   - Create a new private key with read/write permissions
   - Note your User ID from the "Your userID for use in API calls" section

3. **Fill in the required variables** in your `.env` file

## 📋 Environment Variables Reference

### 🔴 REQUIRED VARIABLES

These variables **must** be set for the application to function:

#### Zotero Integration
```env
# Your Zotero API key (get from https://www.zotero.org/settings/keys)
ZOTERO_API_KEY=your_zotero_api_key_here

# Your Zotero User ID (found on the API keys page)
ZOTERO_USER_ID=your_user_id_here

# Library type: "user" for personal library, "group" for group library
ZOTERO_LIBRARY_TYPE=user

# Only required if using group library
ZOTERO_GROUP_ID=your_group_id_here
```

#### Database Configuration
```env
# PostgreSQL connection string
DATABASE_URL=postgresql+asyncpg://research_user:research_pass@localhost:5432/research_db

# Redis connection string
REDIS_URL=redis://localhost:6379/0
```

#### Security
```env
# JWT secret key - CHANGE THIS to a long, random string
SECRET_KEY=your-super-secret-key-change-this-in-production-make-it-long-and-random
```

### 🟡 AI/ML MODEL CONFIGURATION

These have sensible defaults but may need adjustment for your hardware:

#### Large Language Model
```env
# Model name (optimized for RTX 5070 Ti)
MODEL_NAME=Qwen/Qwen3-8B-Instruct

# Quantization method for memory efficiency
MODEL_QUANTIZATION=q4_k_m

# Maximum context length
VLLM_MAX_MODEL_LEN=32768

# GPU memory utilization (0.0-1.0, adjust for your GPU)
VLLM_GPU_MEMORY_UTILIZATION=0.8
```

#### Embeddings
```env
# Embedding model for semantic search
EMBEDDING_MODEL=BAAI/bge-m3

# Embedding dimension (BGE-M3 uses 1024)
EMBEDDING_DIMENSION=1024

# Batch size for embedding generation
EMBEDDING_BATCH_SIZE=32
```

### 🟢 OPTIONAL CONFIGURATION

These have defaults but can be customized:

#### Vector Database (Qdrant)
```env
# Qdrant host (use "qdrant" for Docker, "localhost" for local)
QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_GRPC_PORT=6334
QDRANT_COLLECTION_NAME=research_documents
QDRANT_API_KEY=  # Optional for production
```

#### Application Settings
```env
# API configuration
API_V1_STR=/api/v1
ACCESS_TOKEN_EXPIRE_MINUTES=30
ALGORITHM=HS256

# App metadata
APP_NAME=Local AI Research Assistant
APP_VERSION=1.0.0

# Development settings
DEBUG=false
LOG_LEVEL=INFO
RELOAD=false
WORKERS=1
```

#### Performance Settings
```env
# Database
DATABASE_POOL_SIZE=20
DATABASE_MAX_OVERFLOW=0

# Redis
REDIS_CACHE_TTL=3600

# Processing
MAX_WORKERS=4
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
MAX_CHUNKS_PER_DOCUMENT=500

# File handling
MAX_FILE_SIZE=50
ALLOWED_EXTENSIONS=.pdf,.txt,.docx,.html
TEMP_DIR=./temp_files
PROCESSED_DIR=./processed_docs
```

#### Monitoring
```env
# Metrics
ENABLE_METRICS=true
METRICS_PORT=8001

# Logging
LOG_FILE=./logs/app.log
LOG_ROTATION=10MB
LOG_RETENTION=30

# Rate limiting
RATE_LIMIT_ENABLED=true
RATE_LIMIT_REQUESTS=100
RATE_LIMIT_WINDOW=60
```

#### Optional External APIs
```env
# Optional: OpenAI API for fallback/comparison
OPENAI_API_KEY=

# Optional: Voyage AI for advanced embeddings
VOYAGE_API_KEY=
```

## 🔧 Hardware-Specific Optimizations

### RTX 5070 Ti 16GB (Recommended)
```env
MODEL_NAME=Qwen/Qwen3-8B-Instruct
VLLM_GPU_MEMORY_UTILIZATION=0.8
EMBEDDING_BATCH_SIZE=32
MAX_WORKERS=4
CHUNK_SIZE=1000
```

### Lower-End Hardware (RTX 4060/4070)
```env
MODEL_NAME=Qwen/Qwen3-4B-Instruct
VLLM_GPU_MEMORY_UTILIZATION=0.6
EMBEDDING_BATCH_SIZE=16
MAX_WORKERS=2
CHUNK_SIZE=512
```

### High-End Hardware (RTX 4090/5090)
```env
MODEL_NAME=Qwen/Qwen3-14B-Instruct
VLLM_GPU_MEMORY_UTILIZATION=0.9
EMBEDDING_BATCH_SIZE=64
MAX_WORKERS=6
CHUNK_SIZE=2048
```

## 🐳 Docker vs Local Development

### Docker Compose (Recommended)
When using Docker Compose, use these service names:
```env
DATABASE_URL=postgresql+asyncpg://research_user:research_pass@postgres:5432/research_db
REDIS_URL=redis://redis:6379/0
QDRANT_HOST=qdrant
```

### Local Development
For local development with external services:
```env
DATABASE_URL=postgresql+asyncpg://research_user:research_pass@localhost:5432/research_db
REDIS_URL=redis://localhost:6379/0
QDRANT_HOST=localhost
DEBUG=true
RELOAD=true
LOG_LEVEL=DEBUG
```

## 📝 Complete .env Template

Create a `.env` file with this template:

```env
# =============================================================================
# REQUIRED VARIABLES
# =============================================================================

# Zotero API Configuration
ZOTERO_API_KEY=your_zotero_api_key_here
ZOTERO_USER_ID=your_user_id_here
ZOTERO_LIBRARY_TYPE=user
ZOTERO_GROUP_ID=

# Database Configuration
DATABASE_URL=postgresql+asyncpg://research_user:research_pass@localhost:5432/research_db
REDIS_URL=redis://localhost:6379/0

# Security
SECRET_KEY=your-super-secret-key-change-this-in-production

# =============================================================================
# AI/ML CONFIGURATION (Adjust for your hardware)
# =============================================================================

# LLM Configuration
MODEL_NAME=Qwen/Qwen3-8B-Instruct
MODEL_QUANTIZATION=q4_k_m
VLLM_MAX_MODEL_LEN=32768
VLLM_GPU_MEMORY_UTILIZATION=0.8

# Embeddings
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_DIMENSION=1024
EMBEDDING_BATCH_SIZE=32

# =============================================================================
# OPTIONAL CONFIGURATION (Has sensible defaults)
# =============================================================================

# Vector Database
QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_GRPC_PORT=6334
QDRANT_COLLECTION_NAME=research_documents
QDRANT_API_KEY=

# Application
API_V1_STR=/api/v1
ACCESS_TOKEN_EXPIRE_MINUTES=30
ALGORITHM=HS256
APP_NAME=Local AI Research Assistant
APP_VERSION=1.0.0

# Development
DEBUG=false
LOG_LEVEL=INFO
RELOAD=false
WORKERS=1

# Performance
DATABASE_POOL_SIZE=20
DATABASE_MAX_OVERFLOW=0
REDIS_CACHE_TTL=3600
MAX_WORKERS=4
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
MAX_CHUNKS_PER_DOCUMENT=500

# Files
MAX_FILE_SIZE=50
ALLOWED_EXTENSIONS=.pdf,.txt,.docx,.html
TEMP_DIR=./temp_files
PROCESSED_DIR=./processed_docs

# Monitoring
ENABLE_METRICS=true
METRICS_PORT=8001
LOG_FILE=./logs/app.log
LOG_ROTATION=10MB
LOG_RETENTION=30

# Rate Limiting
RATE_LIMIT_ENABLED=true
RATE_LIMIT_REQUESTS=100
RATE_LIMIT_WINDOW=60

# Optional External APIs
OPENAI_API_KEY=
VOYAGE_API_KEY=
```

## 🔍 Getting Zotero API Credentials

### Step-by-Step Instructions:

1. **Go to Zotero API Settings:**
   - Visit https://www.zotero.org/settings/keys
   - Log in to your Zotero account

2. **Create a New Private Key:**
   - Click "Create new private key"
   - Give it a descriptive name (e.g., "Local AI Research Assistant")
   - Select permissions:
     - ✅ Allow library access
     - ✅ Allow write access
     - ✅ Allow file access (for PDF downloads)

3. **Get Your Credentials:**
   - Copy the generated API key
   - Note your User ID from the "Your userID for use in API calls" section
   - For group libraries, also note the Group ID

4. **Add to .env file:**
   ```env
   ZOTERO_API_KEY=your_actual_api_key_here
   ZOTERO_USER_ID=1234567
   ZOTERO_LIBRARY_TYPE=user
   ```

## 🧪 Testing Your Configuration

1. **Verify Zotero connection:**
   ```bash
   # Test API connection
   curl -H "Zotero-API-Key: YOUR_KEY" \
        "https://api.zotero.org/users/YOUR_ID/items?limit=1"
   ```

2. **Check services with Docker:**
   ```bash
   # Start services
   docker-compose up -d postgres redis qdrant
   
   # Check status
   docker-compose ps
   ```

3. **Run health check:**
   ```bash
   # After starting the app
   curl http://localhost:8000/health
   ```

## ⚠️ Security Notes

- **Never commit your `.env` file** to version control
- **Use strong, unique values** for `SECRET_KEY`
- **Restrict API key permissions** to minimum required
- **Use environment-specific configurations** for development/production
- **Rotate API keys periodically** for production deployments

## 🚨 Troubleshooting

### Common Issues:

1. **"Zotero API key invalid"**
   - Verify the API key is correct and has proper permissions
   - Check that the User ID matches your account

2. **"Database connection failed"**
   - Ensure PostgreSQL is running (Docker: `docker-compose up -d postgres`)
   - Verify the connection string format and credentials

3. **"GPU memory error"**
   - Reduce `VLLM_GPU_MEMORY_UTILIZATION` (try 0.6 or 0.4)
   - Use a smaller model (`Qwen/Qwen3-4B-Instruct`)

4. **"Redis connection failed"**
   - Ensure Redis is running (Docker: `docker-compose up -d redis`)
   - Check the Redis URL format

5. **"Model loading failed"**
   - Ensure you have sufficient GPU memory
   - Check that CUDA drivers are properly installed
   - Try a smaller model or lower quantization

For more troubleshooting, check the application logs:
```bash
# Docker logs
docker-compose logs -f app

# Local development
tail -f logs/app.log
```
