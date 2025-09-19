"""
Configuration settings for the Local AI Research Assistant.

This module defines all configuration settings using Pydantic settings management
with environment variable support.
"""

from typing import Optional, List
from pydantic import BaseModel, field_validator
from pydantic_settings import BaseSettings
try:
    from pydantic import PostgresDsn, RedisDsn
except ImportError:
    # For newer versions of pydantic, these may be in different locations
    PostgresDsn = str
    RedisDsn = str


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    # Database Configuration
    DATABASE_URL: PostgresDsn
    DATABASE_POOL_SIZE: int = 20
    DATABASE_MAX_OVERFLOW: int = 0

    # Redis Configuration
    REDIS_URL: RedisDsn
    REDIS_CACHE_TTL: int = 3600

    # Zotero Configuration
    ZOTERO_API_KEY: str
    ZOTERO_USER_ID: str
    ZOTERO_LIBRARY_TYPE: str = "user"
    ZOTERO_GROUP_ID: Optional[str] = None

    # AI/ML Configuration
    MODEL_NAME: str = "Qwen/Qwen2.5-7B-Instruct"
    MODEL_QUANTIZATION: str = "q4_k_m"
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    VLLM_GPU_MEMORY_UTILIZATION: float = 0.8
    VLLM_MAX_MODEL_LEN: int = 32768

    # Vector Database Configuration
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_GRPC_PORT: int = 6334
    QDRANT_COLLECTION_NAME: str = "research_documents"
    QDRANT_API_KEY: Optional[str] = None
    EMBEDDING_DIMENSION: int = 1024  # BGE-M3 embedding dimension

    # API Configuration
    API_V1_STR: str = "/api/v1"
    SECRET_KEY: str
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    ALGORITHM: str = "HS256"

    # Application Settings
    APP_NAME: str = "Local AI Research Assistant"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"
    MAX_WORKERS: int = 4

    # File Processing Configuration
    MAX_FILE_SIZE: int = 50  # MB
    ALLOWED_EXTENSIONS: List[str] = [".pdf", ".txt", ".docx", ".html"]
    TEMP_DIR: str = "./temp_files"
    PROCESSED_DIR: str = "./processed_docs"

    # Performance Settings
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    MAX_CHUNKS_PER_DOCUMENT: int = 500
    EMBEDDING_BATCH_SIZE: int = 32

    # Rate Limiting
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_REQUESTS: int = 100
    RATE_LIMIT_WINDOW: int = 60  # seconds

    # Monitoring and Logging
    ENABLE_METRICS: bool = True
    METRICS_PORT: int = 8001
    LOG_FILE: str = "./logs/app.log"
    LOG_ROTATION: str = "10MB"
    LOG_RETENTION: int = 30  # days

    # Development Settings
    RELOAD: bool = False
    WORKERS: int = 1

    # Optional: External API Keys
    OPENAI_API_KEY: Optional[str] = None
    VOYAGE_API_KEY: Optional[str] = None

    @field_validator("ZOTERO_LIBRARY_TYPE")
    def validate_library_type(cls, v):
        """Validate Zotero library type."""
        if v not in ["user", "group"]:
            raise ValueError("ZOTERO_LIBRARY_TYPE must be 'user' or 'group'")
        return v

    @field_validator("LOG_LEVEL")
    def validate_log_level(cls, v):
        """Validate log level."""
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if v.upper() not in valid_levels:
            raise ValueError(f"LOG_LEVEL must be one of: {valid_levels}")
        return v.upper()

    @field_validator("ALLOWED_EXTENSIONS")
    def validate_extensions(cls, v):
        """Ensure all extensions start with a dot."""
        return [ext if ext.startswith('.') else f'.{ext}' for ext in v]

    model_config = {
        "env_file": None,
        "env_file_encoding": "utf-8",
        "case_sensitive": True
    }


# Create settings instance
settings = Settings()