"""
Monitoring and metrics utilities for the Local AI Research Assistant.

This module provides Prometheus metrics and monitoring capabilities.
"""

import time
from typing import Callable, Any
from functools import wraps

from prometheus_client import Counter, Histogram, Gauge, Info
from fastapi import FastAPI, Request, Response

from src.core.logging import get_logger

logger = get_logger(__name__)

# Prometheus metrics
REQUEST_COUNT = Counter(
    'http_requests_total',
    'Total HTTP requests',
    ['method', 'endpoint', 'status_code']
)

REQUEST_DURATION = Histogram(
    'http_request_duration_seconds',
    'HTTP request duration in seconds',
    ['method', 'endpoint']
)

ACTIVE_CONNECTIONS = Gauge(
    'active_connections',
    'Number of active connections'
)

DOCUMENT_PROCESSING_DURATION = Histogram(
    'document_processing_duration_seconds',
    'Document processing duration in seconds',
    ['document_type']
)

EMBEDDING_GENERATION_DURATION = Histogram(
    'embedding_generation_duration_seconds',
    'Embedding generation duration in seconds',
    ['model_name']
)

LLM_INFERENCE_DURATION = Histogram(
    'llm_inference_duration_seconds',
    'LLM inference duration in seconds',
    ['model_name']
)

VECTOR_DB_OPERATIONS = Counter(
    'vector_db_operations_total',
    'Total vector database operations',
    ['operation', 'status']
)

ZOTERO_API_CALLS = Counter(
    'zotero_api_calls_total',
    'Total Zotero API calls',
    ['operation', 'status']
)

SEARCH_OPERATIONS = Histogram(
    'search_operations_duration_seconds',
    'Search operations duration in seconds',
    ['search_type']
)

APP_INFO = Info(
    'app_info',
    'Application information'
)


def setup_metrics(app: FastAPI) -> None:
    """
    Set up metrics collection for the FastAPI application.

    Args:
        app: FastAPI application instance
    """
    @app.middleware("http")
    async def metrics_middleware(request: Request, call_next: Callable) -> Response:
        """Middleware to collect HTTP metrics."""
        start_time = time.time()

        # Increment active connections
        ACTIVE_CONNECTIONS.inc()

        try:
            response = await call_next(request)

            # Record metrics
            REQUEST_COUNT.labels(
                method=request.method,
                endpoint=request.url.path,
                status_code=response.status_code
            ).inc()

            REQUEST_DURATION.labels(
                method=request.method,
                endpoint=request.url.path
            ).observe(time.time() - start_time)

            return response

        except Exception as e:
            # Record error metrics
            REQUEST_COUNT.labels(
                method=request.method,
                endpoint=request.url.path,
                status_code=500
            ).inc()

            logger.error(f"Request failed: {e}")
            raise

        finally:
            # Decrement active connections
            ACTIVE_CONNECTIONS.dec()

    # Set application info
    from src.core.config import settings
    APP_INFO.info({
        'name': settings.APP_NAME,
        'version': settings.APP_VERSION
    })

    logger.info("Metrics collection initialized")


def track_document_processing(document_type: str = "unknown"):
    """
    Decorator to track document processing duration.

    Args:
        document_type: Type of document being processed
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            start_time = time.time()
            try:
                result = await func(*args, **kwargs)
                return result
            finally:
                duration = time.time() - start_time
                DOCUMENT_PROCESSING_DURATION.labels(
                    document_type=document_type
                ).observe(duration)
        return wrapper
    return decorator


def track_embedding_generation(model_name: str):
    """
    Decorator to track embedding generation duration.

    Args:
        model_name: Name of the embedding model
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            start_time = time.time()
            try:
                result = await func(*args, **kwargs)
                return result
            finally:
                duration = time.time() - start_time
                EMBEDDING_GENERATION_DURATION.labels(
                    model_name=model_name
                ).observe(duration)
        return wrapper
    return decorator


def track_llm_inference(model_name: str):
    """
    Decorator to track LLM inference duration.

    Args:
        model_name: Name of the LLM model
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            start_time = time.time()
            try:
                result = await func(*args, **kwargs)
                return result
            finally:
                duration = time.time() - start_time
                LLM_INFERENCE_DURATION.labels(
                    model_name=model_name
                ).observe(duration)
        return wrapper
    return decorator


def track_vector_db_operation(operation: str):
    """
    Decorator to track vector database operations.

    Args:
        operation: Type of operation (insert, search, delete, etc.)
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                result = await func(*args, **kwargs)
                VECTOR_DB_OPERATIONS.labels(
                    operation=operation,
                    status="success"
                ).inc()
                return result
            except Exception as e:
                VECTOR_DB_OPERATIONS.labels(
                    operation=operation,
                    status="error"
                ).inc()
                raise
        return wrapper
    return decorator


def track_zotero_api_call(operation: str):
    """
    Decorator to track Zotero API calls.

    Args:
        operation: Type of API operation
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                result = await func(*args, **kwargs)
                ZOTERO_API_CALLS.labels(
                    operation=operation,
                    status="success"
                ).inc()
                return result
            except Exception as e:
                ZOTERO_API_CALLS.labels(
                    operation=operation,
                    status="error"
                ).inc()
                raise
        return wrapper
    return decorator


def track_vector_operations(operation: str):
    """
    Decorator to track vector database operations with timing.

    Args:
        operation: Type of vector operation (store, search, delete, etc.)
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                result = await func(*args, **kwargs)
                VECTOR_DB_OPERATIONS.labels(
                    operation=operation,
                    status="success"
                ).inc()
                return result
            except Exception as e:
                VECTOR_DB_OPERATIONS.labels(
                    operation=operation,
                    status="error"
                ).inc()
                raise
        return wrapper
    return decorator


def track_search_operations(search_type: str):
    """
    Decorator to track search operations duration.

    Args:
        search_type: Type of search operation
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            start_time = time.time()
            try:
                result = await func(*args, **kwargs)
                return result
            finally:
                duration = time.time() - start_time
                SEARCH_OPERATIONS.labels(
                    search_type=search_type
                ).observe(duration)
        return wrapper
    return decorator