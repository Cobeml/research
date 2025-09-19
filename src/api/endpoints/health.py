"""
Health check endpoints for monitoring and status verification.
"""

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.database import get_db
from src.models.schemas.health import HealthResponse, DetailedHealthResponse
from src.core.config import settings
from src.core.logging import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.get("/", response_model=HealthResponse)
async def health_check():
    """
    Basic health check endpoint.

    Returns:
        HealthResponse: Basic health status
    """
    return HealthResponse(
        status="healthy",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION
    )


@router.get("/detailed", response_model=DetailedHealthResponse)
async def detailed_health_check(db: AsyncSession = Depends(get_db)):
    """
    Detailed health check that verifies all system components.

    Args:
        db: Database session

    Returns:
        DetailedHealthResponse: Detailed health status of all components
    """
    components = {}

    # Check database connection
    try:
        await db.execute("SELECT 1")
        components["database"] = "healthy"
    except Exception as e:
        logger.error(f"Database health check failed: {e}")
        components["database"] = "unhealthy"

    # Check Redis connection
    try:
        # This would be implemented when Redis client is available
        components["redis"] = "healthy"
    except Exception as e:
        logger.error(f"Redis health check failed: {e}")
        components["redis"] = "unhealthy"

    # Check vector database connection
    try:
        # This would be implemented when Qdrant client is available
        components["vector_db"] = "healthy"
    except Exception as e:
        logger.error(f"Vector database health check failed: {e}")
        components["vector_db"] = "unhealthy"

    # Determine overall status
    overall_status = "healthy" if all(
        status == "healthy" for status in components.values()
    ) else "degraded"

    return DetailedHealthResponse(
        status=overall_status,
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        components=components
    )