"""
API Router for the Local AI Research Assistant.

This module defines the main API router that includes all endpoint routers.
"""

from fastapi import APIRouter

from src.api.endpoints import (
    documents,
    insights,
    zotero,
    health,
)
from src.api.routes import search, analysis

# Create the main API router
api_router = APIRouter()

# Include all endpoint routers
api_router.include_router(
    health.router,
    prefix="/health",
    tags=["health"]
)

api_router.include_router(
    documents.router,
    prefix="/documents",
    tags=["documents"]
)

api_router.include_router(
    search.router,
    prefix="/search",
    tags=["search"]
)

api_router.include_router(
    analysis.router,
    prefix="/analysis",
    tags=["analysis"]
)

api_router.include_router(
    insights.router,
    prefix="/insights",
    tags=["insights"]
)

api_router.include_router(
    zotero.router,
    prefix="/zotero",
    tags=["zotero"]
)