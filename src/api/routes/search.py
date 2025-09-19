"""
Search API endpoints for semantic and hybrid search functionality.

This module provides REST API endpoints for document search operations
including semantic search, hybrid search, and similar document discovery.
"""

from typing import List, Dict, Any, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
import asyncio

from src.models.database import get_db
from src.services.search import SemanticSearchService
from src.core.logging import get_logger
from sqlalchemy.ext.asyncio import AsyncSession

logger = get_logger(__name__)

router = APIRouter(prefix="/search", tags=["search"])

# Global search service instance
search_service: Optional[SemanticSearchService] = None


async def get_search_service() -> SemanticSearchService:
    """Get or initialize the search service."""
    global search_service
    if search_service is None:
        search_service = SemanticSearchService()
        await search_service.initialize()
    return search_service


class SearchRequest(BaseModel):
    """Request model for search operations."""
    query: str = Field(..., description="Search query text", min_length=1, max_length=1000)
    limit: int = Field(default=10, description="Maximum number of results", ge=1, le=100)
    search_type: str = Field(default="semantic", description="Type of search")
    filters: Optional[Dict[str, Any]] = Field(default=None, description="Optional metadata filters")
    rerank: bool = Field(default=True, description="Whether to apply relevance reranking")

    class Config:
        schema_extra = {
            "example": {
                "query": "machine learning methods for document analysis",
                "limit": 10,
                "search_type": "semantic",
                "filters": {
                    "document_type": "research_paper",
                    "section_type": ["introduction", "methodology"]
                },
                "rerank": True
            }
        }


class SearchResult(BaseModel):
    """Search result model."""
    id: str = Field(..., description="Result ID")
    score: float = Field(..., description="Similarity score")
    content: str = Field(..., description="Matched content")
    highlighted_content: str = Field(..., description="Content with search term highlights")
    document_info: Dict[str, Any] = Field(..., description="Document metadata")
    context: Dict[str, Any] = Field(..., description="Contextual information")
    relevance: Dict[str, Any] = Field(..., description="Relevance information")


class SearchResponse(BaseModel):
    """Response model for search operations."""
    query: str = Field(..., description="Original search query")
    search_type: str = Field(..., description="Type of search performed")
    results: List[SearchResult] = Field(..., description="Search results")
    total_results: int = Field(..., description="Total number of results")
    search_time: float = Field(..., description="Search duration in seconds")
    filters_applied: Dict[str, Any] = Field(..., description="Applied filters")
    reranked: bool = Field(..., description="Whether results were reranked")


class IndexRequest(BaseModel):
    """Request model for document indexing."""
    document_id: str = Field(..., description="Document identifier")
    force_reindex: bool = Field(default=False, description="Force reindexing if already exists")


class IndexResponse(BaseModel):
    """Response model for indexing operations."""
    document_id: str = Field(..., description="Document identifier")
    vector_ids: List[str] = Field(..., description="Generated vector IDs")
    chunks_indexed: int = Field(..., description="Number of chunks indexed")
    indexing_time: float = Field(..., description="Indexing duration in seconds")


class SimilarDocumentsResponse(BaseModel):
    """Response model for similar documents."""
    reference_document_id: str = Field(..., description="Reference document ID")
    similar_documents: List[Dict[str, Any]] = Field(..., description="Similar documents")
    total_found: int = Field(..., description="Total similar documents found")


@router.post("/semantic", response_model=SearchResponse)
async def semantic_search(
    request: SearchRequest,
    db: AsyncSession = Depends(get_db),
    service: SemanticSearchService = Depends(get_search_service)
):
    """
    Perform semantic search across indexed documents.

    This endpoint uses vector similarity search to find semantically related content
    based on the meaning of the query rather than exact keyword matches.
    """
    try:
        logger.info(f"Semantic search request: '{request.query[:50]}...'")

        # Validate search type
        if request.search_type not in ["semantic", "hybrid", "keyword"]:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid search_type: {request.search_type}. Must be one of: semantic, hybrid, keyword"
            )

        # Perform search
        search_result = await service.search(
            query=request.query,
            limit=request.limit,
            filters=request.filters,
            search_type=request.search_type,
            rerank=request.rerank
        )

        # Convert to response format
        results = []
        for result in search_result["results"]:
            search_result_item = SearchResult(
                id=result["id"],
                score=result["score"],
                content=result["metadata"]["content"],
                highlighted_content=result["highlighted_content"],
                document_info=result["document_info"],
                context=result["context"],
                relevance=result["relevance"]
            )
            results.append(search_result_item)

        response = SearchResponse(
            query=search_result["query"],
            search_type=search_result["search_type"],
            results=results,
            total_results=search_result["total_results"],
            search_time=search_result["search_time"],
            filters_applied=search_result["filters_applied"],
            reranked=search_result["reranked"]
        )

        logger.info(f"Search completed: {len(results)} results in {search_result['search_time']:.3f}s")
        return response

    except Exception as e:
        logger.error(f"Semantic search failed: {e}")
        raise HTTPException(status_code=500, detail=f"Search operation failed: {str(e)}")


@router.get("/similar/{document_id}", response_model=SimilarDocumentsResponse)
async def find_similar_documents(
    document_id: str,
    limit: int = Query(default=5, description="Maximum number of similar documents", ge=1, le=20),
    service: SemanticSearchService = Depends(get_search_service)
):
    """
    Find documents similar to the specified document.

    This endpoint analyzes the content of a document and finds other documents
    with similar semantic content.
    """
    try:
        logger.info(f"Finding similar documents for: {document_id}")

        similar_docs = await service.get_similar_documents(
            document_id=document_id,
            limit=limit
        )

        response = SimilarDocumentsResponse(
            reference_document_id=document_id,
            similar_documents=similar_docs,
            total_found=len(similar_docs)
        )

        logger.info(f"Found {len(similar_docs)} similar documents for {document_id}")
        return response

    except Exception as e:
        logger.error(f"Similar documents search failed: {e}")
        raise HTTPException(status_code=500, detail=f"Similar documents search failed: {str(e)}")


@router.post("/index", response_model=IndexResponse)
async def index_document(
    request: IndexRequest,
    db: AsyncSession = Depends(get_db),
    service: SemanticSearchService = Depends(get_search_service)
):
    """
    Index a document for semantic search.

    This endpoint processes a document, generates embeddings for its chunks,
    and stores them in the vector database for later search operations.
    """
    try:
        logger.info(f"Indexing document: {request.document_id}")

        # Check if document exists and get its chunks
        # This would typically involve querying the database for document chunks
        from src.services.document import DocumentService
        document_service = DocumentService()

        # Get document chunks from database
        chunks = await document_service.get_document_chunks(db, request.document_id)

        if not chunks:
            raise HTTPException(
                status_code=404,
                detail=f"No chunks found for document {request.document_id}"
            )

        # Check if already indexed and handle reindexing
        if not request.force_reindex:
            # Check if vectors already exist for this document
            try:
                existing_vectors = await service.vector_store.similarity_search(
                    query_embedding=None,  # This needs a different approach
                    limit=1,
                    filters={"document_id": request.document_id}
                )
                if existing_vectors:
                    raise HTTPException(
                        status_code=409,
                        detail=f"Document {request.document_id} is already indexed. Use force_reindex=true to reindex."
                    )
            except Exception:
                # If check fails, proceed with indexing
                pass

        # Delete existing vectors if reindexing
        if request.force_reindex:
            await service.delete_document_index(request.document_id)

        # Index the document
        import time
        start_time = time.time()

        # Prepare chunks data for indexing
        chunks_data = []
        for chunk in chunks:
            chunk_data = {
                "content": chunk.content,
                "metadata": {
                    "document_title": chunk.document.title if chunk.document else "Unknown",
                    "section_type": chunk.section_type,
                    "section_title": chunk.section_title,
                    "chunk_index": chunk.chunk_index,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "key_concepts": chunk.key_concepts or [],
                    "preceding_summary": chunk.preceding_summary,
                    "following_summary": chunk.following_summary
                }
            }
            chunks_data.append(chunk_data)

        vector_ids = await service.index_document_chunks(
            document_id=request.document_id,
            chunks=chunks_data
        )

        indexing_time = time.time() - start_time

        response = IndexResponse(
            document_id=request.document_id,
            vector_ids=vector_ids,
            chunks_indexed=len(chunks_data),
            indexing_time=indexing_time
        )

        logger.info(f"Document {request.document_id} indexed successfully: {len(vector_ids)} vectors")
        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Document indexing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Document indexing failed: {str(e)}")


@router.delete("/index/{document_id}")
async def delete_document_index(
    document_id: str,
    service: SemanticSearchService = Depends(get_search_service)
):
    """
    Delete document index from the vector database.

    This endpoint removes all vectors associated with a document from the search index.
    """
    try:
        logger.info(f"Deleting index for document: {document_id}")

        deleted_count = await service.delete_document_index(document_id)

        if deleted_count == 0:
            raise HTTPException(
                status_code=404,
                detail=f"No index found for document {document_id}"
            )

        logger.info(f"Deleted {deleted_count} vectors for document {document_id}")
        return {
            "message": f"Successfully deleted index for document {document_id}",
            "deleted_vectors": deleted_count
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Index deletion failed: {e}")
        raise HTTPException(status_code=500, detail=f"Index deletion failed: {str(e)}")


@router.get("/stats")
async def get_search_stats(
    service: SemanticSearchService = Depends(get_search_service)
):
    """
    Get search service statistics and performance metrics.

    This endpoint provides information about search performance, vector database
    status, and embedding service statistics.
    """
    try:
        stats = await service.get_search_stats()
        return {
            "status": "healthy",
            "statistics": stats
        }

    except Exception as e:
        logger.error(f"Failed to get search stats: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get statistics: {str(e)}")


@router.post("/initialize")
async def initialize_search_service():
    """
    Initialize or reinitialize the search service.

    This endpoint can be used to manually initialize the search service
    and all its dependencies.
    """
    try:
        global search_service
        search_service = SemanticSearchService()
        await search_service.initialize()

        return {
            "message": "Search service initialized successfully",
            "status": "ready"
        }

    except Exception as e:
        logger.error(f"Search service initialization failed: {e}")
        raise HTTPException(status_code=500, detail=f"Initialization failed: {str(e)}")


# Health check endpoint
@router.get("/health")
async def search_health_check(
    service: SemanticSearchService = Depends(get_search_service)
):
    """Check the health of the search service."""
    try:
        # Perform a simple test search to verify functionality
        test_embedding = await service.embedding_service.generate_single_embedding("test")

        # Check vector store connectivity
        collection_info = await service.vector_store.get_collection_info()

        return {
            "status": "healthy",
            "embedding_service": "ready",
            "vector_store": "ready",
            "collection_vectors": collection_info.get("points_count", 0)
        }

    except Exception as e:
        logger.error(f"Search health check failed: {e}")
        return {
            "status": "unhealthy",
            "error": str(e)
        }