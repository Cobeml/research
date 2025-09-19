"""
Vector store service for managing embeddings with Qdrant.

This module provides high-performance vector storage and similarity search
using Qdrant, optimized for research document embeddings and RAG applications.
"""

import asyncio
import os
import uuid
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from datetime import datetime

from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import (
    Distance, VectorParams, CreateCollection, PointStruct,
    Filter, FieldCondition, Range, MatchValue, SearchRequest
)

from src.core.config import settings
from src.core.logging import LoggingMixin
from src.utils.monitoring import track_vector_operations


class VectorStoreService(LoggingMixin):
    """
    High-performance vector store using Qdrant for embedding storage and retrieval.

    Optimized for research documents with metadata filtering and hybrid search.
    """

    def __init__(self):
        """Initialize the vector store service."""
        self.client: Optional[QdrantClient] = None
        self.collection_name = settings.QDRANT_COLLECTION_NAME
        self.embedding_dimension = settings.EMBEDDING_DIMENSION

        # Performance tracking
        self._stats = {
            "vectors_stored": 0,
            "searches_performed": 0,
            "total_search_time": 0.0,
            "avg_search_time": 0.0,
            "cache_hits": 0
        }

    async def initialize(self) -> None:
        """
        Initialize the Qdrant client and collection.

        Sets up the vector database with optimal configuration for research documents.
        """
        self.logger.info("Initializing Qdrant vector store")

        try:
            # Initialize Qdrant client
            self.client = QdrantClient(
                host=settings.QDRANT_HOST,
                port=settings.QDRANT_PORT,
                grpc_port=settings.QDRANT_GRPC_PORT,
                prefer_grpc=True,  # Use gRPC for better performance
                timeout=30.0
            )

            # Test connection
            await asyncio.get_event_loop().run_in_executor(
                None, self.client.get_collections
            )

            # Create collection if it doesn't exist
            await self._ensure_collection_exists()

            self.logger.info("Qdrant vector store initialized successfully")

        except Exception as e:
            self.logger.error(f"Failed to initialize Qdrant: {e}")
            raise

    async def _ensure_collection_exists(self) -> None:
        """Ensure the collection exists with proper configuration."""
        try:
            # Check if collection exists
            collections = await asyncio.get_event_loop().run_in_executor(
                None, self.client.get_collections
            )

            collection_exists = any(
                col.name == self.collection_name
                for col in collections.collections
            )

            if not collection_exists:
                self.logger.info(f"Creating collection: {self.collection_name}")

                # Create collection with optimized settings
                await asyncio.get_event_loop().run_in_executor(
                    None,
                    self.client.create_collection,
                    self.collection_name,
                    VectorParams(
                        size=self.embedding_dimension,
                        distance=Distance.COSINE,  # Best for semantic similarity
                        on_disk=True  # Enable disk storage for large datasets
                    )
                )

                # Create indexes for common filter fields
                await self._create_payload_indexes()

                self.logger.info(f"Collection {self.collection_name} created successfully")
            else:
                self.logger.info(f"Collection {self.collection_name} already exists")

        except Exception as e:
            self.logger.error(f"Failed to ensure collection exists: {e}")
            raise

    async def _create_payload_indexes(self) -> None:
        """Create indexes on payload fields for faster filtering."""
        index_fields = [
            "document_id",
            "document_title",
            "section_type",
            "chunk_index",
            "created_at",
            "source"
        ]

        for field in index_fields:
            try:
                await asyncio.get_event_loop().run_in_executor(
                    None,
                    self.client.create_payload_index,
                    self.collection_name,
                    field
                )
                self.logger.debug(f"Created index for field: {field}")
            except Exception as e:
                self.logger.warning(f"Failed to create index for {field}: {e}")

    @track_vector_operations("store")
    async def store_embeddings(
        self,
        embeddings: np.ndarray,
        metadata: List[Dict[str, Any]],
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """
        Store embeddings with metadata in the vector database.

        Args:
            embeddings: Array of embeddings with shape (n, embedding_dim)
            metadata: List of metadata dictionaries for each embedding
            ids: Optional list of custom IDs, generated if not provided

        Returns:
            List of stored vector IDs
        """
        if not self.client:
            raise RuntimeError("Vector store not initialized")

        if len(embeddings) != len(metadata):
            raise ValueError("Number of embeddings must match metadata length")

        self.logger.info(f"Storing {len(embeddings)} embeddings")

        try:
            # Generate IDs if not provided
            if ids is None:
                ids = [str(uuid.uuid4()) for _ in range(len(embeddings))]

            # Prepare points for insertion
            points = []
            for i, (embedding, meta) in enumerate(zip(embeddings, metadata)):
                # Add timestamp to metadata
                meta_with_timestamp = {
                    **meta,
                    "created_at": datetime.utcnow().isoformat(),
                    "vector_id": ids[i]
                }

                point = PointStruct(
                    id=ids[i],
                    vector=embedding.tolist(),
                    payload=meta_with_timestamp
                )
                points.append(point)

            # Store in batches for better performance
            batch_size = 100
            stored_ids = []

            for i in range(0, len(points), batch_size):
                batch = points[i:i + batch_size]

                await asyncio.get_event_loop().run_in_executor(
                    None,
                    self.client.upsert,
                    self.collection_name,
                    batch
                )

                batch_ids = [point.id for point in batch]
                stored_ids.extend(batch_ids)

                self.logger.debug(f"Stored batch {i//batch_size + 1} ({len(batch)} vectors)")

            self._stats["vectors_stored"] += len(embeddings)

            self.logger.info(f"Successfully stored {len(stored_ids)} embeddings")
            return stored_ids

        except Exception as e:
            self.logger.error(f"Failed to store embeddings: {e}")
            raise

    @track_vector_operations("search")
    async def similarity_search(
        self,
        query_embedding: np.ndarray,
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        score_threshold: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Perform similarity search with optional metadata filtering.

        Args:
            query_embedding: Query vector
            limit: Maximum number of results
            filters: Optional metadata filters
            score_threshold: Minimum similarity score

        Returns:
            List of search results with metadata and scores
        """
        if not self.client:
            raise RuntimeError("Vector store not initialized")

        self.logger.info(f"Performing similarity search (limit={limit})")

        try:
            # Build filter conditions
            query_filter = None
            if filters:
                conditions = []

                for key, value in filters.items():
                    if isinstance(value, (list, tuple)):
                        # Handle list values (e.g., document_ids)
                        conditions.append(
                            FieldCondition(
                                key=key,
                                match=models.MatchAny(any=value)
                            )
                        )
                    elif isinstance(value, dict) and "range" in value:
                        # Handle range queries
                        range_val = value["range"]
                        conditions.append(
                            FieldCondition(
                                key=key,
                                range=Range(
                                    gte=range_val.get("gte"),
                                    lte=range_val.get("lte")
                                )
                            )
                        )
                    else:
                        # Handle exact matches
                        conditions.append(
                            FieldCondition(
                                key=key,
                                match=MatchValue(value=value)
                            )
                        )

                if conditions:
                    query_filter = Filter(must=conditions)

            # Perform search
            search_results = await asyncio.get_event_loop().run_in_executor(
                None,
                self.client.search,
                self.collection_name,
                query_embedding.tolist(),
                query_filter,
                limit,
                True,  # with_payload
                True   # with_vectors
            )

            # Process results
            results = []
            for result in search_results:
                if result.score >= score_threshold:
                    result_dict = {
                        "id": result.id,
                        "score": float(result.score),
                        "metadata": result.payload,
                        "vector": result.vector
                    }
                    results.append(result_dict)

            self._stats["searches_performed"] += 1

            self.logger.info(f"Found {len(results)} similar vectors")
            return results

        except Exception as e:
            self.logger.error(f"Similarity search failed: {e}")
            raise

    async def hybrid_search(
        self,
        query_embedding: np.ndarray,
        text_query: Optional[str] = None,
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        vector_weight: float = 0.7,
        text_weight: float = 0.3
    ) -> List[Dict[str, Any]]:
        """
        Perform hybrid search combining vector similarity and text matching.

        Args:
            query_embedding: Query vector for semantic search
            text_query: Optional text query for keyword matching
            limit: Maximum number of results
            filters: Optional metadata filters
            vector_weight: Weight for vector similarity (0-1)
            text_weight: Weight for text matching (0-1)

        Returns:
            List of search results with combined scores
        """
        self.logger.info(f"Performing hybrid search")

        # Get vector similarity results
        vector_results = await self.similarity_search(
            query_embedding=query_embedding,
            limit=limit * 2,  # Get more candidates for reranking
            filters=filters,
            score_threshold=0.1
        )

        if not text_query:
            # Return vector results if no text query
            return vector_results[:limit]

        # Simple text matching for now (can be enhanced with BM25)
        text_scores = {}
        query_terms = text_query.lower().split()

        for result in vector_results:
            content = result["metadata"].get("content", "").lower()
            text_score = sum(1 for term in query_terms if term in content) / len(query_terms)
            text_scores[result["id"]] = text_score

        # Combine scores
        combined_results = []
        for result in vector_results:
            vector_score = result["score"]
            text_score = text_scores.get(result["id"], 0.0)

            combined_score = (vector_weight * vector_score) + (text_weight * text_score)

            result["combined_score"] = combined_score
            result["text_score"] = text_score
            combined_results.append(result)

        # Sort by combined score and return top results
        combined_results.sort(key=lambda x: x["combined_score"], reverse=True)

        self.logger.info(f"Hybrid search returned {len(combined_results[:limit])} results")
        return combined_results[:limit]

    async def get_by_ids(self, ids: List[str]) -> List[Dict[str, Any]]:
        """
        Retrieve vectors by their IDs.

        Args:
            ids: List of vector IDs

        Returns:
            List of vectors with metadata
        """
        if not self.client:
            raise RuntimeError("Vector store not initialized")

        try:
            results = await asyncio.get_event_loop().run_in_executor(
                None,
                self.client.retrieve,
                self.collection_name,
                ids,
                True,  # with_payload
                True   # with_vectors
            )

            vectors = []
            for result in results:
                vector_dict = {
                    "id": result.id,
                    "metadata": result.payload,
                    "vector": result.vector
                }
                vectors.append(vector_dict)

            return vectors

        except Exception as e:
            self.logger.error(f"Failed to retrieve vectors by IDs: {e}")
            raise

    async def delete_by_filter(self, filters: Dict[str, Any]) -> int:
        """
        Delete vectors matching the given filters.

        Args:
            filters: Metadata filters for deletion

        Returns:
            Number of deleted vectors
        """
        if not self.client:
            raise RuntimeError("Vector store not initialized")

        try:
            # Build filter conditions
            conditions = []
            for key, value in filters.items():
                if isinstance(value, (list, tuple)):
                    conditions.append(
                        FieldCondition(
                            key=key,
                            match=models.MatchAny(any=value)
                        )
                    )
                else:
                    conditions.append(
                        FieldCondition(
                            key=key,
                            match=MatchValue(value=value)
                        )
                    )

            delete_filter = Filter(must=conditions)

            # Perform deletion
            result = await asyncio.get_event_loop().run_in_executor(
                None,
                self.client.delete,
                self.collection_name,
                delete_filter
            )

            deleted_count = getattr(result, 'deleted', 0)
            self.logger.info(f"Deleted {deleted_count} vectors")

            return deleted_count

        except Exception as e:
            self.logger.error(f"Failed to delete vectors: {e}")
            raise

    async def get_collection_info(self) -> Dict[str, Any]:
        """
        Get information about the collection.

        Returns:
            Collection statistics and configuration
        """
        if not self.client:
            raise RuntimeError("Vector store not initialized")

        try:
            info = await asyncio.get_event_loop().run_in_executor(
                None,
                self.client.get_collection,
                self.collection_name
            )

            return {
                "name": info.config.params.vectors.size,
                "vector_count": info.vectors_count,
                "indexed_vectors_count": info.indexed_vectors_count,
                "points_count": info.points_count,
                "segments_count": info.segments_count,
                "config": {
                    "distance": info.config.params.vectors.distance.value,
                    "vector_size": info.config.params.vectors.size,
                    "on_disk": info.config.params.vectors.on_disk
                }
            }

        except Exception as e:
            self.logger.error(f"Failed to get collection info: {e}")
            raise

    async def cleanup(self) -> None:
        """Clean up resources."""
        if self.client:
            # Close any open connections
            self.client = None
            self.logger.info("Vector store service cleaned up")

    def get_stats(self) -> Dict[str, Any]:
        """Get performance statistics."""
        if self._stats["searches_performed"] > 0:
            self._stats["avg_search_time"] = (
                self._stats["total_search_time"] / self._stats["searches_performed"]
            )

        return self._stats.copy()