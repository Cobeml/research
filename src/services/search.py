"""
Semantic search service combining embeddings and vector storage.

This module provides high-level search functionality that integrates
embedding generation with vector similarity search for research documents.
"""

import asyncio
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from datetime import datetime

from src.core.logging import LoggingMixin
from src.services.embedding import EmbeddingService
from src.services.vector_store import VectorStoreService
from src.services.document import DocumentProcessor
from src.utils.monitoring import track_search_operations
from src.core.config import settings


class SemanticSearchService(LoggingMixin):
    """
    High-level semantic search service for research documents.

    Combines embedding generation, vector similarity search, and document retrieval
    to provide comprehensive search capabilities with context awareness.
    """

    def __init__(self):
        """Initialize the semantic search service."""
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStoreService()
        self.document_processor = DocumentProcessor()

        # Search configuration
        self.default_limit = 10
        self.min_score_threshold = 0.1
        self.rerank_threshold = 0.3

        # Performance tracking
        self._stats = {
            "searches_performed": 0,
            "documents_indexed": 0,
            "total_search_time": 0.0,
            "avg_search_time": 0.0,
            "cache_hits": 0
        }

    async def initialize(self) -> None:
        """Initialize all dependent services."""
        self.logger.info("Initializing semantic search service")

        try:
            # Initialize services in parallel for faster startup
            await asyncio.gather(
                self.embedding_service.initialize(),
                self.vector_store.initialize()
            )

            self.logger.info("Semantic search service initialized successfully")

        except Exception as e:
            self.logger.error(f"Failed to initialize semantic search service: {e}")
            raise

    @track_search_operations("semantic_search")
    async def search(
        self,
        query: str,
        limit: int = None,
        filters: Optional[Dict[str, Any]] = None,
        search_type: str = "semantic",
        rerank: bool = True
    ) -> Dict[str, Any]:
        """
        Perform semantic search across indexed documents.

        Args:
            query: Search query text
            limit: Maximum number of results (default: 10)
            filters: Optional metadata filters
            search_type: Type of search ("semantic", "hybrid", "keyword")
            rerank: Whether to apply relevance reranking

        Returns:
            Dictionary containing search results and metadata
        """
        if limit is None:
            limit = self.default_limit

        self.logger.info(f"Performing {search_type} search: '{query[:50]}...'")

        try:
            start_time = datetime.utcnow()

            # Generate query embedding
            query_embedding = await self.embedding_service.generate_single_embedding(
                query, normalize=True
            )

            # Perform search based on type
            if search_type == "semantic":
                results = await self._semantic_search(
                    query_embedding, limit, filters, rerank
                )
            elif search_type == "hybrid":
                results = await self._hybrid_search(
                    query_embedding, query, limit, filters, rerank
                )
            elif search_type == "keyword":
                results = await self._keyword_search(
                    query, limit, filters
                )
            else:
                raise ValueError(f"Unsupported search type: {search_type}")

            # Enrich results with additional context
            enriched_results = await self._enrich_search_results(results, query)

            # Calculate search time
            search_time = (datetime.utcnow() - start_time).total_seconds()

            # Update statistics
            self._stats["searches_performed"] += 1
            self._stats["total_search_time"] += search_time

            search_response = {
                "query": query,
                "search_type": search_type,
                "results": enriched_results,
                "total_results": len(enriched_results),
                "search_time": search_time,
                "filters_applied": filters or {},
                "reranked": rerank
            }

            self.logger.info(f"Search completed: {len(enriched_results)} results in {search_time:.3f}s")
            return search_response

        except Exception as e:
            self.logger.error(f"Search failed: {e}")
            raise

    async def _semantic_search(
        self,
        query_embedding: np.ndarray,
        limit: int,
        filters: Optional[Dict[str, Any]],
        rerank: bool
    ) -> List[Dict[str, Any]]:
        """Perform pure vector similarity search."""
        # Get more results if reranking to improve quality
        search_limit = limit * 2 if rerank else limit

        results = await self.vector_store.similarity_search(
            query_embedding=query_embedding,
            limit=search_limit,
            filters=filters,
            score_threshold=self.min_score_threshold
        )

        if rerank and len(results) > limit:
            results = await self._rerank_results(results, query_embedding, limit)

        return results

    async def _hybrid_search(
        self,
        query_embedding: np.ndarray,
        query_text: str,
        limit: int,
        filters: Optional[Dict[str, Any]],
        rerank: bool
    ) -> List[Dict[str, Any]]:
        """Perform hybrid search combining vector and text similarity."""
        results = await self.vector_store.hybrid_search(
            query_embedding=query_embedding,
            text_query=query_text,
            limit=limit * 2 if rerank else limit,
            filters=filters,
            vector_weight=0.7,
            text_weight=0.3
        )

        if rerank and len(results) > limit:
            # Use combined_score for reranking in hybrid search
            results.sort(key=lambda x: x.get("combined_score", x["score"]), reverse=True)
            results = results[:limit]

        return results

    async def _keyword_search(
        self,
        query: str,
        limit: int,
        filters: Optional[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Perform keyword-based search (placeholder for BM25 or similar)."""
        # For now, implement simple text matching
        # In production, this would use a proper text search engine like Elasticsearch

        self.logger.warning("Keyword search not fully implemented - using semantic fallback")

        # Generate embedding and perform semantic search as fallback
        query_embedding = await self.embedding_service.generate_single_embedding(query)
        return await self._semantic_search(query_embedding, limit, filters, False)

    async def _rerank_results(
        self,
        results: List[Dict[str, Any]],
        query_embedding: np.ndarray,
        limit: int
    ) -> List[Dict[str, Any]]:
        """Apply relevance reranking to improve result quality."""
        if len(results) <= limit:
            return results

        # Simple reranking based on additional similarity metrics
        # In production, this could use a dedicated reranking model

        reranked_results = []
        for result in results:
            score = result["score"]

            # Boost score based on content quality indicators
            content = result["metadata"].get("content", "")

            # Length bonus (prefer substantial content)
            length_bonus = min(len(content) / 1000, 1.0) * 0.1

            # Section type bonus (prefer main content over headers/footers)
            section_type = result["metadata"].get("section_type", "content")
            section_bonus = 0.15 if section_type in ["introduction", "methodology", "results", "discussion"] else 0.0

            # Document title relevance bonus
            doc_title = result["metadata"].get("document_title", "").lower()
            # Simple keyword matching - could be enhanced
            title_bonus = 0.1 if any(word in doc_title for word in query_embedding) else 0.0

            # Calculate reranked score
            reranked_score = score + length_bonus + section_bonus + title_bonus
            result["reranked_score"] = reranked_score

            reranked_results.append(result)

        # Sort by reranked score and return top results
        reranked_results.sort(key=lambda x: x["reranked_score"], reverse=True)
        return reranked_results[:limit]

    async def _enrich_search_results(
        self,
        results: List[Dict[str, Any]],
        query: str
    ) -> List[Dict[str, Any]]:
        """Enrich search results with additional context and metadata."""
        enriched_results = []

        for result in results:
            enriched_result = result.copy()
            metadata = result["metadata"]

            # Add document information
            document_id = metadata.get("document_id")
            if document_id:
                try:
                    # Get document details (title, authors, etc.)
                    # This would typically involve a database query
                    enriched_result["document_info"] = {
                        "id": document_id,
                        "title": metadata.get("document_title", "Unknown"),
                        "authors": metadata.get("authors", []),
                        "publication_date": metadata.get("publication_date"),
                        "source": metadata.get("source", "Unknown")
                    }
                except Exception as e:
                    self.logger.warning(f"Failed to enrich document info for {document_id}: {e}")

            # Add context information
            enriched_result["context"] = {
                "section_title": metadata.get("section_title"),
                "section_type": metadata.get("section_type"),
                "chunk_index": metadata.get("chunk_index"),
                "preceding_summary": metadata.get("preceding_summary"),
                "following_summary": metadata.get("following_summary")
            }

            # Add relevance explanation
            enriched_result["relevance"] = {
                "score": result["score"],
                "reranked_score": result.get("reranked_score"),
                "match_type": "semantic",
                "key_concepts": metadata.get("key_concepts", [])
            }

            # Highlight relevant text snippets (simple implementation)
            content = metadata.get("content", "")
            highlighted_content = self._highlight_content(content, query)
            enriched_result["highlighted_content"] = highlighted_content

            enriched_results.append(enriched_result)

        return enriched_results

    def _highlight_content(self, content: str, query: str) -> str:
        """Simple content highlighting for search terms."""
        # Simple word-based highlighting
        # In production, this would use more sophisticated NLP highlighting

        query_words = query.lower().split()
        highlighted = content

        for word in query_words:
            if len(word) > 2:  # Only highlight meaningful words
                # Simple case-insensitive replacement
                # This is basic - production would use proper highlighting
                highlighted = highlighted.replace(
                    word, f"**{word}**"
                ).replace(
                    word.capitalize(), f"**{word.capitalize()}**"
                )

        return highlighted

    async def index_document_chunks(
        self,
        document_id: str,
        chunks: List[Dict[str, Any]]
    ) -> List[str]:
        """
        Index document chunks for search.

        Args:
            document_id: Document identifier
            chunks: List of document chunks with content and metadata

        Returns:
            List of vector IDs for stored embeddings
        """
        self.logger.info(f"Indexing {len(chunks)} chunks for document {document_id}")

        try:
            # Extract text content from chunks
            texts = [chunk["content"] for chunk in chunks]

            # Generate embeddings for all chunks
            embeddings = await self.embedding_service.generate_embeddings(
                texts, normalize=True
            )

            # Prepare metadata for each chunk
            metadata_list = []
            for i, chunk in enumerate(chunks):
                metadata = {
                    "document_id": document_id,
                    "chunk_index": i,
                    "content": chunk["content"],
                    "start_char": chunk.get("start_char", 0),
                    "end_char": chunk.get("end_char", len(chunk["content"])),
                    **chunk.get("metadata", {})
                }
                metadata_list.append(metadata)

            # Store embeddings in vector database
            vector_ids = await self.vector_store.store_embeddings(
                embeddings=embeddings,
                metadata=metadata_list
            )

            self._stats["documents_indexed"] += 1

            self.logger.info(f"Successfully indexed document {document_id} with {len(vector_ids)} vectors")
            return vector_ids

        except Exception as e:
            self.logger.error(f"Failed to index document {document_id}: {e}")
            raise

    async def delete_document_index(self, document_id: str) -> int:
        """
        Delete all indexed chunks for a document.

        Args:
            document_id: Document identifier

        Returns:
            Number of deleted vectors
        """
        self.logger.info(f"Deleting index for document {document_id}")

        try:
            deleted_count = await self.vector_store.delete_by_filter({
                "document_id": document_id
            })

            self.logger.info(f"Deleted {deleted_count} vectors for document {document_id}")
            return deleted_count

        except Exception as e:
            self.logger.error(f"Failed to delete document index {document_id}: {e}")
            raise

    async def get_similar_documents(
        self,
        document_id: str,
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Find documents similar to the given document.

        Args:
            document_id: Reference document ID
            limit: Maximum number of similar documents

        Returns:
            List of similar documents with similarity scores
        """
        self.logger.info(f"Finding documents similar to {document_id}")

        try:
            # Get representative embedding for the document
            # This could be the average of all chunk embeddings or the title embedding
            document_vectors = await self.vector_store.similarity_search(
                query_embedding=None,  # This needs to be implemented differently
                limit=1,
                filters={"document_id": document_id}
            )

            if not document_vectors:
                self.logger.warning(f"No vectors found for document {document_id}")
                return []

            # Use the first chunk as representative (could be improved)
            representative_vector = np.array(document_vectors[0]["vector"])

            # Find similar documents (excluding the same document)
            similar_results = await self.vector_store.similarity_search(
                query_embedding=representative_vector,
                limit=limit * 5,  # Get more results to filter duplicates
                filters=None
            )

            # Group by document and calculate document-level similarity
            document_similarities = {}
            for result in similar_results:
                result_doc_id = result["metadata"]["document_id"]

                if result_doc_id == document_id:
                    continue  # Skip the same document

                if result_doc_id not in document_similarities:
                    document_similarities[result_doc_id] = {
                        "document_id": result_doc_id,
                        "max_score": result["score"],
                        "avg_score": result["score"],
                        "chunk_count": 1,
                        "metadata": result["metadata"]
                    }
                else:
                    doc_sim = document_similarities[result_doc_id]
                    doc_sim["max_score"] = max(doc_sim["max_score"], result["score"])
                    doc_sim["avg_score"] = (doc_sim["avg_score"] * doc_sim["chunk_count"] + result["score"]) / (doc_sim["chunk_count"] + 1)
                    doc_sim["chunk_count"] += 1

            # Sort by max score and return top documents
            similar_docs = list(document_similarities.values())
            similar_docs.sort(key=lambda x: x["max_score"], reverse=True)

            return similar_docs[:limit]

        except Exception as e:
            self.logger.error(f"Failed to find similar documents for {document_id}: {e}")
            raise

    async def get_search_stats(self) -> Dict[str, Any]:
        """Get search service statistics."""
        vector_stats = self.vector_store.get_stats()
        embedding_stats = getattr(self.embedding_service, '_stats', {})

        if self._stats["searches_performed"] > 0:
            self._stats["avg_search_time"] = (
                self._stats["total_search_time"] / self._stats["searches_performed"]
            )

        collection_info = await self.vector_store.get_collection_info()

        return {
            "search_service": self._stats.copy(),
            "vector_store": vector_stats,
            "embedding_service": embedding_stats,
            "collection_info": collection_info
        }

    async def cleanup(self) -> None:
        """Clean up all services."""
        await asyncio.gather(
            self.embedding_service.cleanup(),
            self.vector_store.cleanup(),
            return_exceptions=True
        )
        self.logger.info("Semantic search service cleaned up")