"""
Intelligent Request Batching System for LLM and Embedding Operations.

This module provides sophisticated request batching capabilities to optimize
LLM inference and embedding generation by grouping similar requests and
managing request priorities with adaptive batch sizing.
"""

import asyncio
import time
from typing import Dict, List, Any, Optional, Callable, Union, Tuple
from dataclasses import dataclass, field
from enum import Enum
import uuid
from collections import deque
import heapq

from src.core.logging import LoggingMixin
from src.core.config import settings


class RequestType(Enum):
    """Types of requests that can be batched."""
    LLM_GENERATION = "llm_generation"
    EMBEDDING_GENERATION = "embedding_generation"
    ANALYSIS = "analysis"
    SEARCH = "search"


class Priority(Enum):
    """Request priority levels."""
    LOW = 1
    NORMAL = 2
    HIGH = 3
    CRITICAL = 4


@dataclass
class BatchRequest:
    """Individual request within a batch."""
    id: str
    request_type: RequestType
    priority: Priority
    data: Dict[str, Any]
    future: asyncio.Future
    created_at: float = field(default_factory=time.time)
    timeout: float = 30.0

    def __lt__(self, other):
        """For priority queue ordering."""
        return (self.priority.value, self.created_at) < (other.priority.value, other.created_at)


@dataclass
class BatchConfig:
    """Configuration for batch processing."""
    max_batch_size: int
    max_wait_time: float  # Maximum time to wait for batch to fill
    min_batch_size: int = 1
    timeout: float = 30.0
    enable_dynamic_sizing: bool = True
    similarity_threshold: float = 0.8  # For grouping similar requests


class RequestBatcher(LoggingMixin):
    """
    Intelligent request batching system with adaptive sizing and priority handling.

    Groups similar requests together for efficient batch processing while
    respecting priority levels and timeout constraints.
    """

    def __init__(self):
        """Initialize the request batcher."""
        self.pending_requests: Dict[RequestType, List[BatchRequest]] = {
            request_type: [] for request_type in RequestType
        }

        self.priority_queues: Dict[RequestType, List[BatchRequest]] = {
            request_type: [] for request_type in RequestType
        }

        self.batch_configs: Dict[RequestType, BatchConfig] = {}
        self.processing_stats: Dict[str, Any] = {
            "batches_processed": 0,
            "requests_processed": 0,
            "average_batch_size": 0.0,
            "average_wait_time": 0.0,
            "timeout_count": 0
        }

        # Active batch processors
        self.batch_processors: Dict[RequestType, asyncio.Task] = {}

        # Initialize default configurations
        self._initialize_batch_configs()

        # Request similarity cache for grouping
        self.similarity_cache: Dict[str, float] = {}

    def _initialize_batch_configs(self) -> None:
        """Initialize default batch configurations for different request types."""

        self.batch_configs = {
            RequestType.LLM_GENERATION: BatchConfig(
                max_batch_size=8,  # Optimal for most GPUs
                max_wait_time=2.0,  # 2 seconds max wait
                min_batch_size=1,
                timeout=60.0,
                enable_dynamic_sizing=True,
                similarity_threshold=0.7
            ),
            RequestType.EMBEDDING_GENERATION: BatchConfig(
                max_batch_size=32,  # Embeddings can handle larger batches
                max_wait_time=1.0,  # Faster processing
                min_batch_size=1,
                timeout=30.0,
                enable_dynamic_sizing=True,
                similarity_threshold=0.9
            ),
            RequestType.ANALYSIS: BatchConfig(
                max_batch_size=4,  # Complex analysis requires more resources
                max_wait_time=3.0,
                min_batch_size=1,
                timeout=120.0,
                enable_dynamic_sizing=True,
                similarity_threshold=0.6
            ),
            RequestType.SEARCH: BatchConfig(
                max_batch_size=16,
                max_wait_time=1.5,
                min_batch_size=1,
                timeout=20.0,
                enable_dynamic_sizing=True,
                similarity_threshold=0.8
            )
        }

    async def initialize(self) -> None:
        """Initialize batch processing tasks."""
        self.logger.info("Initializing request batcher")

        # Start batch processors for each request type
        for request_type in RequestType:
            processor_task = asyncio.create_task(
                self._batch_processor_loop(request_type)
            )
            self.batch_processors[request_type] = processor_task

        # Start cleanup task
        asyncio.create_task(self._cleanup_loop())

        self.logger.info("Request batcher initialized successfully")

    async def submit_request(
        self,
        request_type: RequestType,
        data: Dict[str, Any],
        priority: Priority = Priority.NORMAL,
        timeout: Optional[float] = None
    ) -> Any:
        """
        Submit a request for batched processing.

        Args:
            request_type: Type of request
            data: Request data
            priority: Request priority
            timeout: Optional timeout override

        Returns:
            Result of the batched operation
        """
        request_id = str(uuid.uuid4())
        config = self.batch_configs[request_type]

        # Create future for result
        result_future = asyncio.Future()

        # Create batch request
        batch_request = BatchRequest(
            id=request_id,
            request_type=request_type,
            priority=priority,
            data=data,
            future=result_future,
            timeout=timeout or config.timeout
        )

        # Add to priority queue
        heapq.heappush(self.priority_queues[request_type], batch_request)

        self.logger.debug(f"Submitted {request_type.value} request {request_id} with priority {priority.value}")

        try:
            # Wait for result with timeout
            return await asyncio.wait_for(result_future, timeout=batch_request.timeout)
        except asyncio.TimeoutError:
            self.processing_stats["timeout_count"] += 1
            self.logger.warning(f"Request {request_id} timed out")
            raise

    async def _batch_processor_loop(self, request_type: RequestType) -> None:
        """Main batch processing loop for a request type."""
        config = self.batch_configs[request_type]

        while True:
            try:
                # Wait for requests or timeout
                batch = await self._collect_batch(request_type, config)

                if batch:
                    await self._process_batch(request_type, batch)

                await asyncio.sleep(0.01)  # Prevent busy waiting

            except Exception as e:
                self.logger.error(f"Batch processor error for {request_type.value}: {e}")
                await asyncio.sleep(1)  # Backoff on error

    async def _collect_batch(
        self,
        request_type: RequestType,
        config: BatchConfig
    ) -> List[BatchRequest]:
        """
        Collect requests into a batch based on configuration and similarity.

        Args:
            request_type: Type of requests to batch
            config: Batch configuration

        Returns:
            List of requests to process as a batch
        """
        if not self.priority_queues[request_type]:
            await asyncio.sleep(0.1)
            return []

        batch = []
        start_time = time.time()

        # Always take the highest priority request first
        highest_priority_request = heapq.heappop(self.priority_queues[request_type])
        batch.append(highest_priority_request)

        # Try to fill batch with similar requests
        while (len(batch) < config.max_batch_size and
               time.time() - start_time < config.max_wait_time and
               self.priority_queues[request_type]):

            # Look for similar requests in the queue
            similar_request = self._find_similar_request(
                highest_priority_request, request_type, config
            )

            if similar_request:
                # Remove from queue and add to batch
                self.priority_queues[request_type].remove(similar_request)
                heapq.heapify(self.priority_queues[request_type])
                batch.append(similar_request)
            else:
                # No similar request found, wait a bit
                await asyncio.sleep(0.01)

                # Add any high-priority requests regardless of similarity
                if self.priority_queues[request_type]:
                    next_request = self.priority_queues[request_type][0]
                    if next_request.priority.value >= Priority.HIGH.value:
                        heapq.heappop(self.priority_queues[request_type])
                        batch.append(next_request)

        # Apply dynamic sizing if enabled
        if config.enable_dynamic_sizing:
            batch = self._apply_dynamic_sizing(batch, config)

        return batch

    def _find_similar_request(
        self,
        reference_request: BatchRequest,
        request_type: RequestType,
        config: BatchConfig
    ) -> Optional[BatchRequest]:
        """
        Find a similar request in the queue for batching.

        Args:
            reference_request: Request to find similarities to
            request_type: Type of request
            config: Batch configuration

        Returns:
            Similar request or None
        """
        for request in self.priority_queues[request_type]:
            # Check priority compatibility (within 1 level)
            if abs(request.priority.value - reference_request.priority.value) > 1:
                continue

            # Check similarity based on request type
            similarity = self._calculate_similarity(reference_request, request, request_type)

            if similarity >= config.similarity_threshold:
                return request

        return None

    def _calculate_similarity(
        self,
        request1: BatchRequest,
        request2: BatchRequest,
        request_type: RequestType
    ) -> float:
        """
        Calculate similarity between two requests.

        Args:
            request1: First request
            request2: Second request
            request_type: Type of requests

        Returns:
            Similarity score between 0 and 1
        """
        # Cache key for similarity
        cache_key = f"{request1.id}:{request2.id}"
        if cache_key in self.similarity_cache:
            return self.similarity_cache[cache_key]

        similarity = 0.0

        if request_type == RequestType.LLM_GENERATION:
            # For LLM requests, compare prompt templates and parameters
            prompt1 = request1.data.get("prompt", "")
            prompt2 = request2.data.get("prompt", "")

            # Simple similarity based on prompt length and common words
            if len(prompt1) > 0 and len(prompt2) > 0:
                len_similarity = 1 - abs(len(prompt1) - len(prompt2)) / max(len(prompt1), len(prompt2))

                # Word overlap similarity
                words1 = set(prompt1.lower().split())
                words2 = set(prompt2.lower().split())
                word_similarity = len(words1 & words2) / len(words1 | words2) if words1 | words2 else 0

                similarity = (len_similarity + word_similarity) / 2

            # Parameter similarity
            params1 = request1.data.get("parameters", {})
            params2 = request2.data.get("parameters", {})

            if params1 and params2:
                param_matches = sum(1 for k, v in params1.items() if params2.get(k) == v)
                param_similarity = param_matches / max(len(params1), len(params2))
                similarity = (similarity + param_similarity) / 2

        elif request_type == RequestType.EMBEDDING_GENERATION:
            # For embeddings, compare text lengths and types
            texts1 = request1.data.get("texts", [])
            texts2 = request2.data.get("texts", [])

            if texts1 and texts2:
                # Similar batch sizes and text lengths
                size_similarity = 1 - abs(len(texts1) - len(texts2)) / max(len(texts1), len(texts2))

                # Average text length similarity
                avg_len1 = sum(len(t) for t in texts1) / len(texts1)
                avg_len2 = sum(len(t) for t in texts2) / len(texts2)
                len_similarity = 1 - abs(avg_len1 - avg_len2) / max(avg_len1, avg_len2)

                similarity = (size_similarity + len_similarity) / 2

        elif request_type == RequestType.ANALYSIS:
            # For analysis, compare analysis types and complexity
            analysis_type1 = request1.data.get("analysis_type", "")
            analysis_type2 = request2.data.get("analysis_type", "")

            if analysis_type1 == analysis_type2:
                similarity = 0.8

                # Content size similarity
                content1 = request1.data.get("content", "")
                content2 = request2.data.get("content", "")

                if content1 and content2:
                    len_similarity = 1 - abs(len(content1) - len(content2)) / max(len(content1), len(content2))
                    similarity = (similarity + len_similarity) / 2

        elif request_type == RequestType.SEARCH:
            # For search, compare query similarity
            query1 = request1.data.get("query", "")
            query2 = request2.data.get("query", "")

            if query1 and query2:
                words1 = set(query1.lower().split())
                words2 = set(query2.lower().split())
                similarity = len(words1 & words2) / len(words1 | words2) if words1 | words2 else 0

        # Cache the result
        self.similarity_cache[cache_key] = similarity

        return similarity

    def _apply_dynamic_sizing(
        self,
        batch: List[BatchRequest],
        config: BatchConfig
    ) -> List[BatchRequest]:
        """
        Apply dynamic batch sizing based on system load and request characteristics.

        Args:
            batch: Current batch
            config: Batch configuration

        Returns:
            Optimized batch
        """
        # Simple dynamic sizing based on current queue length
        queue_length = sum(len(queue) for queue in self.priority_queues.values())

        if queue_length > 50:  # High load - use larger batches
            target_size = min(config.max_batch_size, len(batch) + 2)
        elif queue_length > 20:  # Medium load - use normal batches
            target_size = min(config.max_batch_size, len(batch) + 1)
        else:  # Low load - process smaller batches for lower latency
            target_size = max(config.min_batch_size, len(batch))

        return batch[:target_size]

    async def _process_batch(
        self,
        request_type: RequestType,
        batch: List[BatchRequest]
    ) -> None:
        """
        Process a batch of requests.

        Args:
            request_type: Type of requests
            batch: Batch of requests to process
        """
        if not batch:
            return

        start_time = time.time()
        self.logger.debug(f"Processing batch of {len(batch)} {request_type.value} requests")

        try:
            # Get the appropriate processor function
            processor = self._get_batch_processor(request_type)

            if processor:
                # Process the batch
                results = await processor(batch)

                # Distribute results to futures
                for request, result in zip(batch, results):
                    if not request.future.done():
                        request.future.set_result(result)
            else:
                # Fallback: process individually
                for request in batch:
                    if not request.future.done():
                        request.future.set_exception(
                            NotImplementedError(f"No processor for {request_type.value}")
                        )

        except Exception as e:
            self.logger.error(f"Batch processing error: {e}")

            # Set exceptions for all requests in batch
            for request in batch:
                if not request.future.done():
                    request.future.set_exception(e)

        # Update statistics
        processing_time = time.time() - start_time
        self.processing_stats["batches_processed"] += 1
        self.processing_stats["requests_processed"] += len(batch)

        # Update averages
        self.processing_stats["average_batch_size"] = (
            self.processing_stats["requests_processed"] /
            self.processing_stats["batches_processed"]
        )

        self.processing_stats["average_wait_time"] = (
            (self.processing_stats.get("total_wait_time", 0) + processing_time) /
            self.processing_stats["batches_processed"]
        )

    def _get_batch_processor(self, request_type: RequestType) -> Optional[Callable]:
        """
        Get the appropriate batch processor function for a request type.

        Args:
            request_type: Type of request

        Returns:
            Batch processor function or None
        """
        # These will be set by the services that use the batcher
        processors = {
            RequestType.LLM_GENERATION: getattr(self, '_process_llm_batch', None),
            RequestType.EMBEDDING_GENERATION: getattr(self, '_process_embedding_batch', None),
            RequestType.ANALYSIS: getattr(self, '_process_analysis_batch', None),
            RequestType.SEARCH: getattr(self, '_process_search_batch', None)
        }

        return processors.get(request_type)

    def register_batch_processor(
        self,
        request_type: RequestType,
        processor_func: Callable
    ) -> None:
        """
        Register a batch processor function for a request type.

        Args:
            request_type: Type of request
            processor_func: Async function that processes a batch
        """
        processor_name = f"_process_{request_type.value}_batch"
        setattr(self, processor_name, processor_func)
        self.logger.info(f"Registered batch processor for {request_type.value}")

    async def _cleanup_loop(self) -> None:
        """Background cleanup loop for expired requests and cache."""
        while True:
            try:
                await asyncio.sleep(60)  # Run every minute

                current_time = time.time()

                # Clean up expired requests
                for request_type in RequestType:
                    expired_requests = []
                    for request in self.priority_queues[request_type]:
                        if current_time - request.created_at > request.timeout:
                            expired_requests.append(request)

                    for expired_request in expired_requests:
                        self.priority_queues[request_type].remove(expired_request)
                        if not expired_request.future.done():
                            expired_request.future.set_exception(
                                asyncio.TimeoutError("Request expired in queue")
                            )

                    if expired_requests:
                        heapq.heapify(self.priority_queues[request_type])

                # Clean similarity cache
                if len(self.similarity_cache) > 10000:
                    # Keep only the most recent 5000 entries
                    self.similarity_cache = dict(
                        list(self.similarity_cache.items())[-5000:]
                    )

            except Exception as e:
                self.logger.error(f"Cleanup loop error: {e}")

    async def get_stats(self) -> Dict[str, Any]:
        """
        Get batching statistics.

        Returns:
            Dictionary with performance metrics
        """
        queue_stats = {}
        for request_type in RequestType:
            queue_stats[request_type.value] = {
                "pending_requests": len(self.priority_queues[request_type]),
                "config": {
                    "max_batch_size": self.batch_configs[request_type].max_batch_size,
                    "max_wait_time": self.batch_configs[request_type].max_wait_time
                }
            }

        return {
            "processing_stats": self.processing_stats.copy(),
            "queue_stats": queue_stats,
            "similarity_cache_size": len(self.similarity_cache),
            "active_processors": len(self.batch_processors)
        }

    async def cleanup(self) -> None:
        """Clean up batcher resources."""
        # Cancel all batch processors
        for task in self.batch_processors.values():
            task.cancel()

        # Clear queues and complete any pending futures
        for request_type in RequestType:
            for request in self.priority_queues[request_type]:
                if not request.future.done():
                    request.future.set_exception(
                        RuntimeError("Request batcher shutting down")
                    )
            self.priority_queues[request_type].clear()

        self.similarity_cache.clear()
        self.logger.info("Request batcher cleaned up")