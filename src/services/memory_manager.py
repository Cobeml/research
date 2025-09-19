"""
Memory Pool Management System for Large Document Processing.

This module provides intelligent memory management including memory pools,
garbage collection optimization, and resource monitoring to handle large
document processing workloads efficiently.
"""

import asyncio
import gc
import psutil
import time
from typing import Dict, List, Any, Optional, Union, Callable
from dataclasses import dataclass
from enum import Enum
import weakref
import threading
from collections import deque
import numpy as np

from src.core.logging import LoggingMixin
from src.core.config import settings


class MemoryPoolType(Enum):
    """Types of memory pools for different data types."""
    DOCUMENT_CONTENT = "document_content"
    EMBEDDINGS = "embeddings"
    LLM_CACHE = "llm_cache"
    ANALYSIS_RESULTS = "analysis_results"
    TEMPORARY_BUFFERS = "temporary_buffers"


@dataclass
class MemoryBlock:
    """Represents a block of allocated memory."""
    id: str
    pool_type: MemoryPoolType
    size: int
    data: Any
    created_at: float
    last_accessed: float
    access_count: int = 0
    is_pinned: bool = False  # Prevent deallocation

    def access(self):
        """Mark this block as accessed."""
        self.last_accessed = time.time()
        self.access_count += 1


@dataclass
class PoolConfig:
    """Configuration for memory pool behavior."""
    max_size: int  # Maximum pool size in bytes
    max_blocks: int  # Maximum number of blocks
    ttl: float  # Time to live in seconds
    cleanup_threshold: float  # Cleanup when usage exceeds this ratio
    allocation_strategy: str = "lru"  # lru, fifo, size_based
    enable_compression: bool = False
    monitor_fragmentation: bool = True


class MemoryManager(LoggingMixin):
    """
    Advanced memory management system with pools and intelligent cleanup.

    Provides memory pools for different data types, automatic garbage collection,
    memory pressure monitoring, and efficient allocation strategies.
    """

    def __init__(self):
        """Initialize the memory manager."""
        self.memory_pools: Dict[MemoryPoolType, Dict[str, MemoryBlock]] = {
            pool_type: {} for pool_type in MemoryPoolType
        }

        self.pool_configs: Dict[MemoryPoolType, PoolConfig] = {}
        self.allocation_lock = threading.RLock()

        # Memory monitoring
        self.process = psutil.Process()
        self.memory_stats = {
            "peak_memory": 0,
            "current_memory": 0,
            "allocated_blocks": 0,
            "deallocated_blocks": 0,
            "gc_runs": 0,
            "pressure_events": 0
        }

        # Memory pressure thresholds
        self.memory_pressure_threshold = 0.85  # 85% of available memory
        self.critical_memory_threshold = 0.95  # 95% of available memory

        # Background tasks
        self.cleanup_task: Optional[asyncio.Task] = None
        self.monitoring_task: Optional[asyncio.Task] = None

        # Weak references for automatic cleanup
        self.weak_refs: List[weakref.ref] = []

        # Initialize pool configurations
        self._initialize_pool_configs()

    def _initialize_pool_configs(self) -> None:
        """Initialize default memory pool configurations."""
        # Calculate pool sizes based on available memory
        available_memory = psutil.virtual_memory().available
        total_pool_memory = int(available_memory * 0.6)  # Use 60% of available memory

        self.pool_configs = {
            MemoryPoolType.DOCUMENT_CONTENT: PoolConfig(
                max_size=int(total_pool_memory * 0.3),  # 30% for document content
                max_blocks=1000,
                ttl=3600,  # 1 hour
                cleanup_threshold=0.8,
                allocation_strategy="lru",
                enable_compression=True,
                monitor_fragmentation=True
            ),
            MemoryPoolType.EMBEDDINGS: PoolConfig(
                max_size=int(total_pool_memory * 0.25),  # 25% for embeddings
                max_blocks=5000,
                ttl=7200,  # 2 hours
                cleanup_threshold=0.8,
                allocation_strategy="lru",
                enable_compression=True,
                monitor_fragmentation=True
            ),
            MemoryPoolType.LLM_CACHE: PoolConfig(
                max_size=int(total_pool_memory * 0.2),  # 20% for LLM cache
                max_blocks=500,
                ttl=1800,  # 30 minutes
                cleanup_threshold=0.7,
                allocation_strategy="lru",
                enable_compression=False,  # LLM responses need fast access
                monitor_fragmentation=False
            ),
            MemoryPoolType.ANALYSIS_RESULTS: PoolConfig(
                max_size=int(total_pool_memory * 0.15),  # 15% for analysis results
                max_blocks=2000,
                ttl=3600,  # 1 hour
                cleanup_threshold=0.8,
                allocation_strategy="lru",
                enable_compression=True,
                monitor_fragmentation=True
            ),
            MemoryPoolType.TEMPORARY_BUFFERS: PoolConfig(
                max_size=int(total_pool_memory * 0.1),  # 10% for temporary buffers
                max_blocks=100,
                ttl=300,  # 5 minutes
                cleanup_threshold=0.6,
                allocation_strategy="fifo",
                enable_compression=False,
                monitor_fragmentation=False
            )
        }

    async def initialize(self) -> None:
        """Initialize memory management tasks."""
        self.logger.info("Initializing memory manager")

        # Start background tasks
        self.cleanup_task = asyncio.create_task(self._cleanup_loop())
        self.monitoring_task = asyncio.create_task(self._monitoring_loop())

        # Initial memory statistics
        self._update_memory_stats()

        self.logger.info(f"Memory manager initialized - Available: {psutil.virtual_memory().available // (1024**2)}MB")

    async def allocate(
        self,
        pool_type: MemoryPoolType,
        data: Any,
        block_id: Optional[str] = None,
        pin_memory: bool = False
    ) -> str:
        """
        Allocate memory for data in the specified pool.

        Args:
            pool_type: Type of memory pool
            data: Data to store
            block_id: Optional custom block ID
            pin_memory: Whether to pin the memory (prevent deallocation)

        Returns:
            Block ID for the allocated memory
        """
        if block_id is None:
            block_id = f"{pool_type.value}_{int(time.time() * 1000000)}"

        with self.allocation_lock:
            # Check if we need to free memory first
            await self._ensure_memory_available(pool_type, data)

            # Calculate data size
            data_size = self._calculate_size(data)

            # Compress data if configured
            config = self.pool_configs[pool_type]
            if config.enable_compression:
                data = self._compress_data(data)

            # Create memory block
            memory_block = MemoryBlock(
                id=block_id,
                pool_type=pool_type,
                size=data_size,
                data=data,
                created_at=time.time(),
                last_accessed=time.time(),
                is_pinned=pin_memory
            )

            # Store in pool
            self.memory_pools[pool_type][block_id] = memory_block
            self.memory_stats["allocated_blocks"] += 1

            self.logger.debug(f"Allocated {data_size} bytes in {pool_type.value} pool (ID: {block_id})")

            return block_id

    async def get(self, pool_type: MemoryPoolType, block_id: str) -> Optional[Any]:
        """
        Retrieve data from memory pool.

        Args:
            pool_type: Type of memory pool
            block_id: Block identifier

        Returns:
            Stored data or None if not found
        """
        with self.allocation_lock:
            if block_id not in self.memory_pools[pool_type]:
                return None

            memory_block = self.memory_pools[pool_type][block_id]
            memory_block.access()

            # Decompress if necessary
            data = memory_block.data
            config = self.pool_configs[pool_type]
            if config.enable_compression:
                data = self._decompress_data(data)

            return data

    async def deallocate(self, pool_type: MemoryPoolType, block_id: str) -> bool:
        """
        Deallocate memory block.

        Args:
            pool_type: Type of memory pool
            block_id: Block identifier

        Returns:
            True if successfully deallocated
        """
        with self.allocation_lock:
            if block_id not in self.memory_pools[pool_type]:
                return False

            memory_block = self.memory_pools[pool_type][block_id]

            # Check if memory is pinned
            if memory_block.is_pinned:
                self.logger.warning(f"Cannot deallocate pinned memory block {block_id}")
                return False

            # Remove from pool
            del self.memory_pools[pool_type][block_id]
            self.memory_stats["deallocated_blocks"] += 1

            self.logger.debug(f"Deallocated memory block {block_id} from {pool_type.value} pool")

            return True

    async def pin_memory(self, pool_type: MemoryPoolType, block_id: str) -> bool:
        """
        Pin memory block to prevent deallocation.

        Args:
            pool_type: Type of memory pool
            block_id: Block identifier

        Returns:
            True if successfully pinned
        """
        with self.allocation_lock:
            if block_id not in self.memory_pools[pool_type]:
                return False

            self.memory_pools[pool_type][block_id].is_pinned = True
            return True

    async def unpin_memory(self, pool_type: MemoryPoolType, block_id: str) -> bool:
        """
        Unpin memory block to allow deallocation.

        Args:
            pool_type: Type of memory pool
            block_id: Block identifier

        Returns:
            True if successfully unpinned
        """
        with self.allocation_lock:
            if block_id not in self.memory_pools[pool_type]:
                return False

            self.memory_pools[pool_type][block_id].is_pinned = False
            return True

    async def force_cleanup(self, pool_type: Optional[MemoryPoolType] = None) -> Dict[str, int]:
        """
        Force cleanup of memory pools.

        Args:
            pool_type: Optional specific pool to clean, or all pools if None

        Returns:
            Dictionary with cleanup statistics
        """
        cleanup_stats = {"freed_blocks": 0, "freed_bytes": 0}

        pools_to_clean = [pool_type] if pool_type else list(MemoryPoolType)

        for pool in pools_to_clean:
            freed = await self._cleanup_pool(pool, force=True)
            cleanup_stats["freed_blocks"] += freed["blocks"]
            cleanup_stats["freed_bytes"] += freed["bytes"]

        # Force garbage collection
        collected = gc.collect()
        self.memory_stats["gc_runs"] += 1

        self.logger.info(f"Force cleanup completed: {cleanup_stats}")
        return cleanup_stats

    async def _ensure_memory_available(self, pool_type: MemoryPoolType, new_data: Any) -> None:
        """Ensure sufficient memory is available for allocation."""
        config = self.pool_configs[pool_type]
        pool = self.memory_pools[pool_type]

        # Check current pool usage
        current_size = sum(block.size for block in pool.values())
        new_data_size = self._calculate_size(new_data)

        # Check if we need to free memory
        if (current_size + new_data_size > config.max_size or
            len(pool) >= config.max_blocks):

            await self._cleanup_pool(pool_type)

        # Check system memory pressure
        memory_usage = self.process.memory_percent()
        if memory_usage > self.memory_pressure_threshold:
            self.memory_stats["pressure_events"] += 1
            await self._handle_memory_pressure()

    async def _cleanup_pool(
        self,
        pool_type: MemoryPoolType,
        force: bool = False
    ) -> Dict[str, int]:
        """
        Clean up a specific memory pool.

        Args:
            pool_type: Pool to clean up
            force: Whether to force cleanup regardless of thresholds

        Returns:
            Cleanup statistics
        """
        config = self.pool_configs[pool_type]
        pool = self.memory_pools[pool_type]

        if not pool:
            return {"blocks": 0, "bytes": 0}

        # Determine cleanup strategy
        current_time = time.time()
        candidates_for_removal = []

        for block_id, block in pool.items():
            # Skip pinned memory
            if block.is_pinned:
                continue

            # Check TTL
            if current_time - block.created_at > config.ttl:
                candidates_for_removal.append((block_id, block))
                continue

            # Check if we need aggressive cleanup
            if force or self._should_cleanup_aggressively(pool_type):
                candidates_for_removal.append((block_id, block))

        # Sort candidates based on strategy
        if config.allocation_strategy == "lru":
            candidates_for_removal.sort(key=lambda x: x[1].last_accessed)
        elif config.allocation_strategy == "fifo":
            candidates_for_removal.sort(key=lambda x: x[1].created_at)
        elif config.allocation_strategy == "size_based":
            candidates_for_removal.sort(key=lambda x: x[1].size, reverse=True)

        # Remove candidates
        freed_blocks = 0
        freed_bytes = 0

        # Remove at least 25% of candidates to avoid frequent cleanups
        removal_count = max(1, len(candidates_for_removal) // 4)
        if force:
            removal_count = len(candidates_for_removal)

        for block_id, block in candidates_for_removal[:removal_count]:
            if block_id in pool:  # Double-check existence
                freed_bytes += block.size
                freed_blocks += 1
                del pool[block_id]

        if freed_blocks > 0:
            self.logger.debug(f"Cleaned up {freed_blocks} blocks ({freed_bytes} bytes) from {pool_type.value}")

        return {"blocks": freed_blocks, "bytes": freed_bytes}

    def _should_cleanup_aggressively(self, pool_type: MemoryPoolType) -> bool:
        """Check if aggressive cleanup is needed for a pool."""
        config = self.pool_configs[pool_type]
        pool = self.memory_pools[pool_type]

        current_size = sum(block.size for block in pool.values())
        usage_ratio = current_size / config.max_size

        return usage_ratio > config.cleanup_threshold

    async def _handle_memory_pressure(self) -> None:
        """Handle system memory pressure by aggressive cleanup."""
        self.logger.warning("Memory pressure detected - performing aggressive cleanup")

        # Clean up all pools starting with lowest priority
        pool_priorities = [
            (MemoryPoolType.TEMPORARY_BUFFERS, 1),
            (MemoryPoolType.ANALYSIS_RESULTS, 2),
            (MemoryPoolType.LLM_CACHE, 3),
            (MemoryPoolType.DOCUMENT_CONTENT, 4),
            (MemoryPoolType.EMBEDDINGS, 5)
        ]

        for pool_type, _ in sorted(pool_priorities, key=lambda x: x[1]):
            freed = await self._cleanup_pool(pool_type, force=True)
            if freed["bytes"] > 0:
                # Check if pressure is relieved
                if self.process.memory_percent() < self.memory_pressure_threshold:
                    break

        # Force garbage collection
        gc.collect()

    def _calculate_size(self, data: Any) -> int:
        """Calculate the size of data in bytes."""
        if isinstance(data, str):
            return len(data.encode('utf-8'))
        elif isinstance(data, bytes):
            return len(data)
        elif isinstance(data, np.ndarray):
            return data.nbytes
        elif isinstance(data, (list, tuple)):
            return sum(self._calculate_size(item) for item in data)
        elif isinstance(data, dict):
            return sum(
                self._calculate_size(k) + self._calculate_size(v)
                for k, v in data.items()
            )
        else:
            # Estimate using string representation
            return len(str(data).encode('utf-8'))

    def _compress_data(self, data: Any) -> bytes:
        """Compress data for storage."""
        import pickle
        import gzip

        serialized = pickle.dumps(data)
        return gzip.compress(serialized)

    def _decompress_data(self, compressed_data: bytes) -> Any:
        """Decompress stored data."""
        import pickle
        import gzip

        decompressed = gzip.decompress(compressed_data)
        return pickle.loads(decompressed)

    def _update_memory_stats(self) -> None:
        """Update memory statistics."""
        memory_info = self.process.memory_info()
        self.memory_stats["current_memory"] = memory_info.rss
        self.memory_stats["peak_memory"] = max(
            self.memory_stats["peak_memory"],
            memory_info.rss
        )

    async def _cleanup_loop(self) -> None:
        """Background cleanup loop."""
        while True:
            try:
                await asyncio.sleep(60)  # Run every minute

                # Clean up expired blocks in all pools
                for pool_type in MemoryPoolType:
                    await self._cleanup_pool(pool_type)

                # Clean up weak references
                self.weak_refs = [ref for ref in self.weak_refs if ref() is not None]

            except Exception as e:
                self.logger.error(f"Cleanup loop error: {e}")

    async def _monitoring_loop(self) -> None:
        """Background monitoring loop."""
        while True:
            try:
                await asyncio.sleep(30)  # Monitor every 30 seconds

                self._update_memory_stats()

                # Check for memory pressure
                memory_usage = self.process.memory_percent()
                if memory_usage > self.critical_memory_threshold:
                    self.logger.critical(f"Critical memory usage: {memory_usage:.1f}%")
                    await self._handle_memory_pressure()

            except Exception as e:
                self.logger.error(f"Monitoring loop error: {e}")

    async def get_memory_stats(self) -> Dict[str, Any]:
        """
        Get comprehensive memory statistics.

        Returns:
            Dictionary with memory usage and pool statistics
        """
        self._update_memory_stats()

        # Calculate pool statistics
        pool_stats = {}
        total_allocated = 0

        for pool_type in MemoryPoolType:
            pool = self.memory_pools[pool_type]
            config = self.pool_configs[pool_type]

            pool_size = sum(block.size for block in pool.values())
            total_allocated += pool_size

            pool_stats[pool_type.value] = {
                "blocks": len(pool),
                "size_bytes": pool_size,
                "size_mb": pool_size / (1024 ** 2),
                "max_size_mb": config.max_size / (1024 ** 2),
                "usage_ratio": pool_size / config.max_size if config.max_size > 0 else 0,
                "pinned_blocks": sum(1 for block in pool.values() if block.is_pinned)
            }

        # System memory info
        system_memory = psutil.virtual_memory()
        process_memory = self.process.memory_info()

        return {
            "system": {
                "total_mb": system_memory.total / (1024 ** 2),
                "available_mb": system_memory.available / (1024 ** 2),
                "usage_percent": system_memory.percent
            },
            "process": {
                "rss_mb": process_memory.rss / (1024 ** 2),
                "vms_mb": process_memory.vms / (1024 ** 2),
                "usage_percent": self.process.memory_percent()
            },
            "pools": pool_stats,
            "total_allocated_mb": total_allocated / (1024 ** 2),
            "stats": self.memory_stats.copy()
        }

    async def cleanup(self) -> None:
        """Clean up memory manager resources."""
        # Cancel background tasks
        if self.cleanup_task:
            self.cleanup_task.cancel()
        if self.monitoring_task:
            self.monitoring_task.cancel()

        # Force cleanup all pools
        await self.force_cleanup()

        # Clear all pools
        for pool_type in MemoryPoolType:
            self.memory_pools[pool_type].clear()

        self.logger.info("Memory manager cleaned up")


# Context manager for automatic memory management
class ManagedMemory:
    """Context manager for automatic memory allocation and cleanup."""

    def __init__(
        self,
        memory_manager: MemoryManager,
        pool_type: MemoryPoolType,
        pin_memory: bool = False
    ):
        self.memory_manager = memory_manager
        self.pool_type = pool_type
        self.pin_memory = pin_memory
        self.block_id: Optional[str] = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.block_id:
            await self.memory_manager.deallocate(self.pool_type, self.block_id)

    async def allocate(self, data: Any, block_id: Optional[str] = None) -> str:
        """Allocate memory and return block ID."""
        self.block_id = await self.memory_manager.allocate(
            self.pool_type, data, block_id, self.pin_memory
        )
        return self.block_id

    async def get(self) -> Optional[Any]:
        """Get allocated data."""
        if self.block_id:
            return await self.memory_manager.get(self.pool_type, self.block_id)
        return None