"""
Advanced Cache Management Service for production optimization.

This module provides comprehensive caching strategies for LLM responses,
embeddings, analysis results, and other expensive operations with intelligent
cache invalidation and performance monitoring.
"""

import asyncio
import hashlib
import json
import pickle
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Union, Callable
from enum import Enum
import redis.asyncio as redis
from dataclasses import dataclass
import numpy as np

from src.core.config import settings
from src.core.logging import LoggingMixin


class CacheType(Enum):
    """Types of cache storage and strategies."""
    LLM_RESPONSE = "llm_response"
    EMBEDDING = "embedding"
    ANALYSIS_RESULT = "analysis_result"
    DOCUMENT_METADATA = "document_metadata"
    SEARCH_RESULT = "search_result"
    MODEL_STATE = "model_state"
    USER_SESSION = "user_session"


@dataclass
class CacheConfig:
    """Configuration for cache behavior."""
    ttl: int  # Time to live in seconds
    max_size: Optional[int] = None  # Maximum items in cache
    compression: bool = False  # Whether to compress data
    serialization: str = "json"  # json, pickle, or custom
    priority: int = 1  # Cache priority (1=lowest, 10=highest)
    invalidation_strategy: str = "ttl"  # ttl, lru, custom


class CacheManager(LoggingMixin):
    """
    Advanced cache management service with multiple storage backends and strategies.

    Provides intelligent caching for expensive operations including LLM responses,
    embeddings, and analysis results with automatic cache warming and invalidation.
    """

    def __init__(self):
        """Initialize the cache manager."""
        self.redis_client: Optional[redis.Redis] = None
        self.local_cache: Dict[str, Any] = {}
        self.cache_configs: Dict[CacheType, CacheConfig] = {}

        # Performance tracking
        self.stats = {
            "hits": 0,
            "misses": 0,
            "writes": 0,
            "invalidations": 0,
            "total_memory_used": 0,
            "cache_efficiency": 0.0
        }

        # Initialize default cache configurations
        self._initialize_cache_configs()

    def _initialize_cache_configs(self) -> None:
        """Initialize default cache configurations for different data types."""

        self.cache_configs = {
            CacheType.LLM_RESPONSE: CacheConfig(
                ttl=3600,  # 1 hour
                max_size=1000,
                compression=True,
                serialization="json",
                priority=8,
                invalidation_strategy="lru"
            ),
            CacheType.EMBEDDING: CacheConfig(
                ttl=86400,  # 24 hours
                max_size=10000,
                compression=True,
                serialization="pickle",
                priority=9,
                invalidation_strategy="ttl"
            ),
            CacheType.ANALYSIS_RESULT: CacheConfig(
                ttl=7200,  # 2 hours
                max_size=500,
                compression=True,
                serialization="json",
                priority=7,
                invalidation_strategy="lru"
            ),
            CacheType.DOCUMENT_METADATA: CacheConfig(
                ttl=86400,  # 24 hours
                max_size=5000,
                compression=False,
                serialization="json",
                priority=6,
                invalidation_strategy="ttl"
            ),
            CacheType.SEARCH_RESULT: CacheConfig(
                ttl=1800,  # 30 minutes
                max_size=2000,
                compression=True,
                serialization="json",
                priority=5,
                invalidation_strategy="lru"
            ),
            CacheType.MODEL_STATE: CacheConfig(
                ttl=3600,  # 1 hour
                max_size=10,
                compression=False,
                serialization="pickle",
                priority=10,
                invalidation_strategy="custom"
            ),
            CacheType.USER_SESSION: CacheConfig(
                ttl=1800,  # 30 minutes
                max_size=1000,
                compression=False,
                serialization="json",
                priority=4,
                invalidation_strategy="ttl"
            )
        }

    async def initialize(self) -> None:
        """Initialize Redis connection and cache warming."""
        self.logger.info("Initializing cache manager")

        try:
            # Initialize Redis connection
            self.redis_client = redis.from_url(
                str(settings.REDIS_URL),
                decode_responses=False,
                retry_on_timeout=True,
                health_check_interval=30
            )

            # Test connection
            await self.redis_client.ping()

            # Start background cache maintenance
            asyncio.create_task(self._cache_maintenance_loop())

            self.logger.info("Cache manager initialized successfully")

        except Exception as e:
            self.logger.error(f"Failed to initialize cache manager: {e}")
            # Fallback to local cache only
            self.redis_client = None
            self.logger.warning("Using local cache only")

    async def get(
        self,
        key: str,
        cache_type: CacheType,
        deserializer: Optional[Callable] = None
    ) -> Optional[Any]:
        """
        Retrieve item from cache with intelligent fallback.

        Args:
            key: Cache key
            cache_type: Type of cached data
            deserializer: Optional custom deserializer

        Returns:
            Cached value or None if not found
        """
        cache_key = self._build_cache_key(key, cache_type)
        config = self.cache_configs[cache_type]

        try:
            # Try Redis first if available
            if self.redis_client:
                data = await self.redis_client.get(cache_key)
                if data:
                    self.stats["hits"] += 1
                    return self._deserialize_data(data, config, deserializer)

            # Fallback to local cache
            if cache_key in self.local_cache:
                cache_entry = self.local_cache[cache_key]

                # Check TTL for local cache
                if cache_entry["expires_at"] > time.time():
                    self.stats["hits"] += 1
                    return cache_entry["data"]
                else:
                    # Remove expired entry
                    del self.local_cache[cache_key]

            self.stats["misses"] += 1
            return None

        except Exception as e:
            self.logger.error(f"Cache get error for key {cache_key}: {e}")
            self.stats["misses"] += 1
            return None

    async def set(
        self,
        key: str,
        value: Any,
        cache_type: CacheType,
        ttl_override: Optional[int] = None,
        serializer: Optional[Callable] = None
    ) -> bool:
        """
        Store item in cache with appropriate serialization and TTL.

        Args:
            key: Cache key
            value: Value to cache
            cache_type: Type of cached data
            ttl_override: Optional TTL override
            serializer: Optional custom serializer

        Returns:
            True if successfully cached
        """
        cache_key = self._build_cache_key(key, cache_type)
        config = self.cache_configs[cache_type]
        ttl = ttl_override or config.ttl

        try:
            # Serialize data
            serialized_data = self._serialize_data(value, config, serializer)

            # Store in Redis if available
            if self.redis_client:
                await self.redis_client.setex(cache_key, ttl, serialized_data)

            # Also store in local cache for faster access
            self.local_cache[cache_key] = {
                "data": value,
                "expires_at": time.time() + ttl,
                "cache_type": cache_type,
                "size": len(serialized_data) if isinstance(serialized_data, (str, bytes)) else 0
            }

            # Enforce local cache size limits
            await self._enforce_cache_limits(cache_type)

            self.stats["writes"] += 1
            return True

        except Exception as e:
            self.logger.error(f"Cache set error for key {cache_key}: {e}")
            return False

    async def delete(self, key: str, cache_type: CacheType) -> bool:
        """
        Delete item from cache.

        Args:
            key: Cache key
            cache_type: Type of cached data

        Returns:
            True if item was deleted
        """
        cache_key = self._build_cache_key(key, cache_type)

        try:
            deleted = False

            # Delete from Redis
            if self.redis_client:
                result = await self.redis_client.delete(cache_key)
                deleted = bool(result)

            # Delete from local cache
            if cache_key in self.local_cache:
                del self.local_cache[cache_key]
                deleted = True

            if deleted:
                self.stats["invalidations"] += 1

            return deleted

        except Exception as e:
            self.logger.error(f"Cache delete error for key {cache_key}: {e}")
            return False

    async def invalidate_pattern(self, pattern: str, cache_type: CacheType) -> int:
        """
        Invalidate cache entries matching a pattern.

        Args:
            pattern: Pattern to match (supports wildcards)
            cache_type: Type of cached data

        Returns:
            Number of invalidated entries
        """
        full_pattern = self._build_cache_key(pattern, cache_type)
        invalidated = 0

        try:
            # Invalidate from Redis
            if self.redis_client:
                keys = await self.redis_client.keys(full_pattern)
                if keys:
                    deleted = await self.redis_client.delete(*keys)
                    invalidated += deleted

            # Invalidate from local cache
            local_keys_to_delete = [
                key for key in self.local_cache.keys()
                if self._matches_pattern(key, full_pattern)
            ]

            for key in local_keys_to_delete:
                del self.local_cache[key]
                invalidated += 1

            self.stats["invalidations"] += invalidated
            self.logger.info(f"Invalidated {invalidated} cache entries matching pattern: {pattern}")

            return invalidated

        except Exception as e:
            self.logger.error(f"Cache pattern invalidation error: {e}")
            return 0

    async def warm_cache(
        self,
        warm_functions: List[Callable],
        priority_order: bool = True
    ) -> None:
        """
        Warm cache with frequently accessed data.

        Args:
            warm_functions: List of functions that populate cache
            priority_order: Whether to warm by cache priority
        """
        self.logger.info("Starting cache warming")

        try:
            if priority_order:
                # Sort by cache type priority
                sorted_types = sorted(
                    CacheType,
                    key=lambda ct: self.cache_configs[ct].priority,
                    reverse=True
                )
                self.logger.info(f"Warming cache in priority order: {[ct.value for ct in sorted_types]}")

            # Execute warming functions
            for warm_func in warm_functions:
                try:
                    if asyncio.iscoroutinefunction(warm_func):
                        await warm_func()
                    else:
                        warm_func()
                except Exception as e:
                    self.logger.error(f"Cache warming function failed: {e}")

            self.logger.info("Cache warming completed")

        except Exception as e:
            self.logger.error(f"Cache warming failed: {e}")

    async def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get comprehensive cache statistics.

        Returns:
            Dictionary with cache performance metrics
        """
        try:
            # Update efficiency calculation
            total_requests = self.stats["hits"] + self.stats["misses"]
            if total_requests > 0:
                self.stats["cache_efficiency"] = self.stats["hits"] / total_requests

            # Get Redis info if available
            redis_info = {}
            if self.redis_client:
                try:
                    info = await self.redis_client.info('memory')
                    redis_info = {
                        "used_memory": info.get("used_memory", 0),
                        "used_memory_human": info.get("used_memory_human", "0B"),
                        "max_memory": info.get("maxmemory", 0)
                    }
                except Exception as e:
                    self.logger.warning(f"Failed to get Redis memory info: {e}")

            # Calculate local cache stats
            local_cache_size = len(self.local_cache)
            local_memory_estimate = sum(
                entry.get("size", 0) for entry in self.local_cache.values()
            )

            return {
                "performance": self.stats.copy(),
                "local_cache": {
                    "size": local_cache_size,
                    "estimated_memory": local_memory_estimate
                },
                "redis_cache": redis_info,
                "cache_types": {
                    cache_type.value: {
                        "ttl": config.ttl,
                        "max_size": config.max_size,
                        "priority": config.priority
                    }
                    for cache_type, config in self.cache_configs.items()
                }
            }

        except Exception as e:
            self.logger.error(f"Failed to get cache stats: {e}")
            return {"error": str(e)}

    def _build_cache_key(self, key: str, cache_type: CacheType) -> str:
        """Build standardized cache key with namespace."""
        namespace = f"research_ai:{cache_type.value}"
        # Use hash for very long keys to avoid Redis key length limits
        if len(key) > 200:
            key_hash = hashlib.sha256(key.encode()).hexdigest()[:16]
            return f"{namespace}:h:{key_hash}"
        return f"{namespace}:{key}"

    def _serialize_data(
        self,
        data: Any,
        config: CacheConfig,
        custom_serializer: Optional[Callable] = None
    ) -> Union[str, bytes]:
        """Serialize data according to cache configuration."""
        if custom_serializer:
            return custom_serializer(data)

        if config.serialization == "json":
            # Handle numpy arrays and other special types
            if isinstance(data, np.ndarray):
                data = {"__numpy_array__": True, "data": data.tolist(), "dtype": str(data.dtype)}

            serialized = json.dumps(data, default=str)

        elif config.serialization == "pickle":
            serialized = pickle.dumps(data)

        else:
            # Default to JSON
            serialized = json.dumps(data, default=str)

        # Apply compression if configured
        if config.compression and isinstance(serialized, str):
            import gzip
            serialized = gzip.compress(serialized.encode())

        return serialized

    def _deserialize_data(
        self,
        data: Union[str, bytes],
        config: CacheConfig,
        custom_deserializer: Optional[Callable] = None
    ) -> Any:
        """Deserialize data according to cache configuration."""
        if custom_deserializer:
            return custom_deserializer(data)

        # Handle compression
        if config.compression and isinstance(data, bytes):
            import gzip
            try:
                data = gzip.decompress(data).decode()
            except Exception:
                # Data might not be compressed
                pass

        if config.serialization == "json":
            deserialized = json.loads(data)

            # Handle numpy arrays
            if isinstance(deserialized, dict) and deserialized.get("__numpy_array__"):
                return np.array(deserialized["data"], dtype=deserialized["dtype"])

            return deserialized

        elif config.serialization == "pickle":
            return pickle.loads(data)

        else:
            # Default to JSON
            return json.loads(data)

    def _matches_pattern(self, key: str, pattern: str) -> bool:
        """Check if key matches pattern (simple wildcard support)."""
        import fnmatch
        return fnmatch.fnmatch(key, pattern)

    async def _enforce_cache_limits(self, cache_type: CacheType) -> None:
        """Enforce cache size limits using configured strategy."""
        config = self.cache_configs[cache_type]

        if not config.max_size:
            return

        # Filter local cache entries by type
        type_entries = {
            key: entry for key, entry in self.local_cache.items()
            if entry.get("cache_type") == cache_type
        }

        if len(type_entries) <= config.max_size:
            return

        # Apply invalidation strategy
        if config.invalidation_strategy == "lru":
            # Remove oldest entries
            sorted_entries = sorted(
                type_entries.items(),
                key=lambda x: x[1]["expires_at"]
            )
            entries_to_remove = len(type_entries) - config.max_size

            for key, _ in sorted_entries[:entries_to_remove]:
                del self.local_cache[key]

        elif config.invalidation_strategy == "ttl":
            # Remove entries with shortest TTL
            current_time = time.time()
            sorted_entries = sorted(
                type_entries.items(),
                key=lambda x: x[1]["expires_at"] - current_time
            )
            entries_to_remove = len(type_entries) - config.max_size

            for key, _ in sorted_entries[:entries_to_remove]:
                del self.local_cache[key]

    async def _cache_maintenance_loop(self) -> None:
        """Background loop for cache maintenance tasks."""
        while True:
            try:
                await asyncio.sleep(300)  # Run every 5 minutes

                # Clean expired local cache entries
                current_time = time.time()
                expired_keys = [
                    key for key, entry in self.local_cache.items()
                    if entry["expires_at"] <= current_time
                ]

                for key in expired_keys:
                    del self.local_cache[key]

                if expired_keys:
                    self.logger.debug(f"Cleaned {len(expired_keys)} expired cache entries")

            except Exception as e:
                self.logger.error(f"Cache maintenance error: {e}")

    async def cleanup(self) -> None:
        """Clean up cache manager resources."""
        if self.redis_client:
            await self.redis_client.close()

        self.local_cache.clear()
        self.logger.info("Cache manager cleaned up")


# Cache decorators for easy integration
def cached(
    cache_type: CacheType,
    ttl: Optional[int] = None,
    key_builder: Optional[Callable] = None
):
    """
    Decorator for caching function results.

    Args:
        cache_type: Type of cache to use
        ttl: Optional TTL override
        key_builder: Optional custom key builder function
    """
    def decorator(func):
        async def wrapper(*args, **kwargs):
            # Get cache manager from the service instance
            if hasattr(args[0], 'cache_manager'):
                cache_manager = args[0].cache_manager
            else:
                # Fallback - create temporary cache manager
                cache_manager = CacheManager()
                await cache_manager.initialize()

            # Build cache key
            if key_builder:
                cache_key = key_builder(*args, **kwargs)
            else:
                # Default key building
                func_name = f"{func.__module__}.{func.__name__}"
                args_str = str(args[1:]) + str(kwargs)  # Skip self
                cache_key = f"{func_name}:{hashlib.md5(args_str.encode()).hexdigest()}"

            # Try to get from cache
            cached_result = await cache_manager.get(cache_key, cache_type)
            if cached_result is not None:
                return cached_result

            # Execute function and cache result
            if asyncio.iscoroutinefunction(func):
                result = await func(*args, **kwargs)
            else:
                result = func(*args, **kwargs)

            await cache_manager.set(cache_key, result, cache_type, ttl)
            return result

        return wrapper
    return decorator