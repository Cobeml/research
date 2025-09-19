"""
Embedding service for generating and managing text embeddings.

This module provides functionality for generating embeddings using BGE-M3 or other
embedding models, with support for batch processing and caching.
"""

import asyncio
import os
from typing import List, Optional, Dict, Any
import numpy as np
import time
from pathlib import Path

from sentence_transformers import SentenceTransformer
import torch
import redis

from src.core.config import settings
from src.core.logging import LoggingMixin
from src.utils.monitoring import track_embedding_generation


class EmbeddingService(LoggingMixin):
    """
    Service for generating text embeddings using transformer models.

    Supports BGE-M3 and other sentence transformer models with optimizations
    for batch processing and GPU acceleration.
    """

    def __init__(self):
        """Initialize the embedding service."""
        self.model: Optional[SentenceTransformer] = None
        self.model_name = settings.EMBEDDING_MODEL
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = settings.EMBEDDING_BATCH_SIZE

        # Production optimizations
        self._cache = None
        self._model_cache_dir = Path("./models/embeddings")
        self._model_cache_dir.mkdir(parents=True, exist_ok=True)

        # Performance tracking
        self._stats = {
            "embeddings_generated": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "total_time": 0.0,
            "avg_time_per_embedding": 0.0
        }

    async def initialize(self) -> None:
        """
        Initialize the embedding model with production optimizations.

        Loads the model and prepares it for inference with caching and warmup.
        """
        self.logger.info(f"Initializing embedding model: {self.model_name}")

        try:
            # Initialize Redis cache for embeddings
            await self._initialize_cache()

            # Load model in a thread to avoid blocking
            self.model = await asyncio.get_event_loop().run_in_executor(
                None, self._load_model
            )

            # Warm up the model for optimal performance
            await self._warmup_model()

            self.logger.info(
                f"Embedding model loaded successfully on device: {self.device}"
            )
            self.logger.info(f"Model dimension: {self.get_embedding_dimension()}")

        except Exception as e:
            self.logger.error(f"Failed to initialize embedding model: {e}")
            raise

    async def _initialize_cache(self) -> None:
        """Initialize Redis cache for embeddings."""
        try:
            self._cache = redis.from_url(str(settings.REDIS_URL), decode_responses=False)
            # Test connection
            await asyncio.get_event_loop().run_in_executor(None, self._cache.ping)
            self.logger.info("Embedding cache initialized successfully")
        except Exception as e:
            self.logger.warning(f"Failed to initialize embedding cache: {e}")
            self._cache = None

    async def _warmup_model(self) -> None:
        """Warm up the model with sample texts for optimal performance."""
        if not self.model:
            return

        warmup_texts = [
            "This is a sample text for model warmup.",
            "Research methodology and experimental design are crucial for scientific studies.",
            "Machine learning algorithms can process large datasets efficiently."
        ]

        self.logger.info("Warming up embedding model...")
        start_time = time.time()

        # Generate embeddings to warm up GPU/CPU
        await self.generate_embeddings(warmup_texts, normalize=True)

        warmup_time = time.time() - start_time
        self.logger.info(f"Model warmup completed in {warmup_time:.2f} seconds")

    def _load_model(self) -> SentenceTransformer:
        """
        Load the sentence transformer model with production optimizations.

        Returns:
            SentenceTransformer: The loaded model
        """
        try:
            # Try to load from local cache first
            local_model_path = self._model_cache_dir / self.model_name.replace("/", "_")

            if local_model_path.exists():
                self.logger.info(f"Loading model from cache: {local_model_path}")
                model = SentenceTransformer(
                    str(local_model_path),
                    device=self.device,
                    trust_remote_code=True
                )
            else:
                self.logger.info(f"Downloading model: {self.model_name}")
                model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                    trust_remote_code=True,
                    cache_folder=str(self._model_cache_dir)
                )

                # Save model to cache for future use
                try:
                    model.save(str(local_model_path))
                    self.logger.info(f"Model cached to: {local_model_path}")
                except Exception as e:
                    self.logger.warning(f"Failed to cache model: {e}")

            # Production optimizations
            model.eval()

            # Enable mixed precision if using CUDA
            if self.device == "cuda" and torch.cuda.is_available():
                # Check if CUDA supports mixed precision
                if torch.cuda.get_device_capability()[0] >= 7:
                    model.half()  # Use FP16 for faster inference
                    self.logger.info("Enabled FP16 precision for faster inference")

            # Set optimal number of threads for CPU inference
            if self.device == "cpu":
                torch.set_num_threads(min(4, os.cpu_count() or 1))

            return model

        except Exception as e:
            self.logger.error(f"Failed to load model {self.model_name}: {e}")
            raise

    @track_embedding_generation(settings.EMBEDDING_MODEL)
    async def generate_embeddings(
        self,
        texts: List[str],
        normalize: bool = True
    ) -> np.ndarray:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed
            normalize: Whether to normalize the embeddings

        Returns:
            numpy array of embeddings with shape (len(texts), embedding_dim)
        """
        if not self.model:
            raise RuntimeError("Embedding model not initialized")

        if not texts:
            return np.array([])

        self.logger.info(f"Generating embeddings for {len(texts)} texts")

        try:
            # Process in batches to manage memory
            all_embeddings = []

            for i in range(0, len(texts), self.batch_size):
                batch_texts = texts[i:i + self.batch_size]

                # Generate embeddings in executor to avoid blocking
                batch_embeddings = await asyncio.get_event_loop().run_in_executor(
                    None, self._generate_batch_embeddings, batch_texts, normalize
                )

                all_embeddings.append(batch_embeddings)

            # Concatenate all batches
            embeddings = np.vstack(all_embeddings)

            self.logger.info(
                f"Generated embeddings with shape: {embeddings.shape}"
            )

            return embeddings

        except Exception as e:
            self.logger.error(f"Failed to generate embeddings: {e}")
            raise

    def _generate_batch_embeddings(
        self,
        texts: List[str],
        normalize: bool
    ) -> np.ndarray:
        """
        Generate embeddings for a batch of texts (synchronous).

        Args:
            texts: List of text strings
            normalize: Whether to normalize embeddings

        Returns:
            numpy array of embeddings
        """
        with torch.no_grad():
            embeddings = self.model.encode(
                texts,
                normalize_embeddings=normalize,
                convert_to_numpy=True,
                show_progress_bar=False
            )

        return embeddings

    async def generate_single_embedding(
        self,
        text: str,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Generate embedding for a single text.

        Args:
            text: Text string to embed
            normalize: Whether to normalize the embedding

        Returns:
            numpy array embedding with shape (embedding_dim,)
        """
        embeddings = await self.generate_embeddings([text], normalize)
        return embeddings[0] if len(embeddings) > 0 else np.array([])

    async def compute_similarity(
        self,
        text1: str,
        text2: str
    ) -> float:
        """
        Compute cosine similarity between two texts.

        Args:
            text1: First text
            text2: Second text

        Returns:
            Cosine similarity score between -1 and 1
        """
        embeddings = await self.generate_embeddings([text1, text2])

        if len(embeddings) != 2:
            raise ValueError("Failed to generate embeddings for similarity computation")

        # Compute cosine similarity
        embedding1, embedding2 = embeddings[0], embeddings[1]
        similarity = np.dot(embedding1, embedding2) / (
            np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
        )

        return float(similarity)

    async def find_most_similar(
        self,
        query_text: str,
        candidate_texts: List[str],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Find the most similar texts to a query.

        Args:
            query_text: Query text
            candidate_texts: List of candidate texts
            top_k: Number of top results to return

        Returns:
            List of dictionaries with 'text', 'score', and 'index' keys
        """
        if not candidate_texts:
            return []

        # Generate embeddings for query and candidates
        all_texts = [query_text] + candidate_texts
        embeddings = await self.generate_embeddings(all_texts)

        query_embedding = embeddings[0]
        candidate_embeddings = embeddings[1:]

        # Compute similarities
        similarities = np.dot(candidate_embeddings, query_embedding)

        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]

        # Prepare results
        results = []
        for idx in top_indices:
            results.append({
                'text': candidate_texts[idx],
                'score': float(similarities[idx]),
                'index': int(idx)
            })

        return results

    def get_embedding_dimension(self) -> int:
        """
        Get the embedding dimension of the current model.

        Returns:
            Embedding dimension
        """
        if not self.model:
            raise RuntimeError("Embedding model not initialized")

        return self.model.get_sentence_embedding_dimension()

    async def cleanup(self) -> None:
        """Clean up resources."""
        if self.model:
            # Clear GPU memory
            if self.device == "cuda":
                torch.cuda.empty_cache()

            self.model = None
            self.logger.info("Embedding service cleaned up")