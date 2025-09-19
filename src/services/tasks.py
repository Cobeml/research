"""
Background task definitions for the Local AI Research Assistant.

This module defines RQ tasks for document processing, embedding generation,
and other CPU/GPU intensive operations.
"""

import asyncio
from typing import Dict, Any, Optional
from uuid import UUID

from rq import get_current_job
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker

from src.core.config import settings
from src.core.logging import get_logger
from src.models.document import Document
from src.services.document import DocumentProcessor
from src.services.embedding import EmbeddingService
from src.services.zotero import ZoteroService

logger = get_logger(__name__)

# Create async engine for background tasks
engine = create_async_engine(
    str(settings.DATABASE_URL),
    pool_size=5,
    max_overflow=10,
    pool_pre_ping=True,
)

async_session_maker = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def _get_db_session() -> AsyncSession:
    """Get database session for background tasks."""
    return async_session_maker()


def process_document_task(document_id: str, file_data_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Background task for processing documents.

    Args:
        document_id: UUID of the document to process
        file_data_path: Optional path to file data (for large files)

    Returns:
        Processing result dictionary
    """
    job = get_current_job()
    if job:
        job.meta['status'] = 'processing'
        job.meta['stage'] = 'initializing'
        job.save_meta()

    logger.info(f"Starting document processing task for document: {document_id}")

    try:
        # Run async function in event loop
        result = asyncio.run(_process_document_async(document_id, file_data_path, job))

        if job:
            job.meta['status'] = 'completed'
            job.meta['result'] = result
            job.save_meta()

        logger.info(f"Document processing completed for: {document_id}")
        return result

    except Exception as e:
        logger.error(f"Document processing failed for {document_id}: {e}")

        if job:
            job.meta['status'] = 'failed'
            job.meta['error'] = str(e)
            job.save_meta()

        raise


async def _process_document_async(
    document_id: str,
    file_data_path: Optional[str],
    job=None
) -> Dict[str, Any]:
    """Async implementation of document processing."""
    async with async_session_maker() as db:
        try:
            # Get document from database
            document = await db.get(Document, UUID(document_id))
            if not document:
                raise ValueError(f"Document not found: {document_id}")

            if job:
                job.meta['stage'] = 'loading_file'
                job.save_meta()

            # Load file data if provided
            file_data = None
            if file_data_path:
                with open(file_data_path, 'rb') as f:
                    file_data = f.read()

            if job:
                job.meta['stage'] = 'processing_content'
                job.save_meta()

            # Initialize document processor
            processor = DocumentProcessor()

            # Process the document
            result = await processor.process_document(db, document, file_data)

            if job:
                job.meta['stage'] = 'generating_embeddings'
                job.save_meta()

            # Queue embedding generation
            await _queue_embedding_generation(document_id)

            return result

        except Exception as e:
            await db.rollback()
            raise


def generate_embeddings_task(document_id: str) -> Dict[str, Any]:
    """
    Background task for generating document embeddings.

    Args:
        document_id: UUID of the document to generate embeddings for

    Returns:
        Embedding generation result dictionary
    """
    job = get_current_job()
    if job:
        job.meta['status'] = 'processing'
        job.meta['stage'] = 'initializing'
        job.save_meta()

    logger.info(f"Starting embedding generation task for document: {document_id}")

    try:
        # Run async function in event loop
        result = asyncio.run(_generate_embeddings_async(document_id, job))

        if job:
            job.meta['status'] = 'completed'
            job.meta['result'] = result
            job.save_meta()

        logger.info(f"Embedding generation completed for: {document_id}")
        return result

    except Exception as e:
        logger.error(f"Embedding generation failed for {document_id}: {e}")

        if job:
            job.meta['status'] = 'failed'
            job.meta['error'] = str(e)
            job.save_meta()

        raise


async def _generate_embeddings_async(document_id: str, job=None) -> Dict[str, Any]:
    """Async implementation of embedding generation."""
    async with async_session_maker() as db:
        try:
            # Get document and chunks
            document = await db.get(Document, UUID(document_id))
            if not document:
                raise ValueError(f"Document not found: {document_id}")

            if job:
                job.meta['stage'] = 'loading_chunks'
                job.save_meta()

            # Get document chunks
            chunks = document.chunks
            if not chunks:
                logger.warning(f"No chunks found for document: {document_id}")
                return {"embeddings_generated": 0, "status": "no_chunks"}

            if job:
                job.meta['stage'] = 'initializing_embedding_service'
                job.save_meta()

            # Initialize embedding service
            embedding_service = EmbeddingService()
            await embedding_service.initialize()

            if job:
                job.meta['stage'] = 'generating_embeddings'
                job.meta['total_chunks'] = len(chunks)
                job.save_meta()

            # Generate embeddings for chunks
            embeddings_generated = 0

            for i, chunk in enumerate(chunks):
                try:
                    # Generate embedding for chunk content
                    embedding = await embedding_service.generate_single_embedding(chunk.content)

                    # Store embedding (this would typically go to vector database)
                    # For now, we'll create an EmbeddingRecord
                    from src.models.embedding import EmbeddingRecord
                    import numpy as np

                    embedding_record = EmbeddingRecord(
                        document_id=document.id,
                        chunk_id=chunk.id,
                        model_name=embedding_service.model_name,
                        embedding_dimension=len(embedding),
                        vector_data=embedding.tobytes(),
                        content_hash=hashlib.sha256(chunk.content.encode()).hexdigest(),
                        content_length=len(chunk.content),
                        text_preview=chunk.content[:500],
                        normalization_method="l2",
                        is_indexed=False
                    )

                    db.add(embedding_record)
                    embeddings_generated += 1

                    if job and i % 10 == 0:  # Update progress every 10 chunks
                        job.meta['processed_chunks'] = i + 1
                        job.save_meta()

                except Exception as e:
                    logger.error(f"Failed to generate embedding for chunk {chunk.id}: {e}")
                    continue

            await db.commit()
            await embedding_service.cleanup()

            return {
                "embeddings_generated": embeddings_generated,
                "total_chunks": len(chunks),
                "status": "completed"
            }

        except Exception as e:
            await db.rollback()
            raise


def sync_zotero_task(full_sync: bool = False) -> Dict[str, Any]:
    """
    Background task for syncing with Zotero.

    Args:
        full_sync: Whether to perform a full sync or incremental

    Returns:
        Sync result dictionary
    """
    job = get_current_job()
    if job:
        job.meta['status'] = 'processing'
        job.meta['stage'] = 'initializing'
        job.save_meta()

    logger.info(f"Starting Zotero sync task: full_sync={full_sync}")

    try:
        # Run async function in event loop
        result = asyncio.run(_sync_zotero_async(full_sync, job))

        if job:
            job.meta['status'] = 'completed'
            job.meta['result'] = result
            job.save_meta()

        logger.info(f"Zotero sync completed: {result}")
        return result

    except Exception as e:
        logger.error(f"Zotero sync failed: {e}")

        if job:
            job.meta['status'] = 'failed'
            job.meta['error'] = str(e)
            job.save_meta()

        raise


async def _sync_zotero_async(full_sync: bool, job=None) -> Dict[str, Any]:
    """Async implementation of Zotero sync."""
    async with async_session_maker() as db:
        try:
            if job:
                job.meta['stage'] = 'initializing_zotero_service'
                job.save_meta()

            # Initialize Zotero service
            zotero_service = ZoteroService()
            await zotero_service.initialize()

            if job:
                job.meta['stage'] = 'syncing_library'
                job.save_meta()

            # Perform sync
            sync_stats = await zotero_service.sync_library(db, full_sync)

            await zotero_service.cleanup()

            return sync_stats

        except Exception as e:
            raise


async def _queue_embedding_generation(document_id: str) -> None:
    """Queue embedding generation for a document."""
    try:
        from rq import Queue
        import redis

        # Connect to Redis
        redis_conn = redis.from_url(str(settings.REDIS_URL))
        queue = Queue('embeddings', connection=redis_conn)

        # Queue the task
        job = queue.enqueue(
            generate_embeddings_task,
            document_id,
            job_timeout='1h',
            job_id=f"embeddings_{document_id}"
        )

        logger.info(f"Queued embedding generation job: {job.id}")

    except Exception as e:
        logger.error(f"Failed to queue embedding generation: {e}")


def analyze_document_task(document_id: str, analysis_types: Optional[list] = None) -> Dict[str, Any]:
    """
    Background task for AI-powered document analysis.

    Args:
        document_id: UUID of the document to analyze
        analysis_types: Types of analysis to perform

    Returns:
        Analysis result dictionary
    """
    job = get_current_job()
    if job:
        job.meta['status'] = 'processing'
        job.meta['stage'] = 'initializing'
        job.save_meta()

    logger.info(f"Starting document analysis task for: {document_id}")

    try:
        # Run async function in event loop
        result = asyncio.run(_analyze_document_async(document_id, analysis_types, job))

        if job:
            job.meta['status'] = 'completed'
            job.meta['result'] = result
            job.save_meta()

        logger.info(f"Document analysis completed for: {document_id}")
        return result

    except Exception as e:
        logger.error(f"Document analysis failed for {document_id}: {e}")

        if job:
            job.meta['status'] = 'failed'
            job.meta['error'] = str(e)
            job.save_meta()

        raise


async def _analyze_document_async(
    document_id: str,
    analysis_types: Optional[list],
    job=None
) -> Dict[str, Any]:
    """Async implementation of document analysis."""
    async with async_session_maker() as db:
        try:
            # Get document
            document = await db.get(Document, UUID(document_id))
            if not document:
                raise ValueError(f"Document not found: {document_id}")

            if job:
                job.meta['stage'] = 'initializing_llm_service'
                job.save_meta()

            # Initialize LLM service
            from src.services.llm import LLMService
            llm_service = LLMService()
            await llm_service.initialize()

            if job:
                job.meta['stage'] = 'performing_analysis'
                job.save_meta()

            # Get document text (from chunks or full text)
            document_text = ""
            if document.chunks:
                document_text = "\n".join([chunk.content for chunk in document.chunks[:10]])  # Limit for analysis
            else:
                document_text = document.abstract or "No content available"

            # Perform different types of analysis
            analysis_results = {}

            if not analysis_types:
                analysis_types = ['summary', 'insights', 'questions']

            for analysis_type in analysis_types:
                if job:
                    job.meta['current_analysis'] = analysis_type
                    job.save_meta()

                try:
                    if analysis_type == 'summary':
                        result = await llm_service.summarize_document(document_text)
                        analysis_results['summary'] = result

                    elif analysis_type == 'insights':
                        result = await llm_service.extract_insights(document_text)
                        analysis_results['insights'] = result

                    elif analysis_type == 'questions':
                        topic = document.title or "research"
                        result = await llm_service.generate_research_questions(topic, document_text)
                        analysis_results['research_questions'] = result

                except Exception as e:
                    logger.error(f"Analysis type '{analysis_type}' failed: {e}")
                    analysis_results[analysis_type] = {"error": str(e)}

            await llm_service.cleanup()

            # Store results in database (create insights)
            if job:
                job.meta['stage'] = 'storing_results'
                job.save_meta()

            # TODO: Create Insight records from analysis results

            return {
                "document_id": document_id,
                "analysis_results": analysis_results,
                "status": "completed"
            }

        except Exception as e:
            raise