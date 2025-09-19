"""
Document management endpoints for the Local AI Research Assistant.
"""

from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, and_, or_, desc

from src.models.database import get_db
from src.models.document import Document, DocumentChunk, DocumentMetadata
from src.models.schemas.document import (
    DocumentResponse, DocumentCreate, DocumentUpdate,
    DocumentChunkResponse, DocumentMetadataResponse
)
from src.core.logging import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.get("/", response_model=List[DocumentResponse])
async def list_documents(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    search: Optional[str] = Query(None),
    document_type: Optional[str] = Query(None),
    source: Optional[str] = Query(None),
    is_processed: Optional[bool] = Query(None),
    db: AsyncSession = Depends(get_db)
):
    """
    List documents with optional filtering and pagination.

    Args:
        skip: Number of documents to skip
        limit: Maximum number of documents to return
        search: Search term for title and abstract
        document_type: Filter by document type
        source: Filter by source (zotero, upload, etc.)
        is_processed: Filter by processing status
        db: Database session

    Returns:
        List of documents matching the criteria
    """
    logger.info(f"Listing documents: skip={skip}, limit={limit}, search='{search}'")

    try:
        # Build query
        query = select(Document)

        # Apply filters
        conditions = []
        if search:
            search_pattern = f"%{search}%"
            conditions.append(
                or_(
                    Document.title.ilike(search_pattern),
                    Document.abstract.ilike(search_pattern)
                )
            )

        if document_type:
            conditions.append(Document.document_type == document_type)

        if source:
            conditions.append(Document.source == source)

        if is_processed is not None:
            conditions.append(Document.is_processed == is_processed)

        if conditions:
            query = query.where(and_(*conditions))

        # Apply ordering and pagination
        query = query.order_by(desc(Document.created_at)).offset(skip).limit(limit)

        # Execute query
        result = await db.execute(query)
        documents = result.scalars().all()

        return [DocumentResponse.from_orm(doc) for doc in documents]

    except Exception as e:
        logger.error(f"Failed to list documents: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve documents"
        )


@router.post("/", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def create_document(
    document: DocumentCreate,
    db: AsyncSession = Depends(get_db)
):
    """
    Create a new document record.

    Args:
        document: Document data
        db: Database session

    Returns:
        Created document
    """
    logger.info(f"Creating document: {document.title}")

    try:
        # Create document instance
        db_document = Document(**document.dict())
        db.add(db_document)
        await db.commit()
        await db.refresh(db_document)

        logger.info(f"Created document with ID: {db_document.id}")
        return DocumentResponse.from_orm(db_document)

    except Exception as e:
        logger.error(f"Failed to create document: {e}")
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create document"
        )


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """
    Get a specific document by ID.

    Args:
        document_id: Document UUID
        db: Database session

    Returns:
        Document data
    """
    logger.info(f"Getting document: {document_id}")

    try:
        result = await db.execute(
            select(Document).where(Document.id == document_id)
        )
        document = result.scalar_one_or_none()

        if not document:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found"
            )

        return DocumentResponse.from_orm(document)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get document {document_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve document"
        )


@router.put("/{document_id}", response_model=DocumentResponse)
async def update_document(
    document_id: UUID,
    document_update: DocumentUpdate,
    db: AsyncSession = Depends(get_db)
):
    """
    Update a document.

    Args:
        document_id: Document UUID
        document_update: Updated document data
        db: Database session

    Returns:
        Updated document
    """
    logger.info(f"Updating document: {document_id}")

    try:
        result = await db.execute(
            select(Document).where(Document.id == document_id)
        )
        document = result.scalar_one_or_none()

        if not document:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found"
            )

        # Update fields
        update_data = document_update.dict(exclude_unset=True)
        for field, value in update_data.items():
            setattr(document, field, value)

        await db.commit()
        await db.refresh(document)

        logger.info(f"Updated document: {document_id}")
        return DocumentResponse.from_orm(document)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to update document {document_id}: {e}")
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update document"
        )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """
    Delete a document and all associated data.

    Args:
        document_id: Document UUID
        db: Database session
    """
    logger.info(f"Deleting document: {document_id}")

    try:
        result = await db.execute(
            select(Document).where(Document.id == document_id)
        )
        document = result.scalar_one_or_none()

        if not document:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found"
            )

        await db.delete(document)
        await db.commit()

        logger.info(f"Deleted document: {document_id}")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete document {document_id}: {e}")
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete document"
        )


@router.get("/{document_id}/chunks", response_model=List[DocumentChunkResponse])
async def get_document_chunks(
    document_id: UUID,
    chunk_type: Optional[str] = Query(None),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    db: AsyncSession = Depends(get_db)
):
    """
    Get chunks for a specific document.

    Args:
        document_id: Document UUID
        chunk_type: Filter by chunk type
        skip: Number of chunks to skip
        limit: Maximum number of chunks to return
        db: Database session

    Returns:
        List of document chunks
    """
    logger.info(f"Getting chunks for document: {document_id}")

    try:
        # Verify document exists
        result = await db.execute(
            select(Document).where(Document.id == document_id)
        )
        document = result.scalar_one_or_none()

        if not document:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found"
            )

        # Build query for chunks
        query = select(DocumentChunk).where(DocumentChunk.document_id == document_id)

        if chunk_type:
            query = query.where(DocumentChunk.chunk_type == chunk_type)

        query = query.order_by(DocumentChunk.chunk_index).offset(skip).limit(limit)

        # Execute query
        result = await db.execute(query)
        chunks = result.scalars().all()

        return [DocumentChunkResponse.from_orm(chunk) for chunk in chunks]

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get chunks for document {document_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve document chunks"
        )


@router.get("/{document_id}/metadata", response_model=DocumentMetadataResponse)
async def get_document_metadata(
    document_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """
    Get metadata for a specific document.

    Args:
        document_id: Document UUID
        db: Database session

    Returns:
        Document metadata
    """
    logger.info(f"Getting metadata for document: {document_id}")

    try:
        result = await db.execute(
            select(DocumentMetadata).where(DocumentMetadata.document_id == document_id)
        )
        metadata = result.scalar_one_or_none()

        if not metadata:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document metadata not found"
            )

        return DocumentMetadataResponse.from_orm(metadata)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get metadata for document {document_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve document metadata"
        )


@router.post("/upload", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    title: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
):
    """
    Upload a document file and create a document record.

    Args:
        file: Uploaded file
        title: Optional document title
        db: Database session

    Returns:
        Created document
    """
    logger.info(f"Uploading document: {file.filename}")

    # Validate file type
    if not file.filename.lower().endswith(tuple(settings.ALLOWED_EXTENSIONS)):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File type not supported. Allowed: {settings.ALLOWED_EXTENSIONS}"
        )

    # Validate file size (this is a placeholder - actual implementation would check file size)
    # if file.size > settings.MAX_FILE_SIZE * 1024 * 1024:
    #     raise HTTPException(
    #         status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
    #         detail=f"File too large. Maximum size: {settings.MAX_FILE_SIZE}MB"
    #     )

    try:
        # Create document record
        document_data = {
            "title": title or file.filename,
            "file_name": file.filename,
            "mime_type": file.content_type,
            "source": "upload",
            "document_type": "research_paper",  # Default type
            "processing_status": "pending"
        }

        db_document = Document(**document_data)
        db.add(db_document)
        await db.commit()
        await db.refresh(db_document)

        # TODO: Save file to storage and update file_path
        # TODO: Queue document for processing

        logger.info(f"Uploaded document with ID: {db_document.id}")
        return DocumentResponse.from_orm(db_document)

    except Exception as e:
        logger.error(f"Failed to upload document: {e}")
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to upload document"
        )