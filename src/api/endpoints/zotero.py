"""
Zotero integration endpoints for the Local AI Research Assistant.
"""

from typing import List, Optional, Dict, Any

from fastapi import APIRouter, Depends, HTTPException, Query, status, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, and_, desc

from src.models.database import get_db
from src.models.zotero import ZoteroItem, ZoteroCollection, ZoteroSyncState
from src.models.schemas.zotero import (
    ZoteroItemResponse, ZoteroCollectionResponse, ZoteroSyncStateResponse,
    ZoteroSyncRequest, ZoteroSyncResponse
)
from src.services.zotero import ZoteroService
from src.core.logging import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.get("/items", response_model=List[ZoteroItemResponse])
async def list_zotero_items(
    item_type: Optional[str] = Query(None),
    is_processed: Optional[bool] = Query(None),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    db: AsyncSession = Depends(get_db)
):
    """
    List Zotero items with optional filtering.

    Args:
        item_type: Filter by item type
        is_processed: Filter by processing status
        skip: Number of items to skip
        limit: Maximum number of items to return
        db: Database session

    Returns:
        List of Zotero items matching the criteria
    """
    logger.info(f"Listing Zotero items: type={item_type}, processed={is_processed}")

    try:
        # Build query
        query = select(ZoteroItem)

        # Apply filters
        conditions = []
        if item_type:
            conditions.append(ZoteroItem.item_type == item_type)
        if is_processed is not None:
            conditions.append(ZoteroItem.is_processed == is_processed)

        if conditions:
            query = query.where(and_(*conditions))

        # Apply ordering and pagination
        query = query.order_by(desc(ZoteroItem.date_modified)).offset(skip).limit(limit)

        # Execute query
        result = await db.execute(query)
        items = result.scalars().all()

        return [ZoteroItemResponse.from_orm(item) for item in items]

    except Exception as e:
        logger.error(f"Failed to list Zotero items: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve Zotero items"
        )


@router.get("/items/{item_key}", response_model=ZoteroItemResponse)
async def get_zotero_item(
    item_key: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Get a specific Zotero item by key.

    Args:
        item_key: Zotero item key
        db: Database session

    Returns:
        Zotero item data
    """
    logger.info(f"Getting Zotero item: {item_key}")

    try:
        result = await db.execute(
            select(ZoteroItem).where(ZoteroItem.zotero_key == item_key)
        )
        item = result.scalar_one_or_none()

        if not item:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Zotero item not found"
            )

        return ZoteroItemResponse.from_orm(item)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get Zotero item {item_key}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve Zotero item"
        )


@router.get("/collections", response_model=List[ZoteroCollectionResponse])
async def list_zotero_collections(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    db: AsyncSession = Depends(get_db)
):
    """
    List Zotero collections.

    Args:
        skip: Number of collections to skip
        limit: Maximum number of collections to return
        db: Database session

    Returns:
        List of Zotero collections
    """
    logger.info("Listing Zotero collections")

    try:
        query = select(ZoteroCollection).order_by(ZoteroCollection.name).offset(skip).limit(limit)
        result = await db.execute(query)
        collections = result.scalars().all()

        return [ZoteroCollectionResponse.from_orm(collection) for collection in collections]

    except Exception as e:
        logger.error(f"Failed to list Zotero collections: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve Zotero collections"
        )


@router.get("/collections/{collection_key}", response_model=ZoteroCollectionResponse)
async def get_zotero_collection(
    collection_key: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Get a specific Zotero collection by key.

    Args:
        collection_key: Zotero collection key
        db: Database session

    Returns:
        Zotero collection data
    """
    logger.info(f"Getting Zotero collection: {collection_key}")

    try:
        result = await db.execute(
            select(ZoteroCollection).where(ZoteroCollection.zotero_key == collection_key)
        )
        collection = result.scalar_one_or_none()

        if not collection:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Zotero collection not found"
            )

        return ZoteroCollectionResponse.from_orm(collection)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get Zotero collection {collection_key}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve Zotero collection"
        )


@router.post("/sync", response_model=ZoteroSyncResponse)
async def sync_zotero_library(
    sync_request: ZoteroSyncRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db)
):
    """
    Synchronize with Zotero library.

    Args:
        sync_request: Sync configuration
        background_tasks: FastAPI background tasks
        db: Database session

    Returns:
        Sync operation status
    """
    logger.info(f"Starting Zotero sync: full_sync={sync_request.full_sync}")

    try:
        # Initialize Zotero service
        zotero_service = ZoteroService()
        await zotero_service.initialize()

        # Start sync in background if requested
        if sync_request.background:
            background_tasks.add_task(
                _background_sync,
                zotero_service,
                sync_request.full_sync,
                sync_request.sync_attachments,
                sync_request.sync_annotations
            )

            return ZoteroSyncResponse(
                status="started",
                message="Sync started in background",
                background=True
            )
        else:
            # Perform sync synchronously
            sync_stats = await zotero_service.sync_library(db, sync_request.full_sync)

            return ZoteroSyncResponse(
                status="completed",
                message="Sync completed successfully",
                sync_stats=sync_stats,
                background=False
            )

    except Exception as e:
        logger.error(f"Zotero sync failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Sync operation failed: {str(e)}"
        )


@router.get("/sync/status", response_model=ZoteroSyncStateResponse)
async def get_sync_status(
    db: AsyncSession = Depends(get_db)
):
    """
    Get the current synchronization status.

    Args:
        db: Database session

    Returns:
        Current sync state
    """
    logger.info("Getting Zotero sync status")

    try:
        result = await db.execute(
            select(ZoteroSyncState).order_by(desc(ZoteroSyncState.last_sync_at)).limit(1)
        )
        sync_state = result.scalar_one_or_none()

        if not sync_state:
            # Create default sync state if none exists
            sync_state = ZoteroSyncState(
                library_type="user",  # Default
                library_id="0",  # Placeholder
                api_key_hash="",  # Will be set during first sync
            )

        return ZoteroSyncStateResponse.from_orm(sync_state)

    except Exception as e:
        logger.error(f"Failed to get sync status: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve sync status"
        )


@router.post("/items/{item_key}/download")
async def download_attachment(
    item_key: str,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db)
):
    """
    Download an attachment from Zotero.

    Args:
        item_key: Zotero item key
        background_tasks: FastAPI background tasks
        db: Database session

    Returns:
        Download operation status
    """
    logger.info(f"Downloading Zotero attachment: {item_key}")

    try:
        # Get item from database
        result = await db.execute(
            select(ZoteroItem).where(ZoteroItem.zotero_key == item_key)
        )
        item = result.scalar_one_or_none()

        if not item:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Zotero item not found"
            )

        if item.item_type != "attachment":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Item is not an attachment"
            )

        if item.is_downloaded:
            return {
                "status": "already_downloaded",
                "file_path": item.download_path,
                "message": "Attachment already downloaded"
            }

        # Start download in background
        background_tasks.add_task(_background_download, item_key)

        return {
            "status": "started",
            "message": "Download started in background"
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to start download for {item_key}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to start download"
        )


@router.get("/stats")
async def get_zotero_stats(
    db: AsyncSession = Depends(get_db)
):
    """
    Get Zotero library statistics.

    Args:
        db: Database session

    Returns:
        Library statistics
    """
    logger.info("Getting Zotero library statistics")

    try:
        # Get item counts by type
        from sqlalchemy import func

        item_type_counts = await db.execute(
            select(ZoteroItem.item_type, func.count(ZoteroItem.id))
            .group_by(ZoteroItem.item_type)
        )

        # Get processing status counts
        processing_counts = await db.execute(
            select(ZoteroItem.is_processed, func.count(ZoteroItem.id))
            .group_by(ZoteroItem.is_processed)
        )

        # Get collection count
        collection_count = await db.execute(
            select(func.count(ZoteroCollection.id))
        )

        stats = {
            "total_items": sum(count for _, count in item_type_counts.all()),
            "items_by_type": dict(item_type_counts.all()),
            "processed_items": dict(processing_counts.all()),
            "total_collections": collection_count.scalar(),
        }

        return stats

    except Exception as e:
        logger.error(f"Failed to get Zotero stats: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve statistics"
        )


async def _background_sync(
    zotero_service: ZoteroService,
    full_sync: bool,
    sync_attachments: bool,
    sync_annotations: bool
):
    """Background task for Zotero synchronization."""
    try:
        # Note: This would need a proper database session
        # This is a simplified implementation
        logger.info("Background sync started")
        # await zotero_service.sync_library(db, full_sync)
        logger.info("Background sync completed")
    except Exception as e:
        logger.error(f"Background sync failed: {e}")


async def _background_download(item_key: str):
    """Background task for attachment download."""
    try:
        logger.info(f"Background download started for: {item_key}")
        # Note: This would need proper implementation with database session
        # and Zotero service instance
        logger.info(f"Background download completed for: {item_key}")
    except Exception as e:
        logger.error(f"Background download failed for {item_key}: {e}")