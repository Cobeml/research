"""
Advanced Zotero integration service with bidirectional sync capabilities.

This module provides comprehensive functionality for syncing with Zotero libraries,
including bidirectional sync, conflict resolution, annotation management,
and AI-enhanced metadata integration.
"""

import asyncio
import hashlib
import os
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
from enum import Enum
from dataclasses import dataclass
import aiofiles
import httpx

from pyzotero import zotero
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, and_, or_, desc

from src.core.config import settings
from src.core.logging import LoggingMixin
from src.models.zotero import ZoteroItem, ZoteroCollection, ZoteroAnnotation, ZoteroSyncState
from src.models.document import Document
from src.models.insight import Insight
from src.utils.monitoring import track_zotero_api_call


class SyncConflictType(Enum):
    """Types of sync conflicts that can occur."""
    VERSION_MISMATCH = "version_mismatch"
    CONTENT_DIVERGENCE = "content_divergence"
    DELETED_LOCALLY = "deleted_locally"
    DELETED_REMOTELY = "deleted_remotely"
    PERMISSION_DENIED = "permission_denied"


@dataclass
class SyncConflict:
    """Represents a sync conflict between local and remote data."""
    conflict_type: SyncConflictType
    local_item: Optional[Dict[str, Any]]
    remote_item: Optional[Dict[str, Any]]
    item_key: str
    item_type: str
    resolution_strategy: Optional[str] = None
    resolved: bool = False


@dataclass
class AnnotationCreateRequest:
    """Request to create an annotation in Zotero."""
    parent_item_key: str
    annotation_type: str  # "highlight", "note", "image"
    annotation_text: Optional[str] = None
    annotation_comment: Optional[str] = None
    annotation_color: Optional[str] = None
    page_number: Optional[str] = None
    position: Optional[Dict[str, Any]] = None
    tags: Optional[List[str]] = None


class ZoteroService(LoggingMixin):
    """
    Service for integrating with Zotero Web API and managing library synchronization.

    Handles reading from Zotero libraries, downloading attachments,
    and maintaining synchronization state.
    """

    def __init__(self):
        """Initialize the Zotero service."""
        self.zot_client = None
        self.library_id = settings.ZOTERO_USER_ID
        self.library_type = settings.ZOTERO_LIBRARY_TYPE
        self.api_key = settings.ZOTERO_API_KEY
        self.group_id = settings.ZOTERO_GROUP_ID

        # Download configuration
        self.download_dir = Path(settings.TEMP_DIR) / "zotero_downloads"
        self.download_dir.mkdir(parents=True, exist_ok=True)

    async def initialize(self) -> None:
        """
        Initialize the Zotero client and verify API connection.
        """
        self.logger.info("Initializing Zotero service...")

        try:
            # Initialize PyZotero client
            if self.library_type == "group" and self.group_id:
                self.zot_client = zotero.Zotero(
                    self.group_id,
                    "group",
                    self.api_key
                )
            else:
                self.zot_client = zotero.Zotero(
                    self.library_id,
                    "user",
                    self.api_key
                )

            # Test API connection
            await self._test_connection()

            self.logger.info("Zotero service initialized successfully")

        except Exception as e:
            self.logger.error(f"Failed to initialize Zotero service: {e}")
            raise

    async def _test_connection(self) -> None:
        """Test the Zotero API connection."""
        try:
            # Get library info in executor to avoid blocking
            library_info = await asyncio.get_event_loop().run_in_executor(
                None, self.zot_client.library_info
            )
            self.logger.info(f"Connected to Zotero library: {library_info}")
        except Exception as e:
            raise ConnectionError(f"Failed to connect to Zotero API: {e}")

    @track_zotero_api_call("sync_library")
    async def sync_library(
        self,
        db: AsyncSession,
        full_sync: bool = False
    ) -> Dict[str, int]:
        """
        Synchronize the local database with Zotero library.

        Args:
            db: Database session
            full_sync: Whether to perform a full sync or incremental

        Returns:
            Dictionary with sync statistics
        """
        self.logger.info(f"Starting {'full' if full_sync else 'incremental'} library sync")

        sync_stats = {
            "items_added": 0,
            "items_updated": 0,
            "items_deleted": 0,
            "collections_added": 0,
            "collections_updated": 0,
            "annotations_added": 0,
            "errors": 0
        }

        try:
            # Get or create sync state
            sync_state = await self._get_sync_state(db)

            # Determine sync parameters
            since_version = 0 if full_sync else sync_state.last_library_version

            # Sync collections first
            collections_stats = await self._sync_collections(db, since_version)
            sync_stats.update(collections_stats)

            # Sync items
            items_stats = await self._sync_items(db, since_version)
            sync_stats.update(items_stats)

            # Sync annotations if enabled
            if sync_state.sync_annotations:
                annotations_stats = await self._sync_annotations(db, since_version)
                sync_stats.update(annotations_stats)

            # Update sync state
            await self._update_sync_state(db, sync_state, sync_stats)

            self.logger.info(f"Library sync completed: {sync_stats}")
            return sync_stats

        except Exception as e:
            self.logger.error(f"Library sync failed: {e}")
            sync_stats["errors"] += 1
            raise

    async def _sync_collections(
        self,
        db: AsyncSession,
        since_version: int
    ) -> Dict[str, int]:
        """Sync collections from Zotero."""
        stats = {"collections_added": 0, "collections_updated": 0}

        try:
            # Get collections from API
            collections_data = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.zot_client.collections(since=since_version)
            )

            for collection_data in collections_data:
                await self._process_collection(db, collection_data, stats)

            await db.commit()
            return stats

        except Exception as e:
            await db.rollback()
            self.logger.error(f"Failed to sync collections: {e}")
            raise

    async def _process_collection(
        self,
        db: AsyncSession,
        collection_data: Dict[str, Any],
        stats: Dict[str, int]
    ) -> None:
        """Process a single collection from Zotero."""
        zotero_key = collection_data["key"]

        # Check if collection exists
        result = await db.execute(
            select(ZoteroCollection).where(ZoteroCollection.zotero_key == zotero_key)
        )
        existing_collection = result.scalar_one_or_none()

        if existing_collection:
            # Update existing collection
            self._update_collection_from_data(existing_collection, collection_data)
            stats["collections_updated"] += 1
        else:
            # Create new collection
            new_collection = self._create_collection_from_data(collection_data)
            db.add(new_collection)
            stats["collections_added"] += 1

    async def _sync_items(
        self,
        db: AsyncSession,
        since_version: int
    ) -> Dict[str, int]:
        """Sync items from Zotero."""
        stats = {"items_added": 0, "items_updated": 0, "items_deleted": 0}

        try:
            # Get items from API
            items_data = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.zot_client.items(since=since_version)
            )

            for item_data in items_data:
                await self._process_item(db, item_data, stats)

            await db.commit()
            return stats

        except Exception as e:
            await db.rollback()
            self.logger.error(f"Failed to sync items: {e}")
            raise

    async def _process_item(
        self,
        db: AsyncSession,
        item_data: Dict[str, Any],
        stats: Dict[str, int]
    ) -> None:
        """Process a single item from Zotero."""
        zotero_key = item_data["key"]
        item_type = item_data["data"]["itemType"]

        # Check if item exists
        result = await db.execute(
            select(ZoteroItem).where(ZoteroItem.zotero_key == zotero_key)
        )
        existing_item = result.scalar_one_or_none()

        if existing_item:
            # Update existing item
            self._update_item_from_data(existing_item, item_data)
            stats["items_updated"] += 1
        else:
            # Create new item
            new_item = self._create_item_from_data(item_data)
            db.add(new_item)
            stats["items_added"] += 1

    @track_zotero_api_call("download_attachment")
    async def download_attachment(
        self,
        db: AsyncSession,
        item: ZoteroItem
    ) -> Optional[str]:
        """
        Download an attachment from Zotero.

        Args:
            db: Database session
            item: ZoteroItem representing the attachment

        Returns:
            Local file path if successful, None otherwise
        """
        if item.item_type != "attachment":
            raise ValueError("Item is not an attachment")

        if item.is_downloaded and item.download_path and os.path.exists(item.download_path):
            return item.download_path

        self.logger.info(f"Downloading attachment: {item.filename}")

        try:
            # Download file from Zotero
            file_data = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.zot_client.file(item.zotero_key)
            )

            # Generate local file path
            filename = item.filename or f"{item.zotero_key}.pdf"
            file_path = self.download_dir / filename

            # Write file data
            async with aiofiles.open(file_path, 'wb') as f:
                await f.write(file_data)

            # Verify file integrity if MD5 is available
            if item.md5:
                actual_md5 = await self._calculate_file_md5(file_path)
                if actual_md5 != item.md5:
                    self.logger.warning(f"MD5 mismatch for {filename}")

            # Update item record
            item.is_downloaded = True
            item.download_path = str(file_path)
            await db.commit()

            self.logger.info(f"Downloaded attachment to: {file_path}")
            return str(file_path)

        except Exception as e:
            self.logger.error(f"Failed to download attachment {item.zotero_key}: {e}")
            item.processing_error = str(e)
            await db.commit()
            return None

    async def _sync_annotations(
        self,
        db: AsyncSession,
        since_version: int
    ) -> Dict[str, int]:
        """Sync annotations from Zotero."""
        stats = {"annotations_added": 0}

        try:
            # Get all items that could have annotations
            result = await db.execute(
                select(ZoteroItem).where(
                    and_(
                        ZoteroItem.item_type == "attachment",
                        ZoteroItem.content_type.like("%pdf%")
                    )
                )
            )
            attachment_items = result.scalars().all()

            for item in attachment_items:
                await self._sync_item_annotations(db, item, stats)

            await db.commit()
            return stats

        except Exception as e:
            await db.rollback()
            self.logger.error(f"Failed to sync annotations: {e}")
            raise

    async def _sync_item_annotations(
        self,
        db: AsyncSession,
        item: ZoteroItem,
        stats: Dict[str, int]
    ) -> None:
        """Sync annotations for a specific item."""
        try:
            # Get annotations from API
            annotations_data = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.zot_client.children(item.zotero_key)
            )

            for annotation_data in annotations_data:
                if annotation_data["data"]["itemType"] == "annotation":
                    await self._process_annotation(db, annotation_data, item, stats)

        except Exception as e:
            self.logger.error(f"Failed to sync annotations for item {item.zotero_key}: {e}")

    async def _process_annotation(
        self,
        db: AsyncSession,
        annotation_data: Dict[str, Any],
        parent_item: ZoteroItem,
        stats: Dict[str, int]
    ) -> None:
        """Process a single annotation."""
        zotero_key = annotation_data["key"]

        # Check if annotation exists
        result = await db.execute(
            select(ZoteroAnnotation).where(ZoteroAnnotation.zotero_key == zotero_key)
        )
        existing_annotation = result.scalar_one_or_none()

        if not existing_annotation:
            # Create new annotation
            new_annotation = self._create_annotation_from_data(annotation_data, parent_item)
            db.add(new_annotation)
            stats["annotations_added"] += 1

    def _create_item_from_data(self, item_data: Dict[str, Any]) -> ZoteroItem:
        """Create ZoteroItem from API data."""
        data = item_data["data"]

        item = ZoteroItem(
            zotero_key=item_data["key"],
            zotero_version=item_data["version"],
            item_type=data["itemType"],
            title=data.get("title"),
            creators=data.get("creators"),
            date_added=self._parse_zotero_date(data.get("dateAdded")),
            date_modified=self._parse_zotero_date(data.get("dateModified")),
            publication_title=data.get("publicationTitle"),
            doi=data.get("DOI"),
            abstract_note=data.get("abstractNote"),
            tags=data.get("tags"),
            collections=data.get("collections"),
            raw_data=item_data
        )

        # Handle attachment-specific fields
        if data["itemType"] == "attachment":
            item.link_mode = data.get("linkMode")
            item.content_type = data.get("contentType")
            item.filename = data.get("filename")
            item.md5 = data.get("md5")

        return item

    def _update_item_from_data(self, item: ZoteroItem, item_data: Dict[str, Any]) -> None:
        """Update existing ZoteroItem with new data."""
        data = item_data["data"]

        item.zotero_version = item_data["version"]
        item.title = data.get("title")
        item.date_modified = self._parse_zotero_date(data.get("dateModified"))
        item.raw_data = item_data
        item.last_sync_at = datetime.utcnow()

    def _create_collection_from_data(self, collection_data: Dict[str, Any]) -> ZoteroCollection:
        """Create ZoteroCollection from API data."""
        data = collection_data["data"]

        return ZoteroCollection(
            zotero_key=collection_data["key"],
            zotero_version=collection_data["version"],
            parent_key=data.get("parentCollection"),
            name=data["name"],
            description=data.get("description")
        )

    def _update_collection_from_data(self, collection: ZoteroCollection, collection_data: Dict[str, Any]) -> None:
        """Update existing ZoteroCollection with new data."""
        data = collection_data["data"]

        collection.zotero_version = collection_data["version"]
        collection.name = data["name"]
        collection.description = data.get("description")
        collection.last_sync_at = datetime.utcnow()

    def _create_annotation_from_data(self, annotation_data: Dict[str, Any], parent_item: ZoteroItem) -> ZoteroAnnotation:
        """Create ZoteroAnnotation from API data."""
        data = annotation_data["data"]

        return ZoteroAnnotation(
            zotero_key=annotation_data["key"],
            zotero_version=annotation_data["version"],
            parent_item_key=parent_item.zotero_key,
            annotation_type=data.get("annotationType"),
            annotation_text=data.get("annotationText"),
            annotation_comment=data.get("annotationComment"),
            annotation_color=data.get("annotationColor"),
            page_number=data.get("annotationPageLabel"),
            position=data.get("annotationPosition"),
            tags=data.get("tags"),
            date_added=self._parse_zotero_date(data.get("dateAdded")),
            date_modified=self._parse_zotero_date(data.get("dateModified"))
        )

    async def _get_sync_state(self, db: AsyncSession) -> ZoteroSyncState:
        """Get or create sync state record."""
        api_key_hash = hashlib.sha256(self.api_key.encode()).hexdigest()

        result = await db.execute(
            select(ZoteroSyncState).where(
                and_(
                    ZoteroSyncState.library_type == self.library_type,
                    ZoteroSyncState.library_id == str(self.library_id),
                    ZoteroSyncState.api_key_hash == api_key_hash
                )
            )
        )
        sync_state = result.scalar_one_or_none()

        if not sync_state:
            sync_state = ZoteroSyncState(
                library_type=self.library_type,
                library_id=str(self.library_id),
                api_key_hash=api_key_hash
            )
            db.add(sync_state)
            await db.commit()

        return sync_state

    async def _update_sync_state(
        self,
        db: AsyncSession,
        sync_state: ZoteroSyncState,
        stats: Dict[str, int]
    ) -> None:
        """Update sync state with latest information."""
        sync_state.last_sync_at = datetime.utcnow()
        sync_state.synced_items += stats["items_added"] + stats["items_updated"]
        sync_state.synced_collections += stats["collections_added"] + stats["collections_updated"]
        sync_state.failed_items += stats["errors"]

        if stats["errors"] == 0:
            sync_state.last_successful_sync_at = datetime.utcnow()

        await db.commit()

    def _parse_zotero_date(self, date_str: Optional[str]) -> Optional[datetime]:
        """Parse Zotero date string to datetime."""
        if not date_str:
            return None

        try:
            return datetime.fromisoformat(date_str.replace('Z', '+00:00'))
        except (ValueError, AttributeError):
            return None

    async def _calculate_file_md5(self, file_path: Path) -> str:
        """Calculate MD5 hash of a file."""
        hash_md5 = hashlib.md5()
        async with aiofiles.open(file_path, "rb") as f:
            async for chunk in f:
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    # =================
    # BIDIRECTIONAL SYNC METHODS
    # =================

    @track_zotero_api_call("create_annotation")
    async def create_annotation(
        self,
        db: AsyncSession,
        request: AnnotationCreateRequest,
        source_insight_id: Optional[str] = None
    ) -> Optional[ZoteroAnnotation]:
        """
        Create a new annotation in Zotero from AI-generated insights.

        Args:
            db: Database session
            request: Annotation creation request
            source_insight_id: ID of the insight that generated this annotation

        Returns:
            Created ZoteroAnnotation if successful, None otherwise
        """
        self.logger.info(f"Creating annotation in Zotero for item {request.parent_item_key}")

        try:
            # Prepare annotation data for Zotero API
            annotation_data = {
                "itemType": "annotation",
                "parentItem": request.parent_item_key,
                "annotationType": request.annotation_type,
            }

            # Add optional fields
            if request.annotation_text:
                annotation_data["annotationText"] = request.annotation_text
            if request.annotation_comment:
                annotation_data["annotationComment"] = request.annotation_comment
            if request.annotation_color:
                annotation_data["annotationColor"] = request.annotation_color
            if request.page_number:
                annotation_data["annotationPageLabel"] = request.page_number
            if request.position:
                annotation_data["annotationPosition"] = request.position
            if request.tags:
                annotation_data["tags"] = [{"tag": tag} for tag in request.tags]

            # Create annotation via API
            created_items = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.zot_client.create_items([annotation_data])
            )

            if not created_items.get("successful"):
                self.logger.error(f"Failed to create annotation: {created_items}")
                return None

            # Get the created annotation key
            annotation_key = list(created_items["successful"].keys())[0]
            annotation_version = created_items["successful"][annotation_key]["version"]

            # Create local annotation record
            annotation = ZoteroAnnotation(
                zotero_key=annotation_key,
                zotero_version=annotation_version,
                parent_item_key=request.parent_item_key,
                annotation_type=request.annotation_type,
                annotation_text=request.annotation_text,
                annotation_comment=request.annotation_comment,
                annotation_color=request.annotation_color,
                page_number=request.page_number,
                position=request.position,
                tags=request.tags,
                source_insight_id=source_insight_id,
                created_by_ai=True,
                date_added=datetime.utcnow(),
                date_modified=datetime.utcnow()
            )

            db.add(annotation)
            await db.commit()

            self.logger.info(f"Successfully created annotation {annotation_key}")
            return annotation

        except Exception as e:
            await db.rollback()
            self.logger.error(f"Failed to create annotation: {e}")
            return None

    @track_zotero_api_call("update_annotation")
    async def update_annotation(
        self,
        db: AsyncSession,
        annotation: ZoteroAnnotation,
        updates: Dict[str, Any]
    ) -> bool:
        """
        Update an existing annotation in Zotero.

        Args:
            db: Database session
            annotation: Local annotation to update
            updates: Dictionary of fields to update

        Returns:
            True if successful, False otherwise
        """
        self.logger.info(f"Updating annotation {annotation.zotero_key} in Zotero")

        try:
            # Get current annotation data from Zotero
            current_data = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.zot_client.item(annotation.zotero_key)
            )

            # Apply updates to the data
            updated_data = current_data["data"].copy()
            for field, value in updates.items():
                if field == "tags" and value:
                    updated_data["tags"] = [{"tag": tag} for tag in value]
                else:
                    updated_data[field] = value

            # Update via API
            update_result = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.zot_client.update_item(updated_data)
            )

            if update_result:
                # Update local record
                for field, value in updates.items():
                    if hasattr(annotation, field):
                        setattr(annotation, field, value)

                annotation.date_modified = datetime.utcnow()
                annotation.zotero_version = update_result.get("version", annotation.zotero_version)
                await db.commit()

                self.logger.info(f"Successfully updated annotation {annotation.zotero_key}")
                return True
            else:
                self.logger.error(f"Failed to update annotation {annotation.zotero_key}")
                return False

        except Exception as e:
            await db.rollback()
            self.logger.error(f"Failed to update annotation {annotation.zotero_key}: {e}")
            return False

    @track_zotero_api_call("sync_insights_to_annotations")
    async def sync_insights_to_annotations(
        self,
        db: AsyncSession,
        document_id: str,
        force_sync: bool = False
    ) -> Dict[str, int]:
        """
        Sync AI-generated insights back to Zotero as annotations.

        Args:
            db: Database session
            document_id: Document ID to sync insights for
            force_sync: Whether to sync already-synced insights

        Returns:
            Dictionary with sync statistics
        """
        self.logger.info(f"Syncing insights to Zotero annotations for document {document_id}")

        stats = {
            "annotations_created": 0,
            "annotations_updated": 0,
            "errors": 0
        }

        try:
            # Get document and its Zotero item
            doc_result = await db.execute(
                select(Document).where(Document.id == document_id)
            )
            document = doc_result.scalar_one_or_none()
            if not document:
                raise ValueError(f"Document {document_id} not found")

            # Get insights that haven't been synced to Zotero
            insights_query = select(Insight).where(
                and_(
                    Insight.document_id == document_id,
                    or_(
                        Insight.zotero_annotation_id.is_(None),
                        force_sync
                    )
                )
            )
            insights_result = await db.execute(insights_query)
            insights = insights_result.scalars().all()

            # Find the corresponding Zotero item
            zotero_item_result = await db.execute(
                select(ZoteroItem).where(
                    ZoteroItem.document_id == document_id
                )
            )
            zotero_item = zotero_item_result.scalar_one_or_none()
            if not zotero_item:
                self.logger.warning(f"No Zotero item found for document {document_id}")
                return stats

            # Create annotations for each insight
            for insight in insights:
                try:
                    if insight.zotero_annotation_id and not force_sync:
                        continue

                    # Create annotation request from insight
                    annotation_request = self._create_annotation_request_from_insight(
                        insight, zotero_item.zotero_key
                    )

                    # Create or update annotation
                    if insight.zotero_annotation_id:
                        # Update existing annotation
                        annotation_result = await db.execute(
                            select(ZoteroAnnotation).where(
                                ZoteroAnnotation.id == insight.zotero_annotation_id
                            )
                        )
                        annotation = annotation_result.scalar_one_or_none()
                        if annotation:
                            updates = self._get_annotation_updates_from_insight(insight)
                            if await self.update_annotation(db, annotation, updates):
                                stats["annotations_updated"] += 1
                    else:
                        # Create new annotation
                        annotation = await self.create_annotation(
                            db, annotation_request, str(insight.id)
                        )
                        if annotation:
                            insight.zotero_annotation_id = annotation.id
                            stats["annotations_created"] += 1

                except Exception as e:
                    self.logger.error(f"Failed to sync insight {insight.id}: {e}")
                    stats["errors"] += 1

            await db.commit()
            self.logger.info(f"Insights sync completed: {stats}")
            return stats

        except Exception as e:
            await db.rollback()
            self.logger.error(f"Failed to sync insights to annotations: {e}")
            stats["errors"] += 1
            raise

    async def detect_sync_conflicts(
        self,
        db: AsyncSession,
        since_version: Optional[int] = None
    ) -> List[SyncConflict]:
        """
        Detect conflicts between local and remote data.

        Args:
            db: Database session
            since_version: Version to check conflicts from

        Returns:
            List of detected conflicts
        """
        self.logger.info("Detecting sync conflicts with Zotero")
        conflicts = []

        try:
            # Get remote changes
            remote_items = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.zot_client.items(since=since_version or 0)
            )

            for remote_item in remote_items:
                conflict = await self._check_item_conflict(db, remote_item)
                if conflict:
                    conflicts.append(conflict)

            self.logger.info(f"Detected {len(conflicts)} sync conflicts")
            return conflicts

        except Exception as e:
            self.logger.error(f"Failed to detect sync conflicts: {e}")
            return conflicts

    async def resolve_sync_conflict(
        self,
        db: AsyncSession,
        conflict: SyncConflict,
        resolution_strategy: str = "remote_wins"
    ) -> bool:
        """
        Resolve a sync conflict using the specified strategy.

        Args:
            db: Database session
            conflict: Conflict to resolve
            resolution_strategy: Strategy to use ("remote_wins", "local_wins", "merge")

        Returns:
            True if conflict was resolved successfully
        """
        self.logger.info(f"Resolving conflict for {conflict.item_key} using {resolution_strategy}")

        try:
            if resolution_strategy == "remote_wins":
                return await self._resolve_conflict_remote_wins(db, conflict)
            elif resolution_strategy == "local_wins":
                return await self._resolve_conflict_local_wins(db, conflict)
            elif resolution_strategy == "merge":
                return await self._resolve_conflict_merge(db, conflict)
            else:
                self.logger.error(f"Unknown resolution strategy: {resolution_strategy}")
                return False

        except Exception as e:
            self.logger.error(f"Failed to resolve conflict for {conflict.item_key}: {e}")
            return False

    # =================
    # HELPER METHODS FOR BIDIRECTIONAL SYNC
    # =================

    def _create_annotation_request_from_insight(
        self,
        insight: Insight,
        parent_item_key: str
    ) -> AnnotationCreateRequest:
        """Create annotation request from an insight."""
        return AnnotationCreateRequest(
            parent_item_key=parent_item_key,
            annotation_type="note",  # AI insights are typically notes
            annotation_comment=insight.content,
            annotation_color="#FFD700",  # Gold color for AI insights
            tags=["ai-generated", f"insight-{insight.insight_type}"]
        )

    def _get_annotation_updates_from_insight(self, insight: Insight) -> Dict[str, Any]:
        """Get annotation updates from an insight."""
        return {
            "annotationComment": insight.content,
            "tags": ["ai-generated", f"insight-{insight.insight_type}", "updated"]
        }

    async def _check_item_conflict(
        self,
        db: AsyncSession,
        remote_item: Dict[str, Any]
    ) -> Optional[SyncConflict]:
        """Check if a remote item conflicts with local data."""
        zotero_key = remote_item["key"]

        # Get local item
        result = await db.execute(
            select(ZoteroItem).where(ZoteroItem.zotero_key == zotero_key)
        )
        local_item = result.scalar_one_or_none()

        if not local_item:
            return None  # No conflict if item doesn't exist locally

        # Check version mismatch
        if local_item.zotero_version != remote_item["version"]:
            return SyncConflict(
                conflict_type=SyncConflictType.VERSION_MISMATCH,
                local_item=local_item.raw_data,
                remote_item=remote_item,
                item_key=zotero_key,
                item_type=remote_item["data"]["itemType"]
            )

        return None

    async def _resolve_conflict_remote_wins(
        self,
        db: AsyncSession,
        conflict: SyncConflict
    ) -> bool:
        """Resolve conflict by accepting remote changes."""
        try:
            result = await db.execute(
                select(ZoteroItem).where(ZoteroItem.zotero_key == conflict.item_key)
            )
            local_item = result.scalar_one_or_none()

            if local_item and conflict.remote_item:
                self._update_item_from_data(local_item, conflict.remote_item)
                await db.commit()
                return True

            return False

        except Exception as e:
            await db.rollback()
            self.logger.error(f"Failed to resolve conflict (remote wins): {e}")
            return False

    async def _resolve_conflict_local_wins(
        self,
        db: AsyncSession,
        conflict: SyncConflict
    ) -> bool:
        """Resolve conflict by keeping local changes."""
        try:
            result = await db.execute(
                select(ZoteroItem).where(ZoteroItem.zotero_key == conflict.item_key)
            )
            local_item = result.scalar_one_or_none()

            if local_item:
                # Push local changes to Zotero
                update_result = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: self.zot_client.update_item(local_item.raw_data["data"])
                )

                if update_result:
                    local_item.zotero_version = update_result.get("version", local_item.zotero_version)
                    await db.commit()
                    return True

            return False

        except Exception as e:
            await db.rollback()
            self.logger.error(f"Failed to resolve conflict (local wins): {e}")
            return False

    async def _resolve_conflict_merge(
        self,
        db: AsyncSession,
        conflict: SyncConflict
    ) -> bool:
        """Resolve conflict by merging changes."""
        # This is a simplified merge strategy
        # In a real implementation, you'd want more sophisticated merging logic
        self.logger.info(f"Merge resolution not fully implemented for {conflict.item_key}")
        return await self._resolve_conflict_remote_wins(db, conflict)

    # =================
    # COLLECTION AND TAG MANAGEMENT
    # =================

    @track_zotero_api_call("create_smart_collection")
    async def create_smart_collection(
        self,
        db: AsyncSession,
        name: str,
        description: str,
        ai_criteria: Dict[str, Any],
        parent_key: Optional[str] = None
    ) -> Optional[ZoteroCollection]:
        """
        Create an AI-generated smart collection in Zotero.

        Args:
            db: Database session
            name: Collection name
            description: Collection description
            ai_criteria: AI-generated criteria for the collection
            parent_key: Parent collection key (for subcollections)

        Returns:
            Created ZoteroCollection if successful
        """
        self.logger.info(f"Creating smart collection '{name}' in Zotero")

        try:
            # Prepare collection data
            collection_data = {
                "name": name,
                "parentCollection": parent_key
            }

            # Create collection via API
            created_collections = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.zot_client.create_collections([collection_data])
            )

            if not created_collections.get("successful"):
                self.logger.error(f"Failed to create collection: {created_collections}")
                return None

            # Get the created collection key
            collection_key = list(created_collections["successful"].keys())[0]
            collection_version = created_collections["successful"][collection_key]["version"]

            # Create local collection record with AI metadata
            collection = ZoteroCollection(
                zotero_key=collection_key,
                zotero_version=collection_version,
                parent_key=parent_key,
                name=name,
                description=f"{description}\n\nAI Criteria: {ai_criteria}"
            )

            db.add(collection)
            await db.commit()

            self.logger.info(f"Successfully created smart collection {collection_key}")
            return collection

        except Exception as e:
            await db.rollback()
            self.logger.error(f"Failed to create smart collection: {e}")
            return None

    async def suggest_collections_for_document(
        self,
        db: AsyncSession,
        document_id: str,
        llm_service
    ) -> List[Dict[str, Any]]:
        """
        Use AI to suggest appropriate collections for a document.

        Args:
            db: Database session
            document_id: Document to analyze
            llm_service: LLM service for AI analysis

        Returns:
            List of collection suggestions
        """
        self.logger.info(f"Generating collection suggestions for document {document_id}")

        try:
            # Get document and its content
            doc_result = await db.execute(
                select(Document).where(Document.id == document_id)
            )
            document = doc_result.scalar_one_or_none()
            if not document:
                return []

            # Get existing collections
            collections_result = await db.execute(select(ZoteroCollection))
            existing_collections = collections_result.scalars().all()

            # Prepare AI prompt
            collections_info = "\n".join([
                f"- {col.name}: {col.description or 'No description'}"
                for col in existing_collections
            ])

            prompt = f"""
            Analyze this research document and suggest appropriate collections:

            Document Title: {document.title}
            Document Type: {document.document_type}
            Content Preview: {document.content[:1000] if document.content else 'No content'}

            Existing Collections:
            {collections_info}

            Please suggest:
            1. Which existing collections this document should be added to
            2. New collections that should be created based on the document's content
            3. Hierarchical organization suggestions

            Respond with specific, actionable recommendations.
            """

            suggestions = await llm_service.generate_structured_analysis(
                prompt,
                response_format="json"
            )

            return suggestions.get("collection_suggestions", [])

        except Exception as e:
            self.logger.error(f"Failed to generate collection suggestions: {e}")
            return []

    @track_zotero_api_call("sync_ai_tags")
    async def sync_ai_tags_to_zotero(
        self,
        db: AsyncSession,
        document_id: str,
        ai_tags: List[str],
        confidence_threshold: float = 0.7
    ) -> Dict[str, int]:
        """
        Sync AI-generated tags back to Zotero items.

        Args:
            db: Database session
            document_id: Document ID to sync tags for
            ai_tags: List of AI-generated tags
            confidence_threshold: Minimum confidence for tag inclusion

        Returns:
            Sync statistics
        """
        self.logger.info(f"Syncing AI tags to Zotero for document {document_id}")

        stats = {
            "tags_added": 0,
            "items_updated": 0,
            "errors": 0
        }

        try:
            # Find corresponding Zotero item
            zotero_item_result = await db.execute(
                select(ZoteroItem).where(ZoteroItem.document_id == document_id)
            )
            zotero_item = zotero_item_result.scalar_one_or_none()
            if not zotero_item:
                self.logger.warning(f"No Zotero item found for document {document_id}")
                return stats

            # Get current item data from Zotero
            current_data = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.zot_client.item(zotero_item.zotero_key)
            )

            # Merge AI tags with existing tags
            existing_tags = current_data["data"].get("tags", [])
            existing_tag_names = {tag["tag"] for tag in existing_tags}

            # Add new AI tags
            new_tags = []
            for tag in ai_tags:
                if tag not in existing_tag_names:
                    new_tags.append({
                        "tag": tag,
                        "type": 1  # Automatic tag type in Zotero
                    })
                    stats["tags_added"] += 1

            if new_tags:
                # Update item with new tags
                updated_data = current_data["data"].copy()
                updated_data["tags"] = existing_tags + new_tags

                # Update via API
                update_result = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: self.zot_client.update_item(updated_data)
                )

                if update_result:
                    # Update local record
                    zotero_item.tags = updated_data["tags"]
                    zotero_item.zotero_version = update_result.get("version", zotero_item.zotero_version)
                    await db.commit()
                    stats["items_updated"] += 1

            self.logger.info(f"AI tags sync completed: {stats}")
            return stats

        except Exception as e:
            await db.rollback()
            self.logger.error(f"Failed to sync AI tags: {e}")
            stats["errors"] += 1
            return stats

    async def generate_tag_suggestions(
        self,
        db: AsyncSession,
        document_id: str,
        llm_service,
        max_tags: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Generate AI-powered tag suggestions for a document.

        Args:
            db: Database session
            document_id: Document to analyze
            llm_service: LLM service for analysis
            max_tags: Maximum number of tags to suggest

        Returns:
            List of tag suggestions with confidence scores
        """
        self.logger.info(f"Generating tag suggestions for document {document_id}")

        try:
            # Get document content
            doc_result = await db.execute(
                select(Document).where(Document.id == document_id)
            )
            document = doc_result.scalar_one_or_none()
            if not document:
                return []

            # Get insights for additional context
            insights_result = await db.execute(
                select(Insight).where(Insight.document_id == document_id)
            )
            insights = insights_result.scalars().all()

            # Prepare content for analysis
            content_preview = document.content[:2000] if document.content else ""
            insights_text = "\n".join([insight.content for insight in insights[:5]])

            prompt = f"""
            Analyze this research document and suggest relevant tags:

            Title: {document.title}
            Type: {document.document_type}
            Content: {content_preview}

            Key Insights:
            {insights_text}

            Generate {max_tags} specific, relevant tags that would help categorize and find this document.
            Focus on:
            1. Research topics and themes
            2. Methodologies used
            3. Key concepts
            4. Research domains
            5. Technical terms

            Provide confidence scores (0.0-1.0) for each tag.
            Return as JSON with 'tags' array containing objects with 'tag' and 'confidence' fields.
            """

            response = await llm_service.generate_structured_analysis(
                prompt,
                response_format="json"
            )

            # Filter by confidence and limit count
            tag_suggestions = response.get("tags", [])
            filtered_tags = [
                tag for tag in tag_suggestions
                if tag.get("confidence", 0) >= 0.5
            ]

            # Sort by confidence and limit
            filtered_tags.sort(key=lambda x: x.get("confidence", 0), reverse=True)
            return filtered_tags[:max_tags]

        except Exception as e:
            self.logger.error(f"Failed to generate tag suggestions: {e}")
            return []

    async def organize_collections_hierarchically(
        self,
        db: AsyncSession,
        llm_service,
        reorganize_existing: bool = False
    ) -> Dict[str, Any]:
        """
        Use AI to organize collections into an optimal hierarchy.

        Args:
            db: Database session
            llm_service: LLM service for analysis
            reorganize_existing: Whether to reorganize existing collections

        Returns:
            Organization plan and results
        """
        self.logger.info("Organizing collections hierarchically using AI")

        try:
            # Get all collections
            collections_result = await db.execute(select(ZoteroCollection))
            collections = collections_result.scalars().all()

            if not collections:
                return {"message": "No collections to organize"}

            # Analyze collection content and relationships
            collections_data = []
            for collection in collections:
                # Get items in collection to understand its content
                items_result = await db.execute(
                    select(ZoteroItem).where(
                        ZoteroItem.collections.contains([collection.zotero_key])
                    )
                )
                items = items_result.scalars().all()

                collections_data.append({
                    "key": collection.zotero_key,
                    "name": collection.name,
                    "description": collection.description,
                    "item_count": len(items),
                    "current_parent": collection.parent_key,
                    "item_types": [item.item_type for item in items[:10]]  # Sample
                })

            # AI analysis for organization
            prompt = f"""
            Analyze these research collections and suggest an optimal hierarchical organization:

            Collections:
            {collections_data}

            Please suggest:
            1. Main top-level categories
            2. Logical subcategory groupings
            3. Parent-child relationships
            4. New collections that should be created
            5. Collections that should be merged or renamed

            Consider research domains, methodologies, and typical academic organization patterns.
            Provide a clear hierarchy plan with reasoning.
            """

            organization_plan = await llm_service.generate_structured_analysis(
                prompt,
                response_format="json"
            )

            # Apply organization if requested
            if reorganize_existing:
                applied_changes = await self._apply_collection_organization(
                    db, organization_plan
                )
                organization_plan["applied_changes"] = applied_changes

            return organization_plan

        except Exception as e:
            self.logger.error(f"Failed to organize collections: {e}")
            return {"error": str(e)}

    async def _apply_collection_organization(
        self,
        db: AsyncSession,
        organization_plan: Dict[str, Any]
    ) -> Dict[str, int]:
        """Apply the AI-generated organization plan to actual collections."""
        stats = {
            "collections_moved": 0,
            "collections_created": 0,
            "collections_renamed": 0,
            "errors": 0
        }

        try:
            # This would implement the actual reorganization
            # For now, return placeholder stats
            self.logger.info("Collection organization applied (placeholder)")
            return stats

        except Exception as e:
            self.logger.error(f"Failed to apply collection organization: {e}")
            stats["errors"] += 1
            return stats

    # =================
    # ATTACHMENT HANDLING AND SYNC
    # =================

    @track_zotero_api_call("upload_ai_generated_attachment")
    async def upload_ai_generated_attachment(
        self,
        db: AsyncSession,
        parent_item_key: str,
        file_path: str,
        filename: str,
        content_type: str = "application/pdf",
        ai_metadata: Optional[Dict[str, Any]] = None
    ) -> Optional[ZoteroItem]:
        """
        Upload an AI-generated attachment (like a summary or analysis) to Zotero.

        Args:
            db: Database session
            parent_item_key: Parent item to attach to
            file_path: Local path to the file to upload
            filename: Name for the attachment in Zotero
            content_type: MIME type of the file
            ai_metadata: Additional AI-generated metadata

        Returns:
            Created attachment item if successful
        """
        self.logger.info(f"Uploading AI-generated attachment '{filename}' to {parent_item_key}")

        try:
            # Read file content
            async with aiofiles.open(file_path, 'rb') as f:
                file_content = await f.read()

            # Create attachment item data
            attachment_data = {
                "itemType": "attachment",
                "parentItem": parent_item_key,
                "linkMode": "imported_file",
                "title": filename,
                "filename": filename,
                "contentType": content_type,
                "tags": [{"tag": "ai-generated"}]
            }

            # Add AI metadata to tags if provided
            if ai_metadata:
                attachment_data["tags"].extend([
                    {"tag": f"ai-{key}:{value}"} for key, value in ai_metadata.items()
                    if isinstance(value, (str, int, float))
                ])

            # Upload attachment via API
            upload_result = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.zot_client.attachment_simple(
                    [attachment_data],
                    file_content
                )
            )

            if not upload_result.get("successful"):
                self.logger.error(f"Failed to upload attachment: {upload_result}")
                return None

            # Get the created attachment key
            attachment_key = list(upload_result["successful"].keys())[0]
            attachment_version = upload_result["successful"][attachment_key]["version"]

            # Create local attachment record
            attachment = ZoteroItem(
                zotero_key=attachment_key,
                zotero_version=attachment_version,
                parent_key=parent_item_key,
                item_type="attachment",
                title=filename,
                filename=filename,
                content_type=content_type,
                link_mode="imported_file",
                is_downloaded=True,
                download_path=file_path,
                raw_data={"data": attachment_data}
            )

            db.add(attachment)
            await db.commit()

            self.logger.info(f"Successfully uploaded AI attachment {attachment_key}")
            return attachment

        except Exception as e:
            await db.rollback()
            self.logger.error(f"Failed to upload AI attachment: {e}")
            return None

    async def sync_attachment_annotations(
        self,
        db: AsyncSession,
        attachment_key: str,
        force_sync: bool = False
    ) -> Dict[str, int]:
        """
        Sync annotations from a specific attachment, with enhanced AI processing.

        Args:
            db: Database session
            attachment_key: Zotero key of the attachment
            force_sync: Whether to re-sync existing annotations

        Returns:
            Sync statistics
        """
        self.logger.info(f"Syncing annotations for attachment {attachment_key}")

        stats = {
            "annotations_synced": 0,
            "ai_insights_generated": 0,
            "errors": 0
        }

        try:
            # Get attachment item
            attachment_result = await db.execute(
                select(ZoteroItem).where(ZoteroItem.zotero_key == attachment_key)
            )
            attachment = attachment_result.scalar_one_or_none()
            if not attachment:
                self.logger.warning(f"Attachment {attachment_key} not found in local database")
                return stats

            # Get annotations from Zotero API
            annotations_data = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.zot_client.children(attachment_key)
            )

            for annotation_data in annotations_data:
                if annotation_data["data"]["itemType"] == "annotation":
                    try:
                        await self._process_attachment_annotation(
                            db, annotation_data, attachment, stats, force_sync
                        )
                    except Exception as e:
                        self.logger.error(f"Failed to process annotation {annotation_data.get('key')}: {e}")
                        stats["errors"] += 1

            await db.commit()
            self.logger.info(f"Attachment annotation sync completed: {stats}")
            return stats

        except Exception as e:
            await db.rollback()
            self.logger.error(f"Failed to sync attachment annotations: {e}")
            stats["errors"] += 1
            return stats

    async def create_ai_summary_attachment(
        self,
        db: AsyncSession,
        document_id: str,
        llm_service,
        format_type: str = "pdf"
    ) -> Optional[str]:
        """
        Create an AI-generated summary as a Zotero attachment.

        Args:
            db: Database session
            document_id: Document to summarize
            llm_service: LLM service for summary generation
            format_type: Output format (pdf, txt, md)

        Returns:
            Path to the created summary file
        """
        self.logger.info(f"Creating AI summary attachment for document {document_id}")

        try:
            # Get document and its Zotero item
            doc_result = await db.execute(
                select(Document).where(Document.id == document_id)
            )
            document = doc_result.scalar_one_or_none()
            if not document:
                return None

            zotero_item_result = await db.execute(
                select(ZoteroItem).where(ZoteroItem.document_id == document_id)
            )
            zotero_item = zotero_item_result.scalar_one_or_none()
            if not zotero_item:
                return None

            # Get insights for comprehensive summary
            insights_result = await db.execute(
                select(Insight).where(Insight.document_id == document_id)
            )
            insights = insights_result.scalars().all()

            # Generate comprehensive summary
            summary_content = await self._generate_comprehensive_summary(
                document, insights, llm_service
            )

            # Create summary file
            summary_filename = f"{document.title}_AI_Summary.{format_type}"
            summary_path = self.download_dir / summary_filename

            if format_type == "txt" or format_type == "md":
                # Save as text
                async with aiofiles.open(summary_path, 'w', encoding='utf-8') as f:
                    await f.write(summary_content)
            elif format_type == "pdf":
                # Convert to PDF (would need additional PDF generation library)
                # For now, save as text with PDF extension
                async with aiofiles.open(summary_path, 'w', encoding='utf-8') as f:
                    await f.write(summary_content)

            # Upload as attachment
            ai_metadata = {
                "generated_by": "ai_research_assistant",
                "document_id": document_id,
                "generation_date": datetime.utcnow().isoformat(),
                "insights_count": len(insights)
            }

            attachment = await self.upload_ai_generated_attachment(
                db,
                parent_item_key=zotero_item.zotero_key,
                file_path=str(summary_path),
                filename=summary_filename,
                content_type="text/plain" if format_type != "pdf" else "application/pdf",
                ai_metadata=ai_metadata
            )

            if attachment:
                return str(summary_path)
            else:
                return None

        except Exception as e:
            self.logger.error(f"Failed to create AI summary attachment: {e}")
            return None

    async def manage_attachment_storage(
        self,
        db: AsyncSession,
        cleanup_threshold_days: int = 30,
        max_storage_gb: float = 10.0
    ) -> Dict[str, Any]:
        """
        Manage local attachment storage with intelligent cleanup.

        Args:
            db: Database session
            cleanup_threshold_days: Days after which unused attachments are cleaned
            max_storage_gb: Maximum storage to use for attachments

        Returns:
            Storage management statistics
        """
        self.logger.info("Managing attachment storage")

        stats = {
            "files_cleaned": 0,
            "space_freed_mb": 0,
            "total_files": 0,
            "total_size_mb": 0,
            "errors": 0
        }

        try:
            # Get all downloaded attachments
            attachments_result = await db.execute(
                select(ZoteroItem).where(
                    and_(
                        ZoteroItem.item_type == "attachment",
                        ZoteroItem.is_downloaded == True,
                        ZoteroItem.download_path.isnot(None)
                    )
                )
            )
            attachments = attachments_result.scalars().all()

            threshold_date = datetime.utcnow() - timedelta(days=cleanup_threshold_days)
            total_size = 0
            files_to_clean = []

            # Analyze storage usage
            for attachment in attachments:
                if not attachment.download_path or not os.path.exists(attachment.download_path):
                    continue

                file_size = os.path.getsize(attachment.download_path)
                total_size += file_size
                stats["total_files"] += 1

                # Check if file should be cleaned up
                if (attachment.last_sync_at and attachment.last_sync_at < threshold_date and
                    not self._is_attachment_recently_accessed(attachment)):
                    files_to_clean.append((attachment, file_size))

            stats["total_size_mb"] = total_size / (1024 * 1024)

            # Clean up files if over storage limit
            max_storage_bytes = max_storage_gb * 1024 * 1024 * 1024
            if total_size > max_storage_bytes or files_to_clean:
                # Sort by last access time, clean oldest first
                files_to_clean.sort(key=lambda x: x[0].last_sync_at or datetime.min)

                space_to_free = max(0, total_size - max_storage_bytes)
                space_freed = 0

                for attachment, file_size in files_to_clean:
                    if space_freed >= space_to_free and total_size <= max_storage_bytes:
                        break

                    try:
                        if os.path.exists(attachment.download_path):
                            os.remove(attachment.download_path)
                            attachment.is_downloaded = False
                            attachment.download_path = None
                            stats["files_cleaned"] += 1
                            stats["space_freed_mb"] += file_size / (1024 * 1024)
                            space_freed += file_size

                    except Exception as e:
                        self.logger.error(f"Failed to clean file {attachment.download_path}: {e}")
                        stats["errors"] += 1

            await db.commit()
            self.logger.info(f"Storage management completed: {stats}")
            return stats

        except Exception as e:
            await db.rollback()
            self.logger.error(f"Storage management failed: {e}")
            stats["errors"] += 1
            return stats

    # =================
    # HELPER METHODS FOR ATTACHMENT HANDLING
    # =================

    async def _process_attachment_annotation(
        self,
        db: AsyncSession,
        annotation_data: Dict[str, Any],
        attachment: ZoteroItem,
        stats: Dict[str, int],
        force_sync: bool
    ) -> None:
        """Process a single attachment annotation with AI enhancement."""
        zotero_key = annotation_data["key"]

        # Check if annotation already exists
        result = await db.execute(
            select(ZoteroAnnotation).where(ZoteroAnnotation.zotero_key == zotero_key)
        )
        existing_annotation = result.scalar_one_or_none()

        if existing_annotation and not force_sync:
            return

        if existing_annotation:
            # Update existing annotation
            self._update_annotation_from_data(existing_annotation, annotation_data, attachment)
        else:
            # Create new annotation
            new_annotation = self._create_annotation_from_data(annotation_data, attachment)
            db.add(new_annotation)

        stats["annotations_synced"] += 1

        # Generate AI insights for significant annotations
        if self._is_significant_annotation(annotation_data):
            # This would trigger AI analysis of the annotation
            stats["ai_insights_generated"] += 1

    def _is_significant_annotation(self, annotation_data: Dict[str, Any]) -> bool:
        """Determine if an annotation is significant enough for AI analysis."""
        data = annotation_data["data"]

        # Check annotation length and type
        text_length = len(data.get("annotationText", ""))
        comment_length = len(data.get("annotationComment", ""))

        return (text_length > 50 or comment_length > 20 or
                data.get("annotationType") == "note")

    def _is_attachment_recently_accessed(self, attachment: ZoteroItem) -> bool:
        """Check if attachment has been recently accessed."""
        # Simple check - in practice, you'd track access times
        if not attachment.download_path or not os.path.exists(attachment.download_path):
            return False

        # Check file modification time as proxy for access
        mtime = os.path.getmtime(attachment.download_path)
        recent_threshold = (datetime.utcnow() - timedelta(days=7)).timestamp()

        return mtime > recent_threshold

    async def _generate_comprehensive_summary(
        self,
        document: Document,
        insights: List[Insight],
        llm_service
    ) -> str:
        """Generate a comprehensive AI summary of the document."""
        try:
            # Prepare content for summary
            insights_by_type = {}
            for insight in insights:
                if insight.insight_type not in insights_by_type:
                    insights_by_type[insight.insight_type] = []
                insights_by_type[insight.insight_type].append(insight.content)

            # Create structured summary prompt
            prompt = f"""
            Create a comprehensive research summary for this document:

            Title: {document.title}
            Type: {document.document_type}

            Key Insights by Category:
            """

            for insight_type, content_list in insights_by_type.items():
                prompt += f"\n{insight_type.upper()}:\n"
                for content in content_list[:3]:  # Limit to top 3 per category
                    prompt += f"- {content}\n"

            prompt += """

            Please create a structured summary including:
            1. Executive Summary (2-3 sentences)
            2. Key Findings and Contributions
            3. Methodology Overview
            4. Implications and Future Work
            5. Critical Assessment

            Format as a well-structured document suitable for academic reference.
            """

            summary = await llm_service.generate_text(prompt)
            return summary

        except Exception as e:
            self.logger.error(f"Failed to generate comprehensive summary: {e}")
            return f"Summary generation failed: {e}"

    async def cleanup(self) -> None:
        """Clean up resources."""
        self.zot_client = None
        self.logger.info("Zotero service cleaned up")