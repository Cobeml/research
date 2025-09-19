"""
Insight generation and management endpoints for the Local AI Research Assistant.
"""

from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, and_, desc

from src.models.database import get_db
from src.models.insight import Insight, ResearchConnection, InsightType, ConfidenceLevel
from src.models.schemas.insight import (
    InsightResponse, InsightCreate, InsightUpdate,
    ResearchConnectionResponse, ResearchConnectionCreate,
    InsightAnalysisRequest, InsightAnalysisResponse
)
from src.core.logging import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.get("/", response_model=List[InsightResponse])
async def list_insights(
    document_id: Optional[UUID] = Query(None),
    insight_type: Optional[InsightType] = Query(None),
    confidence_level: Optional[ConfidenceLevel] = Query(None),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    db: AsyncSession = Depends(get_db)
):
    """
    List insights with optional filtering.

    Args:
        document_id: Filter by document ID
        insight_type: Filter by insight type
        confidence_level: Filter by confidence level
        skip: Number of insights to skip
        limit: Maximum number of insights to return
        db: Database session

    Returns:
        List of insights matching the criteria
    """
    logger.info(f"Listing insights: document_id={document_id}, type={insight_type}")

    try:
        # Build query
        query = select(Insight)

        # Apply filters
        conditions = []
        if document_id:
            conditions.append(Insight.document_id == document_id)
        if insight_type:
            conditions.append(Insight.insight_type == insight_type)
        if confidence_level:
            conditions.append(Insight.confidence_level == confidence_level)

        if conditions:
            query = query.where(and_(*conditions))

        # Apply ordering and pagination
        query = query.order_by(desc(Insight.created_at)).offset(skip).limit(limit)

        # Execute query
        result = await db.execute(query)
        insights = result.scalars().all()

        return [InsightResponse.from_orm(insight) for insight in insights]

    except Exception as e:
        logger.error(f"Failed to list insights: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve insights"
        )


@router.post("/", response_model=InsightResponse, status_code=status.HTTP_201_CREATED)
async def create_insight(
    insight: InsightCreate,
    db: AsyncSession = Depends(get_db)
):
    """
    Create a new insight.

    Args:
        insight: Insight data
        db: Database session

    Returns:
        Created insight
    """
    logger.info(f"Creating insight for document: {insight.document_id}")

    try:
        # Create insight instance
        db_insight = Insight(**insight.dict())
        db.add(db_insight)
        await db.commit()
        await db.refresh(db_insight)

        logger.info(f"Created insight with ID: {db_insight.id}")
        return InsightResponse.from_orm(db_insight)

    except Exception as e:
        logger.error(f"Failed to create insight: {e}")
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create insight"
        )


@router.get("/{insight_id}", response_model=InsightResponse)
async def get_insight(
    insight_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """
    Get a specific insight by ID.

    Args:
        insight_id: Insight UUID
        db: Database session

    Returns:
        Insight data
    """
    logger.info(f"Getting insight: {insight_id}")

    try:
        result = await db.execute(
            select(Insight).where(Insight.id == insight_id)
        )
        insight = result.scalar_one_or_none()

        if not insight:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Insight not found"
            )

        return InsightResponse.from_orm(insight)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get insight {insight_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve insight"
        )


@router.put("/{insight_id}", response_model=InsightResponse)
async def update_insight(
    insight_id: UUID,
    insight_update: InsightUpdate,
    db: AsyncSession = Depends(get_db)
):
    """
    Update an insight.

    Args:
        insight_id: Insight UUID
        insight_update: Updated insight data
        db: Database session

    Returns:
        Updated insight
    """
    logger.info(f"Updating insight: {insight_id}")

    try:
        result = await db.execute(
            select(Insight).where(Insight.id == insight_id)
        )
        insight = result.scalar_one_or_none()

        if not insight:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Insight not found"
            )

        # Update fields
        update_data = insight_update.dict(exclude_unset=True)
        for field, value in update_data.items():
            setattr(insight, field, value)

        await db.commit()
        await db.refresh(insight)

        logger.info(f"Updated insight: {insight_id}")
        return InsightResponse.from_orm(insight)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to update insight {insight_id}: {e}")
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update insight"
        )


@router.delete("/{insight_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_insight(
    insight_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """
    Delete an insight.

    Args:
        insight_id: Insight UUID
        db: Database session
    """
    logger.info(f"Deleting insight: {insight_id}")

    try:
        result = await db.execute(
            select(Insight).where(Insight.id == insight_id)
        )
        insight = result.scalar_one_or_none()

        if not insight:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Insight not found"
            )

        await db.delete(insight)
        await db.commit()

        logger.info(f"Deleted insight: {insight_id}")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete insight {insight_id}: {e}")
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete insight"
        )


@router.post("/analyze", response_model=InsightAnalysisResponse)
async def analyze_document(
    analysis_request: InsightAnalysisRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Generate insights for a document using AI analysis.

    Args:
        analysis_request: Analysis parameters
        db: Database session

    Returns:
        Generated insights and analysis results
    """
    logger.info(f"Analyzing document: {analysis_request.document_id}")

    try:
        # TODO: Implement AI-powered insight generation
        # This is a placeholder implementation

        # For now, return empty analysis
        analysis_result = InsightAnalysisResponse(
            document_id=analysis_request.document_id,
            insights=[],
            processing_time=0.0,
            model_name="placeholder",
            confidence_scores={}
        )

        logger.info(f"Analysis completed for document: {analysis_request.document_id}")
        return analysis_result

    except Exception as e:
        logger.error(f"Analysis failed for document {analysis_request.document_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document analysis failed"
        )


@router.get("/connections/", response_model=List[ResearchConnectionResponse])
async def list_research_connections(
    source_insight_id: Optional[UUID] = Query(None),
    target_insight_id: Optional[UUID] = Query(None),
    connection_type: Optional[str] = Query(None),
    min_strength: float = Query(0.0, ge=0.0, le=1.0),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    db: AsyncSession = Depends(get_db)
):
    """
    List research connections between insights.

    Args:
        source_insight_id: Filter by source insight
        target_insight_id: Filter by target insight
        connection_type: Filter by connection type
        min_strength: Minimum relationship strength
        skip: Number of connections to skip
        limit: Maximum number of connections to return
        db: Database session

    Returns:
        List of research connections
    """
    logger.info("Listing research connections")

    try:
        # Build query
        query = select(ResearchConnection)

        # Apply filters
        conditions = []
        if source_insight_id:
            conditions.append(ResearchConnection.source_insight_id == source_insight_id)
        if target_insight_id:
            conditions.append(ResearchConnection.target_insight_id == target_insight_id)
        if connection_type:
            conditions.append(ResearchConnection.connection_type == connection_type)

        conditions.append(ResearchConnection.relationship_strength >= min_strength)

        if conditions:
            query = query.where(and_(*conditions))

        # Apply ordering and pagination
        query = query.order_by(desc(ResearchConnection.relationship_strength)).offset(skip).limit(limit)

        # Execute query
        result = await db.execute(query)
        connections = result.scalars().all()

        return [ResearchConnectionResponse.from_orm(conn) for conn in connections]

    except Exception as e:
        logger.error(f"Failed to list research connections: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve research connections"
        )


@router.post("/connections/", response_model=ResearchConnectionResponse, status_code=status.HTTP_201_CREATED)
async def create_research_connection(
    connection: ResearchConnectionCreate,
    db: AsyncSession = Depends(get_db)
):
    """
    Create a new research connection.

    Args:
        connection: Research connection data
        db: Database session

    Returns:
        Created research connection
    """
    logger.info("Creating research connection")

    try:
        # Create connection instance
        db_connection = ResearchConnection(**connection.dict())
        db.add(db_connection)
        await db.commit()
        await db.refresh(db_connection)

        logger.info(f"Created research connection with ID: {db_connection.id}")
        return ResearchConnectionResponse.from_orm(db_connection)

    except Exception as e:
        logger.error(f"Failed to create research connection: {e}")
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create research connection"
        )


@router.post("/discover-connections/{document_id}")
async def discover_connections(
    document_id: UUID,
    connection_types: Optional[List[str]] = Query(None),
    min_confidence: float = Query(0.5, ge=0.0, le=1.0),
    db: AsyncSession = Depends(get_db)
):
    """
    Automatically discover research connections for a document.

    Args:
        document_id: Document ID to analyze
        connection_types: Types of connections to discover
        min_confidence: Minimum confidence threshold
        db: Database session

    Returns:
        Discovered connections
    """
    logger.info(f"Discovering connections for document: {document_id}")

    try:
        # TODO: Implement AI-powered connection discovery
        # This is a placeholder implementation

        discovered_connections = {
            "document_id": document_id,
            "connections": [],
            "total_discovered": 0,
            "processing_time": 0.0
        }

        return discovered_connections

    except Exception as e:
        logger.error(f"Connection discovery failed for document {document_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Connection discovery failed"
        )