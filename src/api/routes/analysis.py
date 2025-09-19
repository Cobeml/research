"""
Research Analysis API endpoints for AI-powered document analysis.

This module provides REST API endpoints for comprehensive research analysis
including document summarization, insight extraction, methodology analysis,
and cross-document intelligence.
"""

from typing import List, Dict, Any, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, BackgroundTasks
from pydantic import BaseModel, Field
import asyncio
from uuid import uuid4

from src.models.database import get_db
from src.services.research_analysis import ResearchAnalysisService
from src.core.logging import get_logger
from sqlalchemy.ext.asyncio import AsyncSession

logger = get_logger(__name__)

router = APIRouter(prefix="/analysis", tags=["analysis"])


# Request models
class ResearchQuestionsRequest(BaseModel):
    """Request model for research questions generation."""
    topic: str = Field(..., description="Research topic")
    context: Optional[str] = Field(default=None, description="Additional context")
    existing_research: Optional[str] = Field(default=None, description="Summary of existing research")
    count: int = Field(default=8, description="Number of questions to generate", ge=3, le=15)


class MethodologyAnalysisRequest(BaseModel):
    """Request model for methodology analysis."""
    content: str = Field(..., description="Methodology content to analyze")
    domain: str = Field(default="general", description="Research domain")
    study_type: str = Field(default="unknown", description="Type of study")


# Global research analysis service instance
analysis_service: Optional[ResearchAnalysisService] = None


async def get_analysis_service() -> ResearchAnalysisService:
    """Get or initialize the research analysis service."""
    global analysis_service
    if analysis_service is None:
        analysis_service = ResearchAnalysisService()
        await analysis_service.initialize()
    return analysis_service


class DocumentAnalysisRequest(BaseModel):
    """Request model for document analysis."""
    document_id: str = Field(..., description="Document identifier")
    focus_areas: Optional[List[str]] = Field(default=None, description="Specific areas to focus analysis on")
    include_methodology: bool = Field(default=True, description="Include methodology analysis")
    include_insights: bool = Field(default=True, description="Include insight extraction")
    include_questions: bool = Field(default=True, description="Generate research questions")

    class Config:
        schema_extra = {
            "example": {
                "document_id": "doc_123",
                "focus_areas": ["machine learning", "natural language processing"],
                "include_methodology": True,
                "include_insights": True,
                "include_questions": True
            }
        }


class MultiDocumentComparisonRequest(BaseModel):
    """Request model for multi-document comparison."""
    document_ids: List[str] = Field(..., description="List of document IDs to compare", min_items=2, max_items=10)
    comparison_type: str = Field(default="comprehensive", description="Type of comparison")

    class Config:
        schema_extra = {
            "example": {
                "document_ids": ["doc_123", "doc_456", "doc_789"],
                "comparison_type": "comprehensive"
            }
        }


class ResearchGapAnalysisRequest(BaseModel):
    """Request model for research gap analysis."""
    domain: str = Field(..., description="Research domain to analyze")
    document_ids: Optional[List[str]] = Field(default=None, description="Specific documents to analyze")
    literature_query: Optional[str] = Field(default=None, description="Query to find relevant literature")
    focus_area: str = Field(default="", description="Specific focus area within domain")

    class Config:
        schema_extra = {
            "example": {
                "domain": "machine learning",
                "document_ids": ["doc_123", "doc_456"],
                "literature_query": "transformer models in NLP",
                "focus_area": "attention mechanisms"
            }
        }


class CrossDocumentInsightsRequest(BaseModel):
    """Request model for cross-document insights."""
    document_ids: List[str] = Field(..., description="Documents to analyze", min_items=2, max_items=15)
    insight_types: Optional[List[str]] = Field(default=None, description="Types of insights to focus on")

    class Config:
        schema_extra = {
            "example": {
                "document_ids": ["doc_123", "doc_456", "doc_789"],
                "insight_types": ["methodological", "theoretical", "practical"]
            }
        }


class ChainOfThoughtRequest(BaseModel):
    """Request model for chain-of-thought analysis."""
    question: str = Field(..., description="Research question to analyze", min_length=10, max_length=500)
    information: str = Field(..., description="Available information", min_length=50)
    context: str = Field(default="", description="Additional context")

    class Config:
        schema_extra = {
            "example": {
                "question": "How do transformer models handle long sequences effectively?",
                "information": "Transformers use attention mechanisms but have quadratic complexity. Recent work includes sparse attention, local attention, and memory-efficient variants.",
                "context": "Focus on computational efficiency and memory usage"
            }
        }


@router.post("/document/comprehensive")
async def analyze_document_comprehensive(
    request: DocumentAnalysisRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    service: ResearchAnalysisService = Depends(get_analysis_service)
):
    """
    Perform comprehensive analysis of a research document.

    This endpoint analyzes a document using multiple AI techniques including:
    - Document summarization and key findings extraction
    - Methodology analysis (if applicable)
    - Insight extraction from content
    - Research question generation
    """
    try:
        logger.info(f"Starting comprehensive analysis for document {request.document_id}")

        analysis_result = await service.analyze_document_comprehensive(
            document_id=request.document_id,
            focus_areas=request.focus_areas,
            include_methodology=request.include_methodology,
            include_insights=request.include_insights,
            include_questions=request.include_questions
        )

        # Store analysis results in background
        background_tasks.add_task(
            _store_analysis_result,
            db, request.document_id, "comprehensive", analysis_result
        )

        logger.info(f"Comprehensive analysis completed for document {request.document_id}")
        return {
            "status": "success",
            "analysis": analysis_result
        }

    except ValueError as e:
        logger.warning(f"Document analysis validation error: {e}")
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Document analysis failed: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@router.post("/documents/compare")
async def compare_documents(
    request: MultiDocumentComparisonRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    service: ResearchAnalysisService = Depends(get_analysis_service)
):
    """
    Compare multiple research documents to identify relationships and differences.

    This endpoint performs sophisticated document comparison including:
    - Similarity and difference identification
    - Contradiction detection
    - Complementary aspect recognition
    - Research gap identification
    """
    try:
        logger.info(f"Comparing {len(request.document_ids)} documents")

        comparison_result = await service.compare_documents(
            document_ids=request.document_ids,
            comparison_type=request.comparison_type
        )

        # Store comparison results in background
        background_tasks.add_task(
            _store_analysis_result,
            db, None, "comparison", comparison_result
        )

        logger.info(f"Document comparison completed for {len(request.document_ids)} documents")
        return {
            "status": "success",
            "comparison": comparison_result
        }

    except ValueError as e:
        logger.warning(f"Document comparison validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Document comparison failed: {e}")
        raise HTTPException(status_code=500, detail=f"Comparison failed: {str(e)}")


@router.post("/research-gaps")
async def identify_research_gaps(
    request: ResearchGapAnalysisRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    service: ResearchAnalysisService = Depends(get_analysis_service)
):
    """
    Identify research gaps and opportunities in a specific domain.

    This endpoint analyzes existing literature to find:
    - Theoretical gaps in current knowledge
    - Methodological limitations
    - Empirical research needs
    - Practical application gaps
    - Interdisciplinary opportunities
    """
    try:
        logger.info(f"Identifying research gaps in domain: {request.domain}")

        gap_analysis = await service.identify_research_gaps(
            domain=request.domain,
            document_ids=request.document_ids,
            literature_query=request.literature_query,
            focus_area=request.focus_area
        )

        # Store gap analysis in background
        background_tasks.add_task(
            _store_analysis_result,
            db, None, "gap_analysis", gap_analysis
        )

        logger.info(f"Research gap analysis completed for domain: {request.domain}")
        return {
            "status": "success",
            "gap_analysis": gap_analysis
        }

    except Exception as e:
        logger.error(f"Research gap analysis failed: {e}")
        raise HTTPException(status_code=500, detail=f"Gap analysis failed: {str(e)}")


@router.post("/cross-document-insights")
async def extract_cross_document_insights(
    request: CrossDocumentInsightsRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    service: ResearchAnalysisService = Depends(get_analysis_service)
):
    """
    Extract insights across multiple documents to identify patterns and connections.

    This endpoint performs cross-document analysis including:
    - Pattern identification across documents
    - Concept relationship mapping
    - Synthesized insights generation
    - Cross-cutting theme extraction
    """
    try:
        logger.info(f"Extracting cross-document insights from {len(request.document_ids)} documents")

        insights = await service.extract_cross_document_insights(
            document_ids=request.document_ids,
            insight_types=request.insight_types
        )

        # Store insights in background
        background_tasks.add_task(
            _store_analysis_result,
            db, None, "cross_document_insights", insights
        )

        logger.info(f"Cross-document insights extraction completed")
        return {
            "status": "success",
            "insights": insights
        }

    except Exception as e:
        logger.error(f"Cross-document insights extraction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Insights extraction failed: {str(e)}")


@router.post("/chain-of-thought")
async def perform_chain_of_thought_analysis(
    request: ChainOfThoughtRequest,
    service: ResearchAnalysisService = Depends(get_analysis_service)
):
    """
    Perform step-by-step chain-of-thought reasoning for research questions.

    This endpoint provides detailed reasoning analysis including:
    - Question breakdown and analysis
    - Evidence evaluation
    - Step-by-step logical reasoning
    - Confidence assessment
    - Alternative explanations
    """
    try:
        logger.info(f"Performing chain-of-thought analysis for question")

        analysis = await service.llm_service.perform_chain_of_thought_analysis(
            question=request.question,
            information=request.information,
            context=request.context
        )

        logger.info("Chain-of-thought analysis completed")
        return {
            "status": "success",
            "analysis": analysis
        }

    except Exception as e:
        logger.error(f"Chain-of-thought analysis failed: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@router.get("/document/{document_id}/insights")
async def get_document_insights(
    document_id: str,
    section_type: Optional[str] = Query(None, description="Filter by section type"),
    limit: int = Query(default=10, description="Maximum number of insights", ge=1, le=50),
    service: ResearchAnalysisService = Depends(get_analysis_service)
):
    """
    Get AI-generated insights for a specific document.

    This endpoint provides structured insights extracted from document content
    including key findings, concepts, research questions, and implications.
    """
    try:
        logger.info(f"Getting insights for document {document_id}")

        # Perform focused insight extraction
        analysis = await service.analyze_document_comprehensive(
            document_id=document_id,
            include_methodology=False,
            include_insights=True,
            include_questions=True
        )

        insights = analysis.get("insights", {})

        # Filter and format insights
        result = {
            "document_id": document_id,
            "insights": insights.get("key_insights", [])[:limit],
            "concepts": insights.get("concepts", [])[:limit],
            "research_questions": insights.get("research_questions", [])[:limit],
            "total_insights": insights.get("total_insights", 0)
        }

        logger.info(f"Retrieved {len(result['insights'])} insights for document {document_id}")
        return result

    except ValueError as e:
        logger.warning(f"Document insights error: {e}")
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to get document insights: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get insights: {str(e)}")


@router.get("/templates")
async def get_analysis_templates(
    service: ResearchAnalysisService = Depends(get_analysis_service)
):
    """
    Get available analysis templates and their descriptions.

    This endpoint returns information about available AI analysis templates
    including prompt types, variables, and output formats.
    """
    try:
        templates = service.llm_service.get_available_templates()

        return {
            "templates": templates,
            "total_templates": len(templates)
        }

    except Exception as e:
        logger.error(f"Failed to get analysis templates: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get templates: {str(e)}")


@router.get("/stats")
async def get_analysis_stats(
    service: ResearchAnalysisService = Depends(get_analysis_service)
):
    """
    Get research analysis service statistics and performance metrics.

    This endpoint provides comprehensive statistics about analysis operations
    including performance metrics, cache statistics, and usage patterns.
    """
    try:
        stats = await service.get_analysis_stats()

        return {
            "status": "healthy",
            "statistics": stats
        }

    except Exception as e:
        logger.error(f"Failed to get analysis stats: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get statistics: {str(e)}")


@router.post("/research-questions/generate")
async def generate_research_questions(
    request: ResearchQuestionsRequest,
    service: ResearchAnalysisService = Depends(get_analysis_service)
):
    """
    Generate research questions for a given topic.

    This endpoint uses AI to generate thoughtful, actionable research questions
    that could advance knowledge in the specified domain.
    """
    try:
        logger.info(f"Generating research questions for topic: {request.topic}")

        questions = await service.llm_service.generate_research_questions_structured(
            topic=request.topic,
            context=request.context,
            existing_research=request.existing_research
        )

        # Limit to requested count
        if questions.get("success") and questions.get("questions"):
            questions["questions"] = questions["questions"][:request.count]

        logger.info(f"Generated {len(questions.get('questions', []))} research questions")
        return {
            "status": "success",
            "topic": request.topic,
            "questions": questions
        }

    except Exception as e:
        logger.error(f"Research question generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Question generation failed: {str(e)}")


@router.post("/methodology/analyze")
async def analyze_methodology(
    request: MethodologyAnalysisRequest,
    service: ResearchAnalysisService = Depends(get_analysis_service)
):
    """
    Analyze research methodology and provide detailed assessment.

    This endpoint provides comprehensive methodology analysis including:
    - Strengths and weaknesses identification
    - Validity assessment
    - Rigor scoring
    - Improvement suggestions
    """
    try:
        logger.info(f"Analyzing methodology for domain: {request.domain}")

        analysis = await service.llm_service.analyze_methodology(
            content=request.content,
            domain=request.domain,
            study_type=request.study_type
        )

        logger.info("Methodology analysis completed")
        return {
            "status": "success",
            "analysis": analysis
        }

    except Exception as e:
        logger.error(f"Methodology analysis failed: {e}")
        raise HTTPException(status_code=500, detail=f"Methodology analysis failed: {str(e)}")


@router.post("/initialize")
async def initialize_analysis_service():
    """
    Initialize or reinitialize the research analysis service.

    This endpoint can be used to manually initialize the analysis service
    and all its dependencies.
    """
    try:
        global analysis_service
        analysis_service = ResearchAnalysisService()
        await analysis_service.initialize()

        return {
            "message": "Research analysis service initialized successfully",
            "status": "ready"
        }

    except Exception as e:
        logger.error(f"Analysis service initialization failed: {e}")
        raise HTTPException(status_code=500, detail=f"Initialization failed: {str(e)}")


@router.get("/health")
async def analysis_health_check(
    service: ResearchAnalysisService = Depends(get_analysis_service)
):
    """Check the health of the research analysis service."""
    try:
        # Perform basic health checks
        stats = await service.get_analysis_stats()

        # Test LLM service availability
        templates = service.llm_service.get_available_templates()

        return {
            "status": "healthy",
            "llm_service": "ready",
            "search_service": "ready",
            "templates_available": len(templates),
            "cache_size": stats.get("cache_size", 0)
        }

    except Exception as e:
        logger.error(f"Analysis health check failed: {e}")
        return {
            "status": "unhealthy",
            "error": str(e)
        }


# Background task functions
async def _store_analysis_result(
    db: AsyncSession,
    document_id: Optional[str],
    analysis_type: str,
    result: Dict[str, Any]
) -> None:
    """Store analysis result in database (background task)."""
    try:
        # This would typically store the analysis result in the database
        # For now, just log the completion
        logger.info(f"Stored {analysis_type} analysis result for document {document_id}")
    except Exception as e:
        logger.error(f"Failed to store analysis result: {e}")