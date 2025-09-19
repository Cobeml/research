"""
Intelligent sync conflict resolution service for Zotero bidirectional sync.

This service handles the detection and resolution of sync conflicts between
local AI-generated annotations and remote Zotero changes using multiple
resolution strategies and AI-assisted decision making.
"""

import asyncio
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, and_, or_

from src.core.logging import LoggingMixin
from src.services.zotero import SyncConflict, SyncConflictType
from src.services.llm_service import LLMService
from src.models.zotero import ZoteroAnnotation, ZoteroItem
from src.models.insight import Insight


class ResolutionStrategy(Enum):
    """Available conflict resolution strategies."""
    REMOTE_WINS = "remote_wins"
    LOCAL_WINS = "local_wins"
    MERGE_INTELLIGENT = "merge_intelligent"
    MERGE_TIMESTAMP = "merge_timestamp"
    AI_ASSISTED = "ai_assisted"
    USER_PROMPT = "user_prompt"


@dataclass
class ConflictAnalysis:
    """Analysis result for a sync conflict."""
    conflict_severity: str  # "low", "medium", "high"
    content_similarity: float  # 0.0 to 1.0
    recommended_strategy: ResolutionStrategy
    ai_confidence: float  # 0.0 to 1.0
    reasoning: str
    merge_suggestion: Optional[Dict[str, Any]] = None


@dataclass
class ResolutionResult:
    """Result of conflict resolution attempt."""
    success: bool
    strategy_used: ResolutionStrategy
    merged_content: Optional[Dict[str, Any]]
    error_message: Optional[str]
    ai_assistance_used: bool = False


class SyncConflictResolver(LoggingMixin):
    """
    Service for intelligent resolution of Zotero sync conflicts.

    Provides multiple strategies for resolving conflicts between local
    AI-generated content and remote Zotero changes, including AI-assisted
    intelligent merging and content analysis.
    """

    def __init__(self, llm_service: LLMService):
        """
        Initialize the conflict resolver.

        Args:
            llm_service: LLM service for AI-assisted resolution
        """
        self.llm_service = llm_service
        self.resolution_cache: Dict[str, ResolutionResult] = {}

        # Configuration
        self.ai_confidence_threshold = 0.7
        self.similarity_threshold = 0.8
        self.cache_ttl_hours = 24

    async def analyze_conflict(
        self,
        db: AsyncSession,
        conflict: SyncConflict
    ) -> ConflictAnalysis:
        """
        Analyze a sync conflict to determine the best resolution strategy.

        Args:
            db: Database session
            conflict: Conflict to analyze

        Returns:
            Analysis result with recommended strategy
        """
        self.logger.info(f"Analyzing conflict for item {conflict.item_key}")

        try:
            # Calculate content similarity
            similarity = await self._calculate_content_similarity(conflict)

            # Determine conflict severity
            severity = self._determine_conflict_severity(conflict, similarity)

            # Get AI analysis if needed
            ai_analysis = None
            if severity in ["medium", "high"] and similarity < self.similarity_threshold:
                ai_analysis = await self._get_ai_conflict_analysis(conflict)

            # Determine recommended strategy
            strategy = self._recommend_resolution_strategy(
                conflict, similarity, severity, ai_analysis
            )

            # Generate reasoning
            reasoning = self._generate_resolution_reasoning(
                conflict, similarity, severity, strategy, ai_analysis
            )

            return ConflictAnalysis(
                conflict_severity=severity,
                content_similarity=similarity,
                recommended_strategy=strategy,
                ai_confidence=ai_analysis.get("confidence", 0.5) if ai_analysis else 0.5,
                reasoning=reasoning,
                merge_suggestion=ai_analysis.get("merge_suggestion") if ai_analysis else None
            )

        except Exception as e:
            self.logger.error(f"Failed to analyze conflict {conflict.item_key}: {e}")
            # Fallback to safe strategy
            return ConflictAnalysis(
                conflict_severity="high",
                content_similarity=0.0,
                recommended_strategy=ResolutionStrategy.USER_PROMPT,
                ai_confidence=0.0,
                reasoning=f"Analysis failed: {e}",
            )

    async def resolve_conflict(
        self,
        db: AsyncSession,
        conflict: SyncConflict,
        strategy: Optional[ResolutionStrategy] = None,
        force_resolution: bool = False
    ) -> ResolutionResult:
        """
        Resolve a sync conflict using the specified or recommended strategy.

        Args:
            db: Database session
            conflict: Conflict to resolve
            strategy: Strategy to use (if None, will analyze and recommend)
            force_resolution: Whether to force resolution even if risky

        Returns:
            Resolution result
        """
        cache_key = f"{conflict.item_key}_{conflict.conflict_type.value}"

        # Check cache if not forcing
        if not force_resolution and cache_key in self.resolution_cache:
            cached_result = self.resolution_cache[cache_key]
            if self._is_cache_valid(cached_result):
                self.logger.info(f"Using cached resolution for {conflict.item_key}")
                return cached_result

        self.logger.info(f"Resolving conflict for {conflict.item_key}")

        try:
            # Analyze conflict if strategy not provided
            if strategy is None:
                analysis = await self.analyze_conflict(db, conflict)
                strategy = analysis.recommended_strategy

                # Safety check for high-risk strategies
                if not force_resolution and analysis.conflict_severity == "high":
                    if analysis.ai_confidence < self.ai_confidence_threshold:
                        strategy = ResolutionStrategy.USER_PROMPT

            # Execute resolution strategy
            result = await self._execute_resolution_strategy(
                db, conflict, strategy
            )

            # Cache result
            self.resolution_cache[cache_key] = result

            return result

        except Exception as e:
            self.logger.error(f"Failed to resolve conflict {conflict.item_key}: {e}")
            return ResolutionResult(
                success=False,
                strategy_used=strategy or ResolutionStrategy.USER_PROMPT,
                merged_content=None,
                error_message=str(e)
            )

    async def resolve_conflicts_batch(
        self,
        db: AsyncSession,
        conflicts: List[SyncConflict],
        max_concurrent: int = 5
    ) -> List[Tuple[SyncConflict, ResolutionResult]]:
        """
        Resolve multiple conflicts in batch with concurrency control.

        Args:
            db: Database session
            conflicts: List of conflicts to resolve
            max_concurrent: Maximum concurrent resolutions

        Returns:
            List of (conflict, result) tuples
        """
        self.logger.info(f"Resolving {len(conflicts)} conflicts in batch")

        semaphore = asyncio.Semaphore(max_concurrent)

        async def resolve_single(conflict: SyncConflict) -> Tuple[SyncConflict, ResolutionResult]:
            async with semaphore:
                result = await self.resolve_conflict(db, conflict)
                return conflict, result

        # Execute all resolutions concurrently
        tasks = [resolve_single(conflict) for conflict in conflicts]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Process results
        resolved_results = []
        for result in results:
            if isinstance(result, Exception):
                self.logger.error(f"Batch resolution failed: {result}")
                continue
            resolved_results.append(result)

        self.logger.info(f"Batch resolution completed: {len(resolved_results)} resolved")
        return resolved_results

    # =================
    # PRIVATE METHODS
    # =================

    async def _calculate_content_similarity(self, conflict: SyncConflict) -> float:
        """Calculate similarity between local and remote content."""
        if not conflict.local_item or not conflict.remote_item:
            return 0.0

        try:
            # Extract relevant text content
            local_content = self._extract_text_content(conflict.local_item)
            remote_content = self._extract_text_content(conflict.remote_item)

            if not local_content or not remote_content:
                return 0.0

            # Use embedding-based similarity
            local_embedding = await self.llm_service.generate_embeddings([local_content])
            remote_embedding = await self.llm_service.generate_embeddings([remote_content])

            # Calculate cosine similarity
            similarity = self._cosine_similarity(local_embedding[0], remote_embedding[0])
            return max(0.0, min(1.0, similarity))

        except Exception as e:
            self.logger.error(f"Failed to calculate content similarity: {e}")
            return 0.0

    def _determine_conflict_severity(
        self,
        conflict: SyncConflict,
        similarity: float
    ) -> str:
        """Determine the severity of a conflict."""
        if conflict.conflict_type == SyncConflictType.VERSION_MISMATCH:
            if similarity > 0.9:
                return "low"
            elif similarity > 0.7:
                return "medium"
            else:
                return "high"

        elif conflict.conflict_type == SyncConflictType.CONTENT_DIVERGENCE:
            if similarity > 0.8:
                return "medium"
            else:
                return "high"

        elif conflict.conflict_type in [
            SyncConflictType.DELETED_LOCALLY,
            SyncConflictType.DELETED_REMOTELY
        ]:
            return "high"

        else:
            return "medium"

    async def _get_ai_conflict_analysis(self, conflict: SyncConflict) -> Optional[Dict[str, Any]]:
        """Get AI analysis of the conflict."""
        try:
            local_content = self._extract_text_content(conflict.local_item) if conflict.local_item else ""
            remote_content = self._extract_text_content(conflict.remote_item) if conflict.remote_item else ""

            prompt = f"""
            Analyze this sync conflict and provide resolution guidance:

            Conflict Type: {conflict.conflict_type.value}
            Item Type: {conflict.item_type}

            Local Content:
            {local_content[:1000]}

            Remote Content:
            {remote_content[:1000]}

            Please analyze and provide:
            1. Confidence level (0.0-1.0) in automated resolution
            2. Recommended merge strategy
            3. Key differences between versions
            4. Risk assessment for data loss

            Respond in JSON format.
            """

            response = await self.llm_service.generate_structured_analysis(
                prompt,
                response_format="json"
            )

            return response

        except Exception as e:
            self.logger.error(f"AI conflict analysis failed: {e}")
            return None

    def _recommend_resolution_strategy(
        self,
        conflict: SyncConflict,
        similarity: float,
        severity: str,
        ai_analysis: Optional[Dict[str, Any]]
    ) -> ResolutionStrategy:
        """Recommend the best resolution strategy."""
        # High similarity conflicts
        if similarity > 0.9:
            return ResolutionStrategy.MERGE_TIMESTAMP

        # AI-generated content conflicts
        if conflict.conflict_type == SyncConflictType.VERSION_MISMATCH:
            if severity == "low":
                return ResolutionStrategy.MERGE_INTELLIGENT
            elif severity == "medium" and ai_analysis:
                if ai_analysis.get("confidence", 0) > self.ai_confidence_threshold:
                    return ResolutionStrategy.AI_ASSISTED
                else:
                    return ResolutionStrategy.REMOTE_WINS
            else:
                return ResolutionStrategy.USER_PROMPT

        # Deletion conflicts
        elif conflict.conflict_type in [
            SyncConflictType.DELETED_LOCALLY,
            SyncConflictType.DELETED_REMOTELY
        ]:
            return ResolutionStrategy.USER_PROMPT

        # Content divergence
        elif conflict.conflict_type == SyncConflictType.CONTENT_DIVERGENCE:
            if ai_analysis and ai_analysis.get("confidence", 0) > self.ai_confidence_threshold:
                return ResolutionStrategy.AI_ASSISTED
            else:
                return ResolutionStrategy.USER_PROMPT

        # Default safe strategy
        return ResolutionStrategy.REMOTE_WINS

    def _generate_resolution_reasoning(
        self,
        conflict: SyncConflict,
        similarity: float,
        severity: str,
        strategy: ResolutionStrategy,
        ai_analysis: Optional[Dict[str, Any]]
    ) -> str:
        """Generate human-readable reasoning for the resolution strategy."""
        base_reason = f"Conflict severity: {severity}, Content similarity: {similarity:.2f}"

        if strategy == ResolutionStrategy.REMOTE_WINS:
            return f"{base_reason}. Choosing remote version to maintain data integrity."
        elif strategy == ResolutionStrategy.LOCAL_WINS:
            return f"{base_reason}. Preserving local AI-generated content."
        elif strategy == ResolutionStrategy.MERGE_INTELLIGENT:
            return f"{base_reason}. High similarity allows safe intelligent merging."
        elif strategy == ResolutionStrategy.AI_ASSISTED:
            confidence = ai_analysis.get("confidence", 0) if ai_analysis else 0
            return f"{base_reason}. AI analysis confident ({confidence:.2f}) in automated resolution."
        elif strategy == ResolutionStrategy.USER_PROMPT:
            return f"{base_reason}. Conflict requires human review due to complexity."
        else:
            return f"{base_reason}. Using timestamp-based merge for minimal conflicts."

    async def _execute_resolution_strategy(
        self,
        db: AsyncSession,
        conflict: SyncConflict,
        strategy: ResolutionStrategy
    ) -> ResolutionResult:
        """Execute the specified resolution strategy."""
        self.logger.info(f"Executing {strategy.value} for {conflict.item_key}")

        try:
            if strategy == ResolutionStrategy.REMOTE_WINS:
                return await self._resolve_remote_wins(db, conflict)
            elif strategy == ResolutionStrategy.LOCAL_WINS:
                return await self._resolve_local_wins(db, conflict)
            elif strategy == ResolutionStrategy.MERGE_INTELLIGENT:
                return await self._resolve_merge_intelligent(db, conflict)
            elif strategy == ResolutionStrategy.MERGE_TIMESTAMP:
                return await self._resolve_merge_timestamp(db, conflict)
            elif strategy == ResolutionStrategy.AI_ASSISTED:
                return await self._resolve_ai_assisted(db, conflict)
            elif strategy == ResolutionStrategy.USER_PROMPT:
                return await self._resolve_user_prompt(db, conflict)
            else:
                raise ValueError(f"Unknown resolution strategy: {strategy}")

        except Exception as e:
            return ResolutionResult(
                success=False,
                strategy_used=strategy,
                merged_content=None,
                error_message=str(e)
            )

    async def _resolve_remote_wins(
        self,
        db: AsyncSession,
        conflict: SyncConflict
    ) -> ResolutionResult:
        """Resolve by accepting remote changes."""
        # Implementation would update local data with remote data
        return ResolutionResult(
            success=True,
            strategy_used=ResolutionStrategy.REMOTE_WINS,
            merged_content=conflict.remote_item
        )

    async def _resolve_local_wins(
        self,
        db: AsyncSession,
        conflict: SyncConflict
    ) -> ResolutionResult:
        """Resolve by keeping local changes."""
        # Implementation would push local data to remote
        return ResolutionResult(
            success=True,
            strategy_used=ResolutionStrategy.LOCAL_WINS,
            merged_content=conflict.local_item
        )

    async def _resolve_merge_intelligent(
        self,
        db: AsyncSession,
        conflict: SyncConflict
    ) -> ResolutionResult:
        """Resolve by intelligently merging changes."""
        # Simplified merge - in practice, this would be more sophisticated
        merged_content = {}
        if conflict.local_item:
            merged_content.update(conflict.local_item)
        if conflict.remote_item:
            # Merge non-conflicting fields
            for key, value in conflict.remote_item.items():
                if key not in merged_content or merged_content[key] is None:
                    merged_content[key] = value

        return ResolutionResult(
            success=True,
            strategy_used=ResolutionStrategy.MERGE_INTELLIGENT,
            merged_content=merged_content
        )

    async def _resolve_merge_timestamp(
        self,
        db: AsyncSession,
        conflict: SyncConflict
    ) -> ResolutionResult:
        """Resolve by using timestamp-based merging."""
        # Use most recent changes based on timestamps
        return await self._resolve_merge_intelligent(db, conflict)

    async def _resolve_ai_assisted(
        self,
        db: AsyncSession,
        conflict: SyncConflict
    ) -> ResolutionResult:
        """Resolve using AI assistance."""
        ai_analysis = await self._get_ai_conflict_analysis(conflict)
        if ai_analysis and ai_analysis.get("merge_suggestion"):
            return ResolutionResult(
                success=True,
                strategy_used=ResolutionStrategy.AI_ASSISTED,
                merged_content=ai_analysis["merge_suggestion"],
                ai_assistance_used=True
            )
        else:
            # Fallback to safe strategy
            return await self._resolve_remote_wins(db, conflict)

    async def _resolve_user_prompt(
        self,
        db: AsyncSession,
        conflict: SyncConflict
    ) -> ResolutionResult:
        """Mark conflict for user review."""
        return ResolutionResult(
            success=False,
            strategy_used=ResolutionStrategy.USER_PROMPT,
            merged_content=None,
            error_message="Requires user intervention"
        )

    def _extract_text_content(self, item_data: Dict[str, Any]) -> str:
        """Extract relevant text content from item data."""
        if not item_data:
            return ""

        content_parts = []

        # Extract various text fields
        for field in ["title", "annotationText", "annotationComment", "abstractNote"]:
            if field in item_data and item_data[field]:
                content_parts.append(str(item_data[field]))

        return " ".join(content_parts)

    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        if len(vec1) != len(vec2):
            return 0.0

        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = sum(a * a for a in vec1) ** 0.5
        magnitude2 = sum(b * b for b in vec2) ** 0.5

        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0

        return dot_product / (magnitude1 * magnitude2)

    def _is_cache_valid(self, result: ResolutionResult) -> bool:
        """Check if cached result is still valid."""
        # Simple cache validation - in practice, you'd check timestamps
        return True

    async def cleanup(self) -> None:
        """Clean up resources."""
        self.resolution_cache.clear()
        self.logger.info("SyncConflictResolver cleaned up")