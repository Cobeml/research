"""
Research Analysis Service for orchestrating AI-powered research workflows.

This module provides high-level research analysis capabilities that combine
document processing, LLM analysis, and semantic search to deliver comprehensive
research insights and intelligence.
"""

import asyncio
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
import uuid

from src.core.logging import LoggingMixin
from src.services.llm import LLMService
from src.services.search import SemanticSearchService
from src.services.document import DocumentProcessor
from src.services.prompt_templates import PromptType
from src.utils.monitoring import track_llm_inference
from src.core.config import settings


class ResearchAnalysisService(LoggingMixin):
    """
    Orchestrates AI-powered research analysis workflows.

    Combines LLM capabilities with document processing and semantic search
    to provide comprehensive research analysis, insight extraction, and
    multi-document intelligence.
    """

    def __init__(self):
        """Initialize the research analysis service."""
        self.llm_service = LLMService()
        self.search_service = SemanticSearchService()
        self.document_processor = DocumentProcessor()

        # Analysis cache for expensive operations
        self._analysis_cache = {}
        self._cache_ttl = 3600  # 1 hour

        # Performance tracking
        self._stats = {
            "analyses_performed": 0,
            "documents_analyzed": 0,
            "insights_extracted": 0,
            "comparisons_made": 0,
            "research_questions_generated": 0,
            "cache_hits": 0,
            "total_analysis_time": 0.0
        }

    async def initialize(self) -> None:
        """Initialize all dependent services."""
        self.logger.info("Initializing research analysis service")

        try:
            # Initialize services in parallel
            await asyncio.gather(
                self.llm_service.initialize(),
                self.search_service.initialize()
            )

            self.logger.info("Research analysis service initialized successfully")

        except Exception as e:
            self.logger.error(f"Failed to initialize research analysis service: {e}")
            raise

    async def analyze_document_comprehensive(
        self,
        document_id: str,
        focus_areas: Optional[List[str]] = None,
        include_methodology: bool = True,
        include_insights: bool = True,
        include_questions: bool = True
    ) -> Dict[str, Any]:
        """
        Perform comprehensive analysis of a research document.

        Args:
            document_id: Document identifier
            focus_areas: Specific areas to focus analysis on
            include_methodology: Whether to include methodology analysis
            include_insights: Whether to include insight extraction
            include_questions: Whether to generate research questions

        Returns:
            Comprehensive document analysis results
        """
        start_time = datetime.utcnow()
        self.logger.info(f"Performing comprehensive analysis of document {document_id}")

        try:
            # Check cache first
            cache_key = f"comprehensive_analysis_{document_id}_{hash(str(focus_areas))}"
            cached_result = self._get_cached_analysis(cache_key)
            if cached_result:
                self._stats["cache_hits"] += 1
                return cached_result

            # Get document and its chunks
            document = await self.document_service.get_document_by_id(None, document_id)
            if not document:
                raise ValueError(f"Document {document_id} not found")

            chunks = await self.document_service.get_document_chunks(None, document_id)

            # Combine document content
            full_content = "\n\n".join(chunk.content for chunk in chunks)

            # Perform parallel analyses
            analysis_tasks = []

            # 1. Document summary and analysis
            analysis_tasks.append(
                self.llm_service.analyze_document_comprehensive(
                    title=document.title,
                    content=full_content,
                    document_type=document.document_type,
                    focus_areas=focus_areas
                )
            )

            # 2. Methodology analysis if requested and content suggests research paper
            if include_methodology and self._has_methodology_content(full_content):
                methodology_content = self._extract_methodology_section(chunks)
                if methodology_content:
                    analysis_tasks.append(
                        self.llm_service.analyze_methodology(
                            content=methodology_content,
                            domain=self._infer_research_domain(document.title, full_content),
                            study_type=self._infer_study_type(full_content)
                        )
                    )

            # 3. Insight extraction if requested
            if include_insights:
                # Extract insights from key sections
                for chunk in chunks[:5]:  # Analyze first 5 chunks
                    analysis_tasks.append(
                        self.llm_service.extract_insights_structured(
                            content=chunk.content,
                            context=f"Document: {document.title}",
                            section_type=chunk.section_type or "content"
                        )
                    )

            # Execute all analyses in parallel
            results = await asyncio.gather(*analysis_tasks, return_exceptions=True)

            # Process results
            document_analysis = results[0] if results else {}
            methodology_analysis = None
            insights = []

            result_idx = 1
            if include_methodology and self._has_methodology_content(full_content):
                methodology_analysis = results[result_idx] if len(results) > result_idx else None
                result_idx += 1

            if include_insights:
                insights = [r for r in results[result_idx:] if isinstance(r, dict) and r.get("success")]

            # Generate research questions if requested
            research_questions = {}
            if include_questions:
                domain = self._infer_research_domain(document.title, full_content)
                existing_research_summary = self._create_literature_context(document_analysis)

                research_questions = await self.llm_service.generate_research_questions_structured(
                    topic=domain,
                    context=f"Based on analysis of: {document.title}",
                    existing_research=existing_research_summary
                )

            # Compile comprehensive analysis
            comprehensive_analysis = {
                "document_id": document_id,
                "document_title": document.title,
                "analysis_timestamp": datetime.utcnow().isoformat(),
                "focus_areas": focus_areas or [],
                "document_analysis": document_analysis,
                "methodology_analysis": methodology_analysis,
                "insights": self._consolidate_insights(insights),
                "research_questions": research_questions,
                "analysis_metadata": {
                    "content_length": len(full_content),
                    "chunk_count": len(chunks),
                    "processing_time": (datetime.utcnow() - start_time).total_seconds(),
                    "analyses_included": {
                        "document_summary": True,
                        "methodology": methodology_analysis is not None,
                        "insights": len(insights) > 0,
                        "research_questions": bool(research_questions.get("success"))
                    }
                }
            }

            # Cache the result
            self._cache_analysis(cache_key, comprehensive_analysis)

            # Update statistics
            self._stats["analyses_performed"] += 1
            self._stats["documents_analyzed"] += 1
            if insights:
                self._stats["insights_extracted"] += len(insights)
            if research_questions.get("success"):
                self._stats["research_questions_generated"] += len(research_questions.get("questions", []))

            analysis_time = (datetime.utcnow() - start_time).total_seconds()
            self._stats["total_analysis_time"] += analysis_time

            self.logger.info(f"Comprehensive analysis completed in {analysis_time:.2f}s")
            return comprehensive_analysis

        except Exception as e:
            self.logger.error(f"Comprehensive document analysis failed: {e}")
            raise

    async def compare_documents(
        self,
        document_ids: List[str],
        comparison_type: str = "comprehensive"
    ) -> Dict[str, Any]:
        """
        Compare multiple research documents.

        Args:
            document_ids: List of document IDs to compare
            comparison_type: Type of comparison (comprehensive, methodology, findings)

        Returns:
            Document comparison results
        """
        if len(document_ids) < 2:
            raise ValueError("At least 2 documents required for comparison")

        self.logger.info(f"Comparing {len(document_ids)} documents")

        try:
            # Get document summaries (either from cache or generate)
            document_summaries = []
            for doc_id in document_ids:
                analysis = await self.analyze_document_comprehensive(
                    doc_id, include_methodology=False, include_insights=False, include_questions=False
                )
                document_summaries.append({
                    "id": doc_id,
                    "title": analysis["document_title"],
                    "summary": analysis["document_analysis"]
                })

            # Perform pairwise comparisons for multiple documents
            comparisons = []
            if len(document_ids) == 2:
                # Single comparison
                comparison = await self.llm_service.compare_documents_structured(
                    doc1_title=document_summaries[0]["title"],
                    doc1_summary=str(document_summaries[0]["summary"]),
                    doc2_title=document_summaries[1]["title"],
                    doc2_summary=str(document_summaries[1]["summary"])
                )
                comparisons.append(comparison)
            else:
                # Multiple pairwise comparisons
                for i in range(len(document_summaries)):
                    for j in range(i + 1, len(document_summaries)):
                        comparison = await self.llm_service.compare_documents_structured(
                            doc1_title=document_summaries[i]["title"],
                            doc1_summary=str(document_summaries[i]["summary"]),
                            doc2_title=document_summaries[j]["title"],
                            doc2_summary=str(document_summaries[j]["summary"])
                        )
                        comparison["document_pair"] = [document_summaries[i]["id"], document_summaries[j]["id"]]
                        comparisons.append(comparison)

            # Synthesize overall comparison if multiple documents
            overall_synthesis = None
            if len(document_ids) > 2:
                overall_synthesis = await self._synthesize_multi_document_comparison(
                    document_summaries, comparisons
                )

            self._stats["comparisons_made"] += 1

            return {
                "comparison_id": str(uuid.uuid4()),
                "document_ids": document_ids,
                "comparison_type": comparison_type,
                "timestamp": datetime.utcnow().isoformat(),
                "document_summaries": document_summaries,
                "pairwise_comparisons": comparisons,
                "overall_synthesis": overall_synthesis,
                "metadata": {
                    "document_count": len(document_ids),
                    "comparison_count": len(comparisons)
                }
            }

        except Exception as e:
            self.logger.error(f"Document comparison failed: {e}")
            raise

    async def identify_research_gaps(
        self,
        domain: str,
        document_ids: Optional[List[str]] = None,
        literature_query: Optional[str] = None,
        focus_area: str = ""
    ) -> Dict[str, Any]:
        """
        Identify research gaps and opportunities in a domain.

        Args:
            domain: Research domain to analyze
            document_ids: Specific documents to analyze for gaps
            literature_query: Query to find relevant literature
            focus_area: Specific focus area within domain

        Returns:
            Research gap analysis results
        """
        self.logger.info(f"Identifying research gaps in domain: {domain}")

        try:
            # Gather literature summary
            literature_summary = ""

            if document_ids:
                # Use provided documents
                document_analyses = []
                for doc_id in document_ids:
                    analysis = await self.analyze_document_comprehensive(
                        doc_id, include_methodology=False, include_insights=True, include_questions=False
                    )
                    document_analyses.append(analysis)

                literature_summary = self._create_literature_summary(document_analyses)

            elif literature_query:
                # Search for relevant literature
                search_results = await self.search_service.search(
                    query=literature_query,
                    limit=20,
                    search_type="semantic"
                )

                # Create summary from search results
                literature_summary = self._create_search_based_summary(search_results)

            else:
                literature_summary = f"General analysis of {domain} research domain"

            # Perform gap analysis
            gap_analysis = await self.llm_service.identify_research_gaps(
                domain=domain,
                literature_summary=literature_summary,
                focus_area=focus_area
            )

            # Enhance with additional analysis
            if gap_analysis.get("success") and gap_analysis.get("data"):
                gaps_data = gap_analysis["data"]

                # Generate specific research questions for identified gaps
                research_questions = []
                for gap_category in ["theoretical_gaps", "methodological_gaps", "empirical_gaps"]:
                    if gap_category in gaps_data:
                        for gap in gaps_data[gap_category][:3]:  # Top 3 gaps per category
                            questions = await self.llm_service.generate_research_questions_structured(
                                topic=f"{domain}: {gap.get('gap', gap)}",
                                context=f"Addressing gap in {gap_category.replace('_', ' ')}",
                                existing_research=literature_summary[:1000]  # Truncated for context
                            )
                            if questions.get("success"):
                                research_questions.extend(questions.get("questions", [])[:2])  # Top 2 per gap

                gap_analysis["generated_research_questions"] = research_questions

            return {
                "gap_analysis_id": str(uuid.uuid4()),
                "domain": domain,
                "focus_area": focus_area,
                "timestamp": datetime.utcnow().isoformat(),
                "literature_summary": literature_summary,
                "gap_analysis": gap_analysis,
                "document_ids_analyzed": document_ids or [],
                "metadata": {
                    "documents_analyzed": len(document_ids) if document_ids else 0,
                    "literature_query": literature_query
                }
            }

        except Exception as e:
            self.logger.error(f"Research gap analysis failed: {e}")
            raise

    async def extract_cross_document_insights(
        self,
        document_ids: List[str],
        insight_types: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Extract insights across multiple documents.

        Args:
            document_ids: Documents to analyze
            insight_types: Types of insights to focus on

        Returns:
            Cross-document insights
        """
        self.logger.info(f"Extracting cross-document insights from {len(document_ids)} documents")

        try:
            # Get individual document insights
            document_insights = []
            for doc_id in document_ids:
                analysis = await self.analyze_document_comprehensive(
                    doc_id, include_methodology=True, include_insights=True, include_questions=False
                )
                document_insights.append(analysis)

            # Identify patterns and connections
            cross_patterns = await self._identify_cross_document_patterns(document_insights)

            # Extract synthesized insights
            synthesis = await self._synthesize_insights(document_insights, insight_types)

            return {
                "analysis_id": str(uuid.uuid4()),
                "document_ids": document_ids,
                "timestamp": datetime.utcnow().isoformat(),
                "individual_insights": document_insights,
                "cross_document_patterns": cross_patterns,
                "synthesized_insights": synthesis,
                "metadata": {
                    "document_count": len(document_ids),
                    "insight_types": insight_types or ["all"]
                }
            }

        except Exception as e:
            self.logger.error(f"Cross-document insight extraction failed: {e}")
            raise

    def _has_methodology_content(self, content: str) -> bool:
        """Check if content contains methodology section."""
        methodology_keywords = [
            "method", "methodology", "approach", "procedure", "design",
            "data collection", "analysis", "sample", "participants"
        ]
        content_lower = content.lower()
        return sum(1 for keyword in methodology_keywords if keyword in content_lower) >= 3

    def _extract_methodology_section(self, chunks: List[Any]) -> Optional[str]:
        """Extract methodology section from document chunks."""
        methodology_chunks = [
            chunk for chunk in chunks
            if chunk.section_type and "method" in chunk.section_type.lower()
        ]

        if methodology_chunks:
            return "\n\n".join(chunk.content for chunk in methodology_chunks)

        # Fallback: look for methodology content in any chunk
        for chunk in chunks:
            if self._has_methodology_content(chunk.content):
                return chunk.content

        return None

    def _infer_research_domain(self, title: str, content: str) -> str:
        """Infer research domain from title and content."""
        # Simple keyword-based inference - could be enhanced with ML
        domains = {
            "machine learning": ["machine learning", "neural network", "deep learning", "AI"],
            "natural language processing": ["NLP", "language model", "text processing"],
            "computer vision": ["image", "computer vision", "CNN", "visual"],
            "data science": ["data analysis", "statistics", "dataset"],
            "psychology": ["behavior", "psychology", "cognitive"],
            "medicine": ["medical", "clinical", "patient", "treatment"],
            "biology": ["biological", "gene", "protein", "organism"]
        }

        text = (title + " " + content[:1000]).lower()
        for domain, keywords in domains.items():
            if sum(1 for keyword in keywords if keyword in text) >= 2:
                return domain

        return "general research"

    def _infer_study_type(self, content: str) -> str:
        """Infer study type from content."""
        content_lower = content.lower()

        if any(word in content_lower for word in ["experiment", "controlled", "randomized"]):
            return "experimental"
        elif any(word in content_lower for word in ["survey", "questionnaire", "interview"]):
            return "survey"
        elif any(word in content_lower for word in ["case study", "qualitative"]):
            return "qualitative"
        elif any(word in content_lower for word in ["correlation", "regression", "statistical"]):
            return "quantitative"
        else:
            return "unknown"

    def _create_literature_context(self, document_analysis: Dict[str, Any]) -> str:
        """Create literature context from document analysis."""
        if not document_analysis.get("success") or not document_analysis.get("data"):
            return ""

        data = document_analysis["data"]
        context_parts = []

        if "main_findings" in data:
            context_parts.append(f"Key findings: {', '.join(data['main_findings'][:3])}")

        if "methodology" in data:
            method = data["methodology"]
            if isinstance(method, dict) and "approach" in method:
                context_parts.append(f"Methodology: {method['approach']}")

        if "key_contributions" in data:
            context_parts.append(f"Contributions: {', '.join(data['key_contributions'][:2])}")

        return "; ".join(context_parts)

    def _consolidate_insights(self, insights: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Consolidate insights from multiple analyses."""
        all_insights = []
        all_concepts = []
        all_questions = []

        for insight_analysis in insights:
            if insight_analysis.get("success") and insight_analysis.get("data"):
                data = insight_analysis["data"]
                if "key_insights" in data:
                    all_insights.extend(data["key_insights"])
                if "concepts" in data:
                    all_concepts.extend(data["concepts"])
                if "research_questions" in data:
                    all_questions.extend(data["research_questions"])

        return {
            "total_insights": len(all_insights),
            "key_insights": all_insights[:10],  # Top 10
            "concepts": all_concepts[:15],      # Top 15
            "research_questions": all_questions[:8]  # Top 8
        }

    def _get_cached_analysis(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """Get cached analysis if available and valid."""
        if cache_key in self._analysis_cache:
            cached_data, timestamp = self._analysis_cache[cache_key]
            if (datetime.utcnow() - timestamp).total_seconds() < self._cache_ttl:
                return cached_data

        return None

    def _cache_analysis(self, cache_key: str, analysis: Dict[str, Any]) -> None:
        """Cache analysis result."""
        self._analysis_cache[cache_key] = (analysis, datetime.utcnow())

        # Simple cache cleanup - remove oldest entries if cache gets too large
        if len(self._analysis_cache) > 100:
            oldest_key = min(self._analysis_cache.keys(),
                           key=lambda k: self._analysis_cache[k][1])
            del self._analysis_cache[oldest_key]

    async def _synthesize_multi_document_comparison(
        self,
        document_summaries: List[Dict[str, Any]],
        comparisons: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Synthesize overall insights from multiple document comparisons."""
        # Collect all similarities and differences
        all_similarities = []
        all_differences = []
        all_contradictions = []

        for comparison in comparisons:
            if comparison.get("success") and comparison.get("data"):
                data = comparison["data"]
                if "similarities" in data:
                    all_similarities.extend(data["similarities"])
                if "differences" in data:
                    all_differences.extend(data["differences"])
                if "contradictions" in data:
                    all_contradictions.extend(data["contradictions"])

        # Use LLM to synthesize overall insights
        synthesis_prompt = f"""
        Synthesize insights from comparing {len(document_summaries)} research documents.

        Documents: {[doc['title'] for doc in document_summaries]}

        All identified similarities: {all_similarities[:10]}
        All identified differences: {all_differences[:10]}
        All contradictions: {all_contradictions[:5]}

        Provide a synthesis focusing on:
        1. Overall themes across documents
        2. Major areas of agreement
        3. Key areas of disagreement
        4. Research gaps evident from the collection
        5. Synthesis opportunities
        """

        synthesis = await self.llm_service.generate_text(
            prompt=synthesis_prompt,
            max_tokens=1500,
            temperature=0.4
        )

        return {
            "synthesis_text": synthesis,
            "document_count": len(document_summaries),
            "total_similarities": len(all_similarities),
            "total_differences": len(all_differences),
            "total_contradictions": len(all_contradictions)
        }

    async def _identify_cross_document_patterns(
        self,
        document_insights: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Identify patterns across multiple document insights."""
        # Extract insights across documents
        all_insights = []
        all_concepts = []

        for doc_analysis in document_insights:
            if "insights" in doc_analysis:
                insights_data = doc_analysis["insights"]
                if "key_insights" in insights_data:
                    all_insights.extend(insights_data["key_insights"])
                if "concepts" in insights_data:
                    all_concepts.extend(insights_data["concepts"])

        # Simple pattern identification - could be enhanced with clustering
        concept_counts = {}
        for concept in all_concepts:
            concept_name = concept.get("concept", str(concept)) if isinstance(concept, dict) else str(concept)
            concept_counts[concept_name] = concept_counts.get(concept_name, 0) + 1

        common_patterns = [
            concept for concept, count in concept_counts.items()
            if count >= 2  # Appears in at least 2 documents
        ]

        return {
            "common_concepts": common_patterns[:10],
            "total_unique_insights": len(set(str(insight) for insight in all_insights)),
            "cross_document_themes": common_patterns[:5]
        }

    async def _synthesize_insights(
        self,
        document_insights: List[Dict[str, Any]],
        insight_types: Optional[List[str]]
    ) -> Dict[str, Any]:
        """Synthesize insights across documents."""
        # Create synthesis prompt
        documents_summary = []
        for doc_insight in document_insights:
            doc_title = doc_insight.get("document_title", "Unknown")
            key_insights = doc_insight.get("insights", {}).get("key_insights", [])[:3]
            documents_summary.append(f"{doc_title}: {key_insights}")

        synthesis_content = "\n".join(documents_summary)

        synthesis = await self.llm_service.extract_insights_structured(
            content=synthesis_content,
            context="Cross-document synthesis analysis",
            section_type="synthesis"
        )

        return synthesis

    def _create_literature_summary(self, document_analyses: List[Dict[str, Any]]) -> str:
        """Create literature summary from document analyses."""
        summaries = []
        for analysis in document_analyses:
            title = analysis.get("document_title", "Unknown")
            doc_analysis = analysis.get("document_analysis", {})

            if doc_analysis.get("success") and doc_analysis.get("data"):
                data = doc_analysis["data"]
                summary = f"{title}: {data.get('executive_summary', 'No summary available')}"
                summaries.append(summary)

        return "\n\n".join(summaries)

    def _create_search_based_summary(self, search_results: Dict[str, Any]) -> str:
        """Create literature summary from search results."""
        if not search_results.get("results"):
            return "No relevant literature found"

        summaries = []
        for result in search_results["results"][:10]:  # Top 10 results
            content_snippet = result.get("content", "")[:300]  # First 300 chars
            summaries.append(content_snippet)

        return "\n\n".join(summaries)

    async def get_analysis_stats(self) -> Dict[str, Any]:
        """Get research analysis service statistics."""
        return {
            "service_stats": self._stats.copy(),
            "cache_size": len(self._analysis_cache),
            "cache_ttl": self._cache_ttl
        }

    async def cleanup(self) -> None:
        """Clean up all services."""
        await asyncio.gather(
            self.llm_service.cleanup(),
            self.search_service.cleanup(),
            return_exceptions=True
        )
        self._analysis_cache.clear()
        self.logger.info("Research analysis service cleaned up")