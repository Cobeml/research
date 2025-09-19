"""
Prompt template management for research-specific LLM interactions.

This module provides specialized prompt templates optimized for academic research
analysis, ensuring consistent and high-quality AI responses.
"""

from typing import Dict, Any, List, Optional
from enum import Enum
from dataclasses import dataclass
import json

from src.core.logging import LoggingMixin


class PromptType(Enum):
    """Types of research analysis prompts."""
    DOCUMENT_SUMMARY = "document_summary"
    INSIGHT_EXTRACTION = "insight_extraction"
    METHODOLOGY_ANALYSIS = "methodology_analysis"
    LIMITATION_DETECTION = "limitation_detection"
    RESEARCH_QUESTIONS = "research_questions"
    DOCUMENT_COMPARISON = "document_comparison"
    GAP_ANALYSIS = "gap_analysis"
    CHAIN_OF_THOUGHT = "chain_of_thought"
    VALIDATION = "validation"


@dataclass
class PromptTemplate:
    """A structured prompt template for research analysis."""
    name: str
    prompt_type: PromptType
    template: str
    system_message: Optional[str] = None
    variables: List[str] = None
    output_format: str = "json"
    max_tokens: int = 2048
    temperature: float = 0.3
    chain_of_thought: bool = False

    def __post_init__(self):
        if self.variables is None:
            self.variables = []


class PromptTemplateService(LoggingMixin):
    """
    Service for managing research-specific prompt templates.

    Provides optimized prompts for various research analysis tasks with
    consistent formatting and output structure.
    """

    def __init__(self):
        """Initialize the prompt template service."""
        self.templates: Dict[PromptType, PromptTemplate] = {}
        self._initialize_templates()

    def _initialize_templates(self) -> None:
        """Initialize all research prompt templates."""

        # Document Summarization Template
        self.templates[PromptType.DOCUMENT_SUMMARY] = PromptTemplate(
            name="Research Document Summary",
            prompt_type=PromptType.DOCUMENT_SUMMARY,
            system_message="""You are an expert research analyst specializing in academic literature review.
            Your task is to create comprehensive, structured summaries of research documents that capture
            the essential information for other researchers.""",
            template="""Analyze the following research document and provide a comprehensive summary.

Document Title: {title}
Document Type: {document_type}
{focus_areas_prompt}

Document Content:
{content}

Please provide a detailed analysis in JSON format with the following structure:
{{
    "executive_summary": "A concise 2-3 sentence overview of the entire document",
    "main_findings": ["Key finding 1", "Key finding 2", "Key finding 3"],
    "methodology": {{
        "approach": "Research methodology used",
        "data_sources": "Types and sources of data",
        "analysis_methods": "Statistical or analytical methods employed"
    }},
    "key_contributions": ["Contribution 1", "Contribution 2"],
    "limitations": ["Limitation 1", "Limitation 2"],
    "implications": {{
        "theoretical": "Theoretical implications",
        "practical": "Practical applications",
        "future_research": "Suggested future research directions"
    }},
    "novelty_score": 85,
    "confidence_level": "high"
}}

Ensure your analysis is objective, comprehensive, and academically rigorous.""",
            variables=["title", "document_type", "content", "focus_areas_prompt"],
            max_tokens=1500,
            temperature=0.2
        )

        # Insight Extraction Template
        self.templates[PromptType.INSIGHT_EXTRACTION] = PromptTemplate(
            name="Research Insight Extraction",
            prompt_type=PromptType.INSIGHT_EXTRACTION,
            system_message="""You are a research intelligence system specialized in extracting
            meaningful insights from academic content. Focus on identifying novel concepts,
            relationships, and implications that would be valuable to researchers.""",
            template="""Extract comprehensive insights from the following research content.

Content Context: {context}
Section Type: {section_type}

Content:
{content}

Analyze this content and extract insights in JSON format:
{{
    "key_insights": [
        {{
            "insight": "Clear statement of the insight",
            "evidence": "Supporting evidence from the text",
            "confidence": 0.9,
            "novelty": 0.8,
            "impact": "high"
        }}
    ],
    "concepts": [
        {{
            "concept": "Concept name",
            "definition": "Clear definition or explanation",
            "relationships": ["Related concept 1", "Related concept 2"]
        }}
    ],
    "research_questions": [
        "Specific research question derived from the content"
    ],
    "methodological_insights": [
        "Insights about research methods or approaches"
    ],
    "potential_applications": [
        "Practical applications of the findings"
    ],
    "knowledge_gaps": [
        "Identified gaps in current knowledge"
    ],
    "cross_disciplinary_connections": [
        "Connections to other research fields"
    ]
}}

Focus on actionable insights that would help researchers advance their work.""",
            variables=["context", "section_type", "content"],
            max_tokens=2000,
            temperature=0.4
        )

        # Methodology Analysis Template
        self.templates[PromptType.METHODOLOGY_ANALYSIS] = PromptTemplate(
            name="Methodology Analysis",
            prompt_type=PromptType.METHODOLOGY_ANALYSIS,
            system_message="""You are a research methodology expert. Analyze research methods
            critically and provide detailed assessment of their appropriateness, rigor, and limitations.""",
            template="""Analyze the research methodology described in the following content.

Research Domain: {domain}
Study Type: {study_type}

Methodology Content:
{content}

Provide a comprehensive methodology analysis in JSON format:
{{
    "methodology_type": "Quantitative/Qualitative/Mixed-methods",
    "research_design": "Detailed description of the research design",
    "strengths": [
        {{
            "strength": "Specific strength",
            "justification": "Why this is a strength",
            "impact": "high/medium/low"
        }}
    ],
    "weaknesses": [
        {{
            "weakness": "Specific weakness",
            "potential_impact": "How this affects results",
            "severity": "high/medium/low"
        }}
    ],
    "validity_assessment": {{
        "internal_validity": "Assessment and score (1-10)",
        "external_validity": "Assessment and score (1-10)",
        "construct_validity": "Assessment and score (1-10)"
    }},
    "rigor_score": 8.5,
    "replicability": {{
        "score": 7.5,
        "factors": ["Factor affecting replicability"]
    }},
    "ethical_considerations": ["Ethical issue or consideration"],
    "improvements": [
        "Specific suggestions for methodological improvement"
    ],
    "alternative_approaches": [
        "Alternative methodological approaches that could be considered"
    ]
}}

Be objective and constructive in your analysis.""",
            variables=["domain", "study_type", "content"],
            max_tokens=1800,
            temperature=0.3
        )

        # Chain of Thought Reasoning Template
        self.templates[PromptType.CHAIN_OF_THOUGHT] = PromptTemplate(
            name="Chain of Thought Analysis",
            prompt_type=PromptType.CHAIN_OF_THOUGHT,
            system_message="""You are an expert research analyst. Use step-by-step reasoning
            to thoroughly analyze research content. Show your thinking process clearly.""",
            template="""Analyze the following research question using step-by-step reasoning.

Research Question: {question}
Available Information: {information}
Context: {context}

Use the following chain-of-thought approach:

1. **Understanding the Question**
   - Break down the research question into components
   - Identify key concepts and relationships
   - Determine what type of analysis is needed

2. **Information Analysis**
   - Examine the available information systematically
   - Identify relevant evidence and data
   - Note any gaps or limitations in the information

3. **Reasoning Process**
   - Apply logical reasoning to connect evidence to conclusions
   - Consider alternative explanations or interpretations
   - Evaluate the strength of different arguments

4. **Synthesis and Conclusion**
   - Integrate findings into a coherent answer
   - Assess confidence levels
   - Identify areas needing further investigation

Provide your analysis in JSON format:
{{
    "understanding": {{
        "question_breakdown": ["Component 1", "Component 2"],
        "key_concepts": ["Concept 1", "Concept 2"],
        "analysis_type": "Type of analysis needed"
    }},
    "information_analysis": {{
        "relevant_evidence": ["Evidence 1", "Evidence 2"],
        "data_quality": "Assessment of data quality",
        "information_gaps": ["Gap 1", "Gap 2"]
    }},
    "reasoning_steps": [
        {{
            "step": 1,
            "description": "Reasoning step description",
            "evidence": "Supporting evidence",
            "conclusion": "Intermediate conclusion"
        }}
    ],
    "synthesis": {{
        "main_conclusion": "Primary conclusion based on reasoning",
        "supporting_arguments": ["Argument 1", "Argument 2"],
        "alternative_explanations": ["Alternative 1", "Alternative 2"],
        "confidence_level": 0.85,
        "limitations": ["Limitation 1", "Limitation 2"]
    }},
    "further_investigation": [
        "Area needing more research"
    ]
}}

Show all your reasoning steps clearly and justify your conclusions.""",
            variables=["question", "information", "context"],
            max_tokens=2500,
            temperature=0.4,
            chain_of_thought=True
        )

        # Document Comparison Template
        self.templates[PromptType.DOCUMENT_COMPARISON] = PromptTemplate(
            name="Multi-Document Comparison",
            prompt_type=PromptType.DOCUMENT_COMPARISON,
            system_message="""You are a comparative research analyst. Compare multiple research
            documents to identify relationships, contradictions, and complementary insights.""",
            template="""Compare the following research documents and identify their relationships.

Document 1:
Title: {doc1_title}
Summary: {doc1_summary}

Document 2:
Title: {doc2_title}
Summary: {doc2_summary}

{additional_docs}

Provide a comprehensive comparison in JSON format:
{{
    "overall_relationship": "complementary/contradictory/overlapping/independent",
    "similarities": [
        {{
            "aspect": "What is similar",
            "description": "Detailed explanation",
            "significance": "Why this similarity matters"
        }}
    ],
    "differences": [
        {{
            "aspect": "What differs",
            "doc1_position": "Position in document 1",
            "doc2_position": "Position in document 2",
            "implications": "What these differences mean"
        }}
    ],
    "contradictions": [
        {{
            "topic": "Topic of contradiction",
            "contradiction": "Nature of the contradiction",
            "evidence_doc1": "Evidence from document 1",
            "evidence_doc2": "Evidence from document 2",
            "potential_resolution": "How this might be resolved"
        }}
    ],
    "complementary_aspects": [
        {{
            "aspect": "How documents complement each other",
            "value_added": "What combining them adds",
            "synthesis_opportunity": "Opportunity for synthesis"
        }}
    ],
    "research_gaps": [
        {{
            "gap": "Identified research gap",
            "evidence": "What suggests this gap exists",
            "importance": "Why this gap matters"
        }}
    ],
    "synthesis_insights": [
        "New insights from combining documents"
    ],
    "methodological_comparison": {{
        "approaches": "How methodological approaches differ",
        "strengths": "Combined methodological strengths",
        "limitations": "Combined limitations"
    }}
}}

Focus on meaningful relationships that advance understanding.""",
            variables=["doc1_title", "doc1_summary", "doc2_title", "doc2_summary", "additional_docs"],
            max_tokens=2200,
            temperature=0.35
        )

        # Research Gap Analysis Template
        self.templates[PromptType.GAP_ANALYSIS] = PromptTemplate(
            name="Research Gap Analysis",
            prompt_type=PromptType.GAP_ANALYSIS,
            system_message="""You are a research strategist specialized in identifying knowledge gaps
            and research opportunities. Analyze literature to find unexplored areas and research needs.""",
            template="""Analyze the following research area to identify gaps and opportunities.

Research Domain: {domain}
Current Literature Summary: {literature_summary}
Specific Focus: {focus_area}

Conduct a comprehensive gap analysis in JSON format:
{{
    "theoretical_gaps": [
        {{
            "gap": "Description of theoretical gap",
            "current_state": "What we know now",
            "missing_elements": "What's missing",
            "importance": "Why this gap matters",
            "difficulty": "high/medium/low"
        }}
    ],
    "methodological_gaps": [
        {{
            "gap": "Methodological limitation or need",
            "current_methods": "Existing approaches",
            "limitations": "Why current methods are insufficient",
            "needed_innovation": "What new approaches are needed"
        }}
    ],
    "empirical_gaps": [
        {{
            "gap": "Missing empirical evidence",
            "understudied_populations": "Groups not well studied",
            "understudied_contexts": "Contexts needing research",
            "missing_data": "Types of data needed"
        }}
    ],
    "practical_gaps": [
        {{
            "gap": "Application or implementation gap",
            "theory_practice_divide": "How theory doesn't translate to practice",
            "real_world_needs": "Practical problems needing solutions"
        }}
    ],
    "interdisciplinary_opportunities": [
        {{
            "opportunity": "Cross-disciplinary research opportunity",
            "fields_involved": ["Field 1", "Field 2"],
            "potential_contribution": "What this could add",
            "challenges": "Potential difficulties"
        }}
    ],
    "research_questions": [
        {{
            "question": "Specific research question addressing a gap",
            "gap_addressed": "Which gap this targets",
            "feasibility": "How feasible this research would be",
            "priority": "high/medium/low"
        }}
    ],
    "innovation_opportunities": [
        "Areas where novel approaches could make breakthroughs"
    ],
    "funding_priorities": [
        "Research areas likely to attract funding"
    ]
}}

Prioritize gaps that offer the highest potential impact and feasibility.""",
            variables=["domain", "literature_summary", "focus_area"],
            max_tokens=2000,
            temperature=0.4
        )

        self.logger.info("Initialized research prompt templates")

    def get_template(self, prompt_type: PromptType) -> PromptTemplate:
        """
        Get a prompt template by type.

        Args:
            prompt_type: Type of prompt template to retrieve

        Returns:
            The requested prompt template

        Raises:
            ValueError: If template type not found
        """
        if prompt_type not in self.templates:
            raise ValueError(f"Template not found for type: {prompt_type}")

        return self.templates[prompt_type]

    def format_prompt(
        self,
        prompt_type: PromptType,
        variables: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Format a prompt template with provided variables.

        Args:
            prompt_type: Type of prompt template
            variables: Dictionary of variables to substitute

        Returns:
            Dictionary containing formatted prompt and metadata
        """
        template = self.get_template(prompt_type)

        # Validate required variables
        missing_vars = set(template.variables) - set(variables.keys())
        if missing_vars:
            raise ValueError(f"Missing required variables: {missing_vars}")

        # Handle optional variables with defaults
        formatted_vars = variables.copy()

        # Add default values for common optional variables
        if 'focus_areas_prompt' not in formatted_vars:
            focus_areas = formatted_vars.get('focus_areas', [])
            if focus_areas:
                formatted_vars['focus_areas_prompt'] = f"Focus Areas: {', '.join(focus_areas)}"
            else:
                formatted_vars['focus_areas_prompt'] = ""

        if 'additional_docs' not in formatted_vars:
            formatted_vars['additional_docs'] = ""

        # Format the template
        try:
            formatted_prompt = template.template.format(**formatted_vars)
        except KeyError as e:
            raise ValueError(f"Template formatting failed: missing variable {e}")

        return {
            "prompt": formatted_prompt,
            "system_message": template.system_message,
            "max_tokens": template.max_tokens,
            "temperature": template.temperature,
            "output_format": template.output_format,
            "chain_of_thought": template.chain_of_thought
        }

    def get_research_question_prompt(
        self,
        topic: str,
        context: Optional[str] = None,
        existing_research: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate a specialized prompt for research question generation.

        Args:
            topic: Research topic
            context: Additional context
            existing_research: Summary of existing research

        Returns:
            Formatted prompt for research question generation
        """
        context_text = f"\nContext: {context}" if context else ""
        existing_text = f"\nExisting Research:\n{existing_research}" if existing_research else ""

        prompt = f"""Generate high-quality research questions for the following topic.

Topic: {topic}{context_text}{existing_text}

Generate 5-10 specific, actionable research questions that could advance knowledge in this area.
Consider different types of questions:
- Descriptive questions (What?)
- Explanatory questions (Why/How?)
- Predictive questions (What will happen?)
- Prescriptive questions (What should be done?)

Format as JSON array:
["Research question 1", "Research question 2", ...]

Ensure questions are:
- Specific and focused
- Feasible to research
- Significant to the field
- Original and non-trivial"""

        return {
            "prompt": prompt,
            "system_message": "You are a research design expert specialized in formulating impactful research questions.",
            "max_tokens": 800,
            "temperature": 0.6,
            "output_format": "json"
        }

    def list_templates(self) -> List[Dict[str, Any]]:
        """
        List all available prompt templates.

        Returns:
            List of template information
        """
        return [
            {
                "name": template.name,
                "type": template.prompt_type.value,
                "variables": template.variables,
                "output_format": template.output_format,
                "chain_of_thought": template.chain_of_thought
            }
            for template in self.templates.values()
        ]

    def validate_output(self, output: str, expected_format: str) -> Dict[str, Any]:
        """
        Validate and parse LLM output according to expected format.

        Args:
            output: Raw LLM output
            expected_format: Expected format (json, text, etc.)

        Returns:
            Parsed and validated output
        """
        if expected_format == "json":
            try:
                parsed = json.loads(output.strip())
                return {"success": True, "data": parsed, "format": "json"}
            except json.JSONDecodeError as e:
                self.logger.warning(f"JSON parsing failed: {e}")
                # Attempt to extract JSON from text
                return self._extract_json_from_text(output)

        return {"success": True, "data": output, "format": "text"}

    def _extract_json_from_text(self, text: str) -> Dict[str, Any]:
        """
        Attempt to extract JSON from mixed text output.

        Args:
            text: Text containing potential JSON

        Returns:
            Extraction result
        """
        # Look for JSON-like structures
        import re

        # Find content between { and }
        json_patterns = [
            r'\{.*\}',  # Simple object
            r'\[.*\]'   # Array
        ]

        for pattern in json_patterns:
            matches = re.findall(pattern, text, re.DOTALL)
            for match in matches:
                try:
                    parsed = json.loads(match)
                    return {"success": True, "data": parsed, "format": "extracted_json"}
                except json.JSONDecodeError:
                    continue

        # If no JSON found, return as text
        return {"success": False, "data": text, "format": "text", "error": "No valid JSON found"}