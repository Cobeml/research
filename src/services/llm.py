"""
LLM service for text generation and analysis using Qwen3 models.

This module provides functionality for running inference with Qwen3 models
using vLLM for production deployment and optimized performance.
"""

import asyncio
from typing import List, Dict, Any, Optional, AsyncGenerator
import json

from src.core.config import settings
from src.core.logging import LoggingMixin
from src.utils.monitoring import track_llm_inference
from src.services.prompt_templates import PromptTemplateService, PromptType


class LLMService(LoggingMixin):
    """
    Service for LLM inference using Qwen3 models with vLLM.

    Provides text generation, summarization, and analysis capabilities
    optimized for research document processing.
    """

    def __init__(self):
        """Initialize the LLM service."""
        self.model = None
        self.tokenizer = None
        self.model_name = settings.MODEL_NAME
        self.max_model_len = settings.VLLM_MAX_MODEL_LEN
        self.gpu_memory_utilization = settings.VLLM_GPU_MEMORY_UTILIZATION

        # Initialize prompt template service
        self.prompt_service = PromptTemplateService()

    async def initialize(self) -> None:
        """
        Initialize the LLM model and tokenizer.

        Sets up vLLM engine for optimized inference.
        """
        self.logger.info(f"Initializing LLM model: {self.model_name}")

        try:
            # Import vLLM components
            from vllm import LLM, SamplingParams
            from transformers import AutoTokenizer

            # Initialize tokenizer
            self.tokenizer = await asyncio.get_event_loop().run_in_executor(
                None, self._load_tokenizer
            )

            # Initialize vLLM engine
            self.model = await asyncio.get_event_loop().run_in_executor(
                None, self._load_vllm_model
            )

            # Store SamplingParams class for later use
            self.SamplingParams = SamplingParams

            self.logger.info("LLM model initialized successfully")

        except Exception as e:
            self.logger.error(f"Failed to initialize LLM model: {e}")
            raise

    def _load_tokenizer(self):
        """Load the tokenizer."""
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True
        )

    def _load_vllm_model(self):
        """Load the vLLM model."""
        from vllm import LLM

        return LLM(
            model=self.model_name,
            tensor_parallel_size=1,  # Adjust based on GPU setup
            gpu_memory_utilization=self.gpu_memory_utilization,
            max_model_len=self.max_model_len,
            trust_remote_code=True,
            quantization=settings.MODEL_QUANTIZATION if settings.MODEL_QUANTIZATION != "none" else None
        )

    @track_llm_inference(settings.MODEL_NAME)
    async def generate_text(
        self,
        prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop_sequences: Optional[List[str]] = None
    ) -> str:
        """
        Generate text using the LLM.

        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            stop_sequences: Stop sequences for generation

        Returns:
            Generated text
        """
        if not self.model:
            raise RuntimeError("LLM model not initialized")

        self.logger.info(f"Generating text for prompt length: {len(prompt)}")

        try:
            # Create sampling parameters
            sampling_params = self.SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop_sequences or []
            )

            # Generate text in executor to avoid blocking
            outputs = await asyncio.get_event_loop().run_in_executor(
                None, self._generate_sync, [prompt], sampling_params
            )

            generated_text = outputs[0].outputs[0].text

            self.logger.info(f"Generated text length: {len(generated_text)}")
            return generated_text

        except Exception as e:
            self.logger.error(f"Failed to generate text: {e}")
            raise

    def _generate_sync(self, prompts, sampling_params):
        """Synchronous text generation."""
        return self.model.generate(prompts, sampling_params)

    async def summarize_document(
        self,
        text: str,
        max_length: int = 500,
        focus_areas: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Generate a structured summary of a research document.

        Args:
            text: Document text to summarize
            max_length: Maximum length of summary
            focus_areas: Specific areas to focus on

        Returns:
            Dictionary with structured summary components
        """
        focus_prompt = ""
        if focus_areas:
            focus_prompt = f"Pay special attention to: {', '.join(focus_areas)}. "

        prompt = f"""Please provide a structured summary of the following research document. {focus_prompt}

Document:
{text}

Please provide your response in JSON format with the following structure:
{{
    "main_findings": "Key findings and results",
    "methodology": "Research methodology used",
    "contributions": "Main contributions to the field",
    "limitations": "Study limitations",
    "implications": "Implications and future work"
}}

Summary:"""

        response = await self.generate_text(
            prompt,
            max_tokens=max_length,
            temperature=0.3  # Lower temperature for more focused summaries
        )

        try:
            # Parse JSON response
            summary = json.loads(response)
            return summary
        except json.JSONDecodeError:
            # Fallback to plain text if JSON parsing fails
            return {"summary": response}

    async def extract_insights(
        self,
        text: str,
        context: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Extract key insights and research questions from text.

        Args:
            text: Text to analyze
            context: Additional context for analysis

        Returns:
            Dictionary with extracted insights
        """
        context_prompt = f"Context: {context}\n\n" if context else ""

        prompt = f"""Analyze the following research text and extract key insights.

{context_prompt}Text:
{text}

Please provide your analysis in JSON format with:
{{
    "key_insights": ["insight 1", "insight 2", ...],
    "research_questions": ["question 1", "question 2", ...],
    "concepts": ["concept 1", "concept 2", ...],
    "potential_gaps": ["gap 1", "gap 2", ...],
    "connections": ["connection 1", "connection 2", ...]
}}

Analysis:"""

        response = await self.generate_text(
            prompt,
            max_tokens=1500,
            temperature=0.5
        )

        try:
            insights = json.loads(response)
            return insights
        except json.JSONDecodeError:
            return {"insights": response}

    async def compare_documents(
        self,
        doc1_summary: str,
        doc2_summary: str
    ) -> Dict[str, Any]:
        """
        Compare two documents and identify relationships.

        Args:
            doc1_summary: Summary of first document
            doc2_summary: Summary of second document

        Returns:
            Dictionary with comparison results
        """
        prompt = f"""Compare these two research documents and identify relationships between them.

Document 1 Summary:
{doc1_summary}

Document 2 Summary:
{doc2_summary}

Please provide your analysis in JSON format with:
{{
    "similarities": ["similarity 1", "similarity 2", ...],
    "differences": ["difference 1", "difference 2", ...],
    "contradictions": ["contradiction 1", "contradiction 2", ...],
    "complementary_aspects": ["aspect 1", "aspect 2", ...],
    "research_gaps": ["gap 1", "gap 2", ...]
}}

Comparison:"""

        response = await self.generate_text(
            prompt,
            max_tokens=1000,
            temperature=0.4
        )

        try:
            comparison = json.loads(response)
            return comparison
        except json.JSONDecodeError:
            return {"comparison": response}

    async def generate_research_questions(
        self,
        topic: str,
        existing_research: Optional[str] = None
    ) -> List[str]:
        """
        Generate research questions for a given topic.

        Args:
            topic: Research topic
            existing_research: Summary of existing research

        Returns:
            List of research questions
        """
        existing_prompt = f"Existing research:\n{existing_research}\n\n" if existing_research else ""

        prompt = f"""Generate thoughtful research questions for the following topic.

Topic: {topic}

{existing_prompt}Please provide 5-10 specific, actionable research questions that could advance knowledge in this area. Format as a JSON list:

["question 1", "question 2", ...]

Research Questions:"""

        response = await self.generate_text(
            prompt,
            max_tokens=800,
            temperature=0.6
        )

        try:
            questions = json.loads(response)
            return questions if isinstance(questions, list) else [response]
        except json.JSONDecodeError:
            # Parse manually if JSON fails
            lines = response.strip().split('\n')
            questions = [line.strip('- "\'').strip() for line in lines if line.strip()]
            return questions[:10]  # Limit to 10 questions

    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text using the model's tokenizer.

        Args:
            text: Text to count tokens for

        Returns:
            Number of tokens
        """
        if not self.tokenizer:
            raise RuntimeError("Tokenizer not initialized")

        return len(self.tokenizer.encode(text))

    async def analyze_with_template(
        self,
        prompt_type: PromptType,
        variables: Dict[str, Any],
        custom_params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Perform analysis using a structured prompt template.

        Args:
            prompt_type: Type of analysis to perform
            variables: Variables to substitute in the template
            custom_params: Optional custom generation parameters

        Returns:
            Dictionary with analysis results and metadata
        """
        if not self.model:
            raise RuntimeError("LLM model not initialized")

        self.logger.info(f"Performing {prompt_type.value} analysis")

        try:
            # Format the prompt using template service
            prompt_data = self.prompt_service.format_prompt(prompt_type, variables)

            # Use template parameters or custom ones
            params = {
                "max_tokens": prompt_data["max_tokens"],
                "temperature": prompt_data["temperature"]
            }
            if custom_params:
                params.update(custom_params)

            # Construct full prompt with system message
            full_prompt = prompt_data["prompt"]
            if prompt_data.get("system_message"):
                full_prompt = f"System: {prompt_data['system_message']}\n\n{full_prompt}"

            # Generate response
            response = await self.generate_text(
                prompt=full_prompt,
                **params
            )

            # Validate and parse output
            validation_result = self.prompt_service.validate_output(
                response, prompt_data["output_format"]
            )

            return {
                "prompt_type": prompt_type.value,
                "success": validation_result["success"],
                "data": validation_result["data"],
                "format": validation_result["format"],
                "chain_of_thought": prompt_data.get("chain_of_thought", False),
                "raw_response": response,
                "error": validation_result.get("error")
            }

        except Exception as e:
            self.logger.error(f"Template analysis failed: {e}")
            return {
                "prompt_type": prompt_type.value,
                "success": False,
                "error": str(e),
                "data": None
            }

    async def analyze_document_comprehensive(
        self,
        title: str,
        content: str,
        document_type: str = "research_paper",
        focus_areas: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Perform comprehensive document analysis using structured templates.

        Args:
            title: Document title
            content: Document content
            document_type: Type of document
            focus_areas: Specific areas to focus analysis on

        Returns:
            Comprehensive analysis results
        """
        variables = {
            "title": title,
            "content": content,
            "document_type": document_type,
            "focus_areas": focus_areas or []
        }

        return await self.analyze_with_template(
            PromptType.DOCUMENT_SUMMARY,
            variables
        )

    async def extract_insights_structured(
        self,
        content: str,
        context: str = "",
        section_type: str = "content"
    ) -> Dict[str, Any]:
        """
        Extract structured insights from content.

        Args:
            content: Content to analyze
            context: Additional context
            section_type: Type of content section

        Returns:
            Structured insights
        """
        variables = {
            "content": content,
            "context": context,
            "section_type": section_type
        }

        return await self.analyze_with_template(
            PromptType.INSIGHT_EXTRACTION,
            variables
        )

    async def analyze_methodology(
        self,
        content: str,
        domain: str = "general",
        study_type: str = "unknown"
    ) -> Dict[str, Any]:
        """
        Analyze research methodology using structured template.

        Args:
            content: Methodology content
            domain: Research domain
            study_type: Type of study

        Returns:
            Methodology analysis
        """
        variables = {
            "content": content,
            "domain": domain,
            "study_type": study_type
        }

        return await self.analyze_with_template(
            PromptType.METHODOLOGY_ANALYSIS,
            variables
        )

    async def perform_chain_of_thought_analysis(
        self,
        question: str,
        information: str,
        context: str = ""
    ) -> Dict[str, Any]:
        """
        Perform step-by-step chain-of-thought reasoning.

        Args:
            question: Research question to analyze
            information: Available information
            context: Additional context

        Returns:
            Chain-of-thought analysis results
        """
        variables = {
            "question": question,
            "information": information,
            "context": context
        }

        return await self.analyze_with_template(
            PromptType.CHAIN_OF_THOUGHT,
            variables,
            custom_params={"temperature": 0.4}  # Slightly higher for reasoning
        )

    async def compare_documents_structured(
        self,
        doc1_title: str,
        doc1_summary: str,
        doc2_title: str,
        doc2_summary: str,
        additional_docs: str = ""
    ) -> Dict[str, Any]:
        """
        Compare multiple documents using structured analysis.

        Args:
            doc1_title: Title of first document
            doc1_summary: Summary of first document
            doc2_title: Title of second document
            doc2_summary: Summary of second document
            additional_docs: Additional documents to include

        Returns:
            Document comparison results
        """
        variables = {
            "doc1_title": doc1_title,
            "doc1_summary": doc1_summary,
            "doc2_title": doc2_title,
            "doc2_summary": doc2_summary,
            "additional_docs": additional_docs
        }

        return await self.analyze_with_template(
            PromptType.DOCUMENT_COMPARISON,
            variables
        )

    async def identify_research_gaps(
        self,
        domain: str,
        literature_summary: str,
        focus_area: str = ""
    ) -> Dict[str, Any]:
        """
        Identify research gaps and opportunities.

        Args:
            domain: Research domain
            literature_summary: Summary of current literature
            focus_area: Specific focus area

        Returns:
            Research gap analysis
        """
        variables = {
            "domain": domain,
            "literature_summary": literature_summary,
            "focus_area": focus_area
        }

        return await self.analyze_with_template(
            PromptType.GAP_ANALYSIS,
            variables
        )

    async def generate_research_questions_structured(
        self,
        topic: str,
        context: Optional[str] = None,
        existing_research: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate research questions using structured prompts.

        Args:
            topic: Research topic
            context: Additional context
            existing_research: Summary of existing research

        Returns:
            Generated research questions with metadata
        """
        prompt_data = self.prompt_service.get_research_question_prompt(
            topic=topic,
            context=context,
            existing_research=existing_research
        )

        # Construct full prompt
        full_prompt = prompt_data["prompt"]
        if prompt_data.get("system_message"):
            full_prompt = f"System: {prompt_data['system_message']}\n\n{full_prompt}"

        try:
            response = await self.generate_text(
                prompt=full_prompt,
                max_tokens=prompt_data["max_tokens"],
                temperature=prompt_data["temperature"]
            )

            # Validate and parse output
            validation_result = self.prompt_service.validate_output(
                response, prompt_data["output_format"]
            )

            return {
                "success": validation_result["success"],
                "questions": validation_result["data"] if validation_result["success"] else [],
                "raw_response": response,
                "error": validation_result.get("error")
            }

        except Exception as e:
            self.logger.error(f"Research question generation failed: {e}")
            return {
                "success": False,
                "questions": [],
                "error": str(e)
            }

    def get_available_templates(self) -> List[Dict[str, Any]]:
        """
        Get list of available prompt templates.

        Returns:
            List of template information
        """
        return self.prompt_service.list_templates()

    async def cleanup(self) -> None:
        """Clean up resources."""
        if self.model:
            # vLLM cleanup would go here
            self.model = None

        self.tokenizer = None
        self.logger.info("LLM service cleaned up")