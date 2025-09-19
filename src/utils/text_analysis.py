"""
Advanced text analysis utilities for the Local AI Research Assistant.

This module provides functionality for document structure detection,
content analysis, and text processing optimization.
"""

import re
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum

from src.core.logging import LoggingMixin


class SectionType(Enum):
    """Enumeration of document section types."""
    TITLE = "title"
    ABSTRACT = "abstract"
    INTRODUCTION = "introduction"
    METHODOLOGY = "methodology"
    METHODS = "methods"
    RESULTS = "results"
    DISCUSSION = "discussion"
    CONCLUSION = "conclusion"
    REFERENCES = "references"
    ACKNOWLEDGMENTS = "acknowledgments"
    APPENDIX = "appendix"
    FIGURE_CAPTION = "figure_caption"
    TABLE_CAPTION = "table_caption"
    CONTENT = "content"
    HEADER = "header"
    FOOTER = "footer"


@dataclass
class DocumentSection:
    """Represents a section of a document."""
    section_type: SectionType
    title: str
    content: str
    start_pos: int
    end_pos: int
    level: int = 1  # Hierarchical level (1=main, 2=sub, etc.)
    subsections: List['DocumentSection'] = None

    def __post_init__(self):
        if self.subsections is None:
            self.subsections = []


@dataclass
class ChunkContext:
    """Context information for a document chunk."""
    chunk_index: int
    section_type: SectionType
    section_title: Optional[str]
    preceding_summary: Optional[str]
    following_summary: Optional[str]
    section_outline: List[str]
    key_concepts: List[str]
    relationships: List[str]


class StructureDetector(LoggingMixin):
    """
    Detects hierarchical structure in research documents.

    Specialized for academic papers with common sections like
    Introduction, Methods, Results, Discussion.
    """

    def __init__(self):
        """Initialize the structure detector."""
        # Common academic paper section patterns
        self.section_patterns = {
            SectionType.ABSTRACT: [
                r'\b(?:abstract|summary)\b',
                r'\n\s*abstract\s*\n',
                r'^\s*abstract\s*$'
            ],
            SectionType.INTRODUCTION: [
                r'\b(?:introduction|background)\b',
                r'^\s*1\.?\s*introduction',
                r'\n\s*introduction\s*\n'
            ],
            SectionType.METHODOLOGY: [
                r'\b(?:methodology|methods?|experimental\s+design)\b',
                r'^\s*2\.?\s*(?:methodology|methods)',
                r'\n\s*(?:methodology|methods)\s*\n'
            ],
            SectionType.RESULTS: [
                r'\b(?:results?|findings?)\b',
                r'^\s*3\.?\s*results',
                r'\n\s*results\s*\n'
            ],
            SectionType.DISCUSSION: [
                r'\b(?:discussion|analysis)\b',
                r'^\s*4\.?\s*discussion',
                r'\n\s*discussion\s*\n'
            ],
            SectionType.CONCLUSION: [
                r'\b(?:conclusion|conclusions?|concluding\s+remarks)\b',
                r'^\s*(?:5|6)\.?\s*conclusion',
                r'\n\s*conclusion\s*\n'
            ],
            SectionType.REFERENCES: [
                r'\b(?:references?|bibliography|citations?)\b',
                r'^\s*references?\s*$',
                r'\n\s*references?\s*\n'
            ]
        }

        # Header patterns for detecting subsections
        self.header_patterns = [
            r'^\s*(?:\d+\.)*\d+\.?\s+[A-Z][A-Za-z\s]+$',  # 1.1 Section Title
            r'^\s*[A-Z][A-Z\s]+$',  # ALL CAPS HEADERS
            r'^\s*[A-Z][A-Za-z\s]+:$',  # Title: format
            r'^\s*#{1,6}\s+[A-Za-z].*$'  # Markdown headers
        ]

    def detect_document_structure(self, text: str) -> List[DocumentSection]:
        """
        Detect the hierarchical structure of a document.

        Args:
            text: Full document text

        Returns:
            List of detected document sections
        """
        self.logger.info("Detecting document structure")

        sections = []
        lines = text.split('\n')
        current_pos = 0

        # First pass: detect major sections
        for section_type, patterns in self.section_patterns.items():
            for pattern in patterns:
                matches = list(re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE))
                for match in matches:
                    # Find the end of this section (start of next section or end of doc)
                    section_start = match.start()
                    section_end = self._find_section_end(text, section_start, section_type)

                    if section_end > section_start:
                        section_content = text[section_start:section_end].strip()

                        # Extract section title
                        title_match = re.search(r'^[^\n]*', section_content)
                        title = title_match.group(0).strip() if title_match else section_type.value

                        section = DocumentSection(
                            section_type=section_type,
                            title=title,
                            content=section_content,
                            start_pos=section_start,
                            end_pos=section_end,
                            level=1
                        )
                        sections.append(section)

        # Sort sections by position
        sections.sort(key=lambda x: x.start_pos)

        # Second pass: detect subsections within major sections
        for section in sections:
            subsections = self._detect_subsections(section.content, section.start_pos)
            section.subsections = subsections

        self.logger.info(f"Detected {len(sections)} major sections with subsections")
        return sections

    def _find_section_end(self, text: str, start_pos: int, section_type: SectionType) -> int:
        """Find where a section ends by looking for the next section."""
        # Look for the next major section after this one
        remaining_text = text[start_pos + 100:]  # Skip some chars to avoid finding the same section

        # Find the next section header
        for other_type, patterns in self.section_patterns.items():
            if other_type == section_type:
                continue

            for pattern in patterns:
                match = re.search(pattern, remaining_text, re.IGNORECASE | re.MULTILINE)
                if match:
                    return start_pos + 100 + match.start()

        # If no next section found, return end of document
        return len(text)

    def _detect_subsections(self, section_text: str, base_pos: int) -> List[DocumentSection]:
        """Detect subsections within a major section."""
        subsections = []
        lines = section_text.split('\n')

        for i, line in enumerate(lines):
            # Check if line matches header patterns
            for pattern in self.header_patterns:
                if re.match(pattern, line.strip()):
                    # Calculate position in original text
                    line_start = base_pos + sum(len(l) + 1 for l in lines[:i])

                    # Find end of subsection
                    subsection_end = self._find_next_header(lines[i+1:], i+1)
                    if subsection_end == -1:
                        subsection_end = len(lines)

                    line_end = base_pos + sum(len(l) + 1 for l in lines[:subsection_end])

                    # Extract subsection content
                    subsection_lines = lines[i:subsection_end]
                    content = '\n'.join(subsection_lines).strip()

                    if len(content) > 50:  # Only include substantial subsections
                        subsection = DocumentSection(
                            section_type=SectionType.CONTENT,
                            title=line.strip(),
                            content=content,
                            start_pos=line_start,
                            end_pos=line_end,
                            level=2
                        )
                        subsections.append(subsection)

                    break

        return subsections

    def _find_next_header(self, lines: List[str], start_idx: int) -> int:
        """Find the next header line."""
        for i, line in enumerate(lines):
            for pattern in self.header_patterns:
                if re.match(pattern, line.strip()):
                    return start_idx + i
        return -1


class ContextEnricher(LoggingMixin):
    """
    Enriches document chunks with contextual information.

    Provides neighboring summaries, section context, and relationship mapping.
    """

    def __init__(self):
        """Initialize the context enricher."""
        self.structure_detector = StructureDetector()

    def enrich_chunk_context(
        self,
        chunks: List[Dict[str, Any]],
        document_sections: List[DocumentSection],
        full_text: str
    ) -> List[ChunkContext]:
        """
        Enrich chunks with contextual information.

        Args:
            chunks: List of document chunks
            document_sections: Detected document structure
            full_text: Full document text

        Returns:
            List of enriched chunk contexts
        """
        self.logger.info(f"Enriching context for {len(chunks)} chunks")

        enriched_contexts = []

        for i, chunk in enumerate(chunks):
            # Determine which section this chunk belongs to
            chunk_section = self._find_chunk_section(chunk, document_sections)

            # Generate neighboring summaries
            preceding_summary = self._generate_preceding_summary(chunks, i)
            following_summary = self._generate_following_summary(chunks, i)

            # Create section outline
            section_outline = self._create_section_outline(document_sections)

            # Extract key concepts from chunk
            key_concepts = self._extract_key_concepts(chunk['content'])

            # Identify relationships with other chunks
            relationships = self._identify_relationships(chunk, chunks, i)

            context = ChunkContext(
                chunk_index=i,
                section_type=chunk_section.section_type if chunk_section else SectionType.CONTENT,
                section_title=chunk_section.title if chunk_section else None,
                preceding_summary=preceding_summary,
                following_summary=following_summary,
                section_outline=section_outline,
                key_concepts=key_concepts,
                relationships=relationships
            )

            enriched_contexts.append(context)

        self.logger.info("Context enrichment completed")
        return enriched_contexts

    def _find_chunk_section(
        self,
        chunk: Dict[str, Any],
        sections: List[DocumentSection]
    ) -> Optional[DocumentSection]:
        """Find which section a chunk belongs to."""
        chunk_start = chunk.get('start_char', 0)
        chunk_end = chunk.get('end_char', chunk_start + len(chunk['content']))

        for section in sections:
            if (chunk_start >= section.start_pos and
                chunk_end <= section.end_pos):
                return section

            # Check subsections
            for subsection in section.subsections:
                if (chunk_start >= subsection.start_pos and
                    chunk_end <= subsection.end_pos):
                    return subsection

        return None

    def _generate_preceding_summary(
        self,
        chunks: List[Dict[str, Any]],
        current_index: int
    ) -> Optional[str]:
        """Generate summary of preceding chunks."""
        if current_index == 0:
            return None

        # Look at previous 2-3 chunks for context
        start_idx = max(0, current_index - 3)
        preceding_chunks = chunks[start_idx:current_index]

        if not preceding_chunks:
            return None

        # Create a brief summary
        key_points = []
        for chunk in preceding_chunks:
            content = chunk['content']
            # Extract first sentence or first 100 characters
            first_sentence = re.split(r'[.!?]', content)[0]
            if len(first_sentence) > 100:
                first_sentence = first_sentence[:100] + "..."
            key_points.append(first_sentence.strip())

        return " → ".join(key_points)

    def _generate_following_summary(
        self,
        chunks: List[Dict[str, Any]],
        current_index: int
    ) -> Optional[str]:
        """Generate summary of following chunks."""
        if current_index >= len(chunks) - 1:
            return None

        # Look at next 2-3 chunks for context
        end_idx = min(len(chunks), current_index + 4)
        following_chunks = chunks[current_index + 1:end_idx]

        if not following_chunks:
            return None

        # Create a brief summary
        key_points = []
        for chunk in following_chunks:
            content = chunk['content']
            # Extract first sentence or first 100 characters
            first_sentence = re.split(r'[.!?]', content)[0]
            if len(first_sentence) > 100:
                first_sentence = first_sentence[:100] + "..."
            key_points.append(first_sentence.strip())

        return " → ".join(key_points)

    def _create_section_outline(self, sections: List[DocumentSection]) -> List[str]:
        """Create an outline of document sections."""
        outline = []
        for section in sections:
            outline.append(f"{section.section_type.value}: {section.title}")
            for subsection in section.subsections:
                outline.append(f"  - {subsection.title}")
        return outline

    def _extract_key_concepts(self, text: str) -> List[str]:
        """Extract key concepts from text using simple NLP techniques."""
        # For now, use simple keyword extraction
        # In a more advanced implementation, this could use NER or topic modeling

        # Common research terms and patterns
        concept_patterns = [
            r'\b[A-Z][a-z]+ [A-Z][a-z]+\b',  # Proper nouns (methods, theories)
            r'\b(?:analysis|method|approach|technique|algorithm|model|framework)\b',
            r'\b[a-z]+(?:tion|ness|ment|ity|ism)\b',  # Abstract concepts
        ]

        concepts = set()
        for pattern in concept_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            concepts.update(match.lower() for match in matches if len(match) > 3)

        # Remove common words
        stopwords = {
            'this', 'that', 'with', 'from', 'they', 'have', 'been', 'were',
            'said', 'each', 'which', 'their', 'time', 'will', 'about',
            'would', 'there', 'could', 'other', 'after', 'first', 'well',
            'also', 'more', 'very', 'what', 'when', 'where', 'much', 'how'
        }

        filtered_concepts = [c for c in concepts if c not in stopwords]
        return sorted(filtered_concepts)[:10]  # Return top 10

    def _identify_relationships(
        self,
        current_chunk: Dict[str, Any],
        all_chunks: List[Dict[str, Any]],
        current_index: int
    ) -> List[str]:
        """Identify relationships between current chunk and others."""
        relationships = []
        current_content = current_chunk['content'].lower()

        # Look for reference patterns
        if re.search(r'\b(?:as mentioned|as discussed|previously|above|below)\b', current_content):
            relationships.append("references_previous")

        if re.search(r'\b(?:next|following|subsequently|later|will discuss)\b', current_content):
            relationships.append("references_following")

        if re.search(r'\b(?:however|but|although|despite|contrary)\b', current_content):
            relationships.append("contrasts_with")

        if re.search(r'\b(?:similarly|likewise|also|additionally|furthermore)\b', current_content):
            relationships.append("supports")

        if re.search(r'\b(?:therefore|thus|consequently|as a result)\b', current_content):
            relationships.append("concludes_from")

        # Check for shared concepts with neighboring chunks
        current_concepts = set(self._extract_key_concepts(current_content))

        for i, other_chunk in enumerate(all_chunks):
            if abs(i - current_index) <= 2 and i != current_index:  # Check nearby chunks
                other_concepts = set(self._extract_key_concepts(other_chunk['content']))
                shared = current_concepts.intersection(other_concepts)
                if len(shared) >= 2:
                    relationships.append(f"shares_concepts_with_chunk_{i}")

        return relationships[:5]  # Limit to top 5 relationships