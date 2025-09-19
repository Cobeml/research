"""
Document processing service for the Local AI Research Assistant.

This module provides functionality for processing various document formats,
extracting text, and preparing documents for analysis and embedding generation.
"""

import asyncio
import hashlib
import mimetypes
import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
import tempfile

import fitz  # PyMuPDF
import aiofiles
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from src.core.config import settings
from src.core.logging import LoggingMixin
from src.models.document import Document, DocumentChunk, DocumentMetadata
from src.utils.monitoring import track_document_processing
from src.utils.text_analysis import StructureDetector, ContextEnricher, SectionType


class DocumentProcessor(LoggingMixin):
    """
    Service for processing documents including PDF parsing, text extraction,
    and chunking for further analysis.
    """

    def __init__(self):
        """Initialize the document processor."""
        self.supported_types = {
            'application/pdf': self._process_pdf,
            'text/plain': self._process_text,
            'text/html': self._process_html,
        }

        # Create necessary directories
        self.temp_dir = Path(settings.TEMP_DIR)
        self.processed_dir = Path(settings.PROCESSED_DIR)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        # Initialize text analysis components
        self.structure_detector = StructureDetector()
        self.context_enricher = ContextEnricher()

    @track_document_processing("pdf")
    async def process_document(
        self,
        db: AsyncSession,
        document: Document,
        file_data: Optional[bytes] = None
    ) -> Dict[str, Any]:
        """
        Process a document and extract content for analysis.

        Args:
            db: Database session
            document: Document model instance
            file_data: Raw file data (if not stored in file_path)

        Returns:
            Dictionary with processing results and statistics
        """
        self.logger.info(f"Processing document: {document.id}")

        try:
            # Update processing status
            document.processing_status = "processing"
            await db.commit()

            # Get file data
            if file_data is None and document.file_path:
                async with aiofiles.open(document.file_path, 'rb') as f:
                    file_data = await f.read()
            elif file_data is None:
                raise ValueError("No file data provided and no file path available")

            # Calculate file hash for integrity
            file_hash = hashlib.sha256(file_data).hexdigest()
            document.file_hash = file_hash
            document.file_size = len(file_data)

            # Determine MIME type
            if not document.mime_type:
                document.mime_type, _ = mimetypes.guess_type(document.file_name)

            # Process based on file type
            processor = self.supported_types.get(document.mime_type)
            if not processor:
                raise ValueError(f"Unsupported file type: {document.mime_type}")

            # Extract content
            processing_result = await processor(file_data, document)

            # Detect document structure
            document_sections = self.structure_detector.detect_document_structure(
                processing_result['full_text']
            )

            # Create document chunks with context enrichment
            chunks_created = await self._create_document_chunks(
                db, document, processing_result, document_sections
            )

            # Create/update metadata
            await self._create_document_metadata(db, document, processing_result)

            # Update document status
            document.is_processed = True
            document.processing_status = "completed"
            document.word_count = processing_result.get('word_count', 0)
            document.character_count = processing_result.get('character_count', 0)
            document.page_count = processing_result.get('page_count', 0)
            document.processed_at = asyncio.get_event_loop().time()

            await db.commit()

            result = {
                "status": "success",
                "chunks_created": chunks_created,
                "word_count": document.word_count,
                "character_count": document.character_count,
                "page_count": document.page_count,
                "file_hash": file_hash
            }

            self.logger.info(f"Document processed successfully: {document.id}")
            return result

        except Exception as e:
            # Update error status
            document.processing_status = "failed"
            document.processing_error = str(e)
            await db.commit()

            self.logger.error(f"Document processing failed for {document.id}: {e}")
            raise

    async def _process_pdf(
        self,
        file_data: bytes,
        document: Document
    ) -> Dict[str, Any]:
        """
        Process a PDF document using PyMuPDF.

        Args:
            file_data: Raw PDF data
            document: Document model instance

        Returns:
            Processing results with extracted content
        """
        self.logger.info(f"Processing PDF: {document.file_name}")

        # Create temporary file for PyMuPDF
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as temp_file:
            temp_file.write(file_data)
            temp_path = temp_file.name

        try:
            # Open PDF with PyMuPDF
            pdf_doc = fitz.open(temp_path)

            # Extract metadata
            metadata = pdf_doc.metadata
            page_count = len(pdf_doc)

            # Extract text content by page
            pages = []
            full_text = ""
            total_chars = 0

            for page_num in range(page_count):
                page = pdf_doc[page_num]

                # Extract text
                text = page.get_text()
                pages.append({
                    'page_number': page_num + 1,
                    'text': text,
                    'char_count': len(text),
                    'bbox': page.rect,  # Page bounding box
                })

                full_text += text + "\n"
                total_chars += len(text)

            # Extract images and figures (basic detection)
            figures = []
            tables = []  # Placeholder for table detection

            for page_num in range(page_count):
                page = pdf_doc[page_num]

                # Get images
                image_list = page.get_images()
                for img_index, img in enumerate(image_list):
                    figures.append({
                        'page': page_num + 1,
                        'index': img_index,
                        'bbox': page.get_image_bbox(img),
                        'type': 'image'
                    })

            pdf_doc.close()

            # Calculate statistics
            word_count = len(full_text.split())

            result = {
                'full_text': full_text,
                'pages': pages,
                'metadata': {
                    'pdf_metadata': metadata,
                    'figures': figures,
                    'tables': tables,
                },
                'page_count': page_count,
                'word_count': word_count,
                'character_count': total_chars,
                'content_type': 'pdf'
            }

            self.logger.info(
                f"PDF processed: {page_count} pages, {word_count} words, "
                f"{len(figures)} figures"
            )

            return result

        finally:
            # Clean up temporary file
            try:
                os.unlink(temp_path)
            except OSError:
                pass

    async def _process_text(
        self,
        file_data: bytes,
        document: Document
    ) -> Dict[str, Any]:
        """
        Process a plain text document.

        Args:
            file_data: Raw text data
            document: Document model instance

        Returns:
            Processing results with extracted content
        """
        self.logger.info(f"Processing text file: {document.file_name}")

        # Decode text
        try:
            text = file_data.decode('utf-8')
        except UnicodeDecodeError:
            try:
                text = file_data.decode('latin-1')
            except UnicodeDecodeError:
                text = file_data.decode('utf-8', errors='ignore')

        # Calculate statistics
        word_count = len(text.split())
        character_count = len(text)

        # Split into logical sections (simple paragraph-based)
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]

        result = {
            'full_text': text,
            'pages': [{
                'page_number': 1,
                'text': text,
                'char_count': character_count
            }],
            'paragraphs': paragraphs,
            'metadata': {
                'encoding': 'utf-8',
                'paragraph_count': len(paragraphs)
            },
            'page_count': 1,
            'word_count': word_count,
            'character_count': character_count,
            'content_type': 'text'
        }

        self.logger.info(f"Text processed: {word_count} words, {len(paragraphs)} paragraphs")
        return result

    async def _process_html(
        self,
        file_data: bytes,
        document: Document
    ) -> Dict[str, Any]:
        """
        Process an HTML document.

        Args:
            file_data: Raw HTML data
            document: Document model instance

        Returns:
            Processing results with extracted content
        """
        self.logger.info(f"Processing HTML file: {document.file_name}")

        try:
            from bs4 import BeautifulSoup
        except ImportError:
            raise ImportError("BeautifulSoup4 is required for HTML processing")

        # Decode HTML
        try:
            html_content = file_data.decode('utf-8')
        except UnicodeDecodeError:
            html_content = file_data.decode('latin-1', errors='ignore')

        # Parse HTML
        soup = BeautifulSoup(html_content, 'html.parser')

        # Extract text content
        text = soup.get_text(separator='\n', strip=True)

        # Extract metadata
        title = soup.find('title')
        title_text = title.get_text() if title else document.file_name

        # Extract structured content
        headers = [h.get_text().strip() for h in soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6'])]
        paragraphs = [p.get_text().strip() for p in soup.find_all('p') if p.get_text().strip()]

        # Calculate statistics
        word_count = len(text.split())
        character_count = len(text)

        result = {
            'full_text': text,
            'pages': [{
                'page_number': 1,
                'text': text,
                'char_count': character_count
            }],
            'metadata': {
                'title': title_text,
                'headers': headers,
                'paragraph_count': len(paragraphs),
                'html_structure': {
                    'header_count': len(headers),
                    'paragraph_count': len(paragraphs)
                }
            },
            'page_count': 1,
            'word_count': word_count,
            'character_count': character_count,
            'content_type': 'html'
        }

        self.logger.info(f"HTML processed: {word_count} words, {len(headers)} headers")
        return result

    async def _create_document_chunks(
        self,
        db: AsyncSession,
        document: Document,
        processing_result: Dict[str, Any],
        document_sections: List = None
    ) -> int:
        """
        Create document chunks from processed content with context enrichment.

        Args:
            db: Database session
            document: Document model
            processing_result: Results from document processing
            document_sections: Detected document structure

        Returns:
            Number of chunks created
        """
        full_text = processing_result['full_text']
        pages = processing_result.get('pages', [])

        # Enhanced chunking strategy with structure awareness
        chunk_size = settings.CHUNK_SIZE
        chunk_overlap = settings.CHUNK_OVERLAP

        chunks_created = 0
        chunk_index = 0
        chunks_data = []  # Store chunk data for context enrichment

        # Create chunks from full text with structure awareness
        if document_sections:
            # Structure-aware chunking
            chunks_data = await self._create_structure_aware_chunks(
                full_text, document_sections, chunk_size, chunk_overlap
            )
        else:
            # Fallback to sliding window chunking
            chunks_data = await self._create_sliding_window_chunks(
                full_text, chunk_size, chunk_overlap
            )

        # Enrich chunks with context
        if document_sections:
            enriched_contexts = self.context_enricher.enrich_chunk_context(
                chunks_data, document_sections, full_text
            )
        else:
            enriched_contexts = [None] * len(chunks_data)

        # Create database records with enriched context
        for i, (chunk_data, context) in enumerate(zip(chunks_data, enriched_contexts)):
            # Determine which page(s) this chunk spans
            chunk_pages = self._determine_chunk_pages(
                chunk_data['start_char'], chunk_data['end_char'], pages
            )

            # Determine section information
            section_title = None
            chunk_type = "content"

            if context:
                section_title = context.section_title
                if context.section_type:
                    chunk_type = context.section_type.value

            chunk = DocumentChunk(
                document_id=document.id,
                chunk_index=chunk_index,
                content=chunk_data['content'],
                content_length=len(chunk_data['content']),
                start_char=chunk_data['start_char'],
                end_char=chunk_data['end_char'],
                start_page=chunk_pages.get('start_page'),
                end_page=chunk_pages.get('end_page'),
                section_title=section_title,
                chunk_type=chunk_type,
                chunking_method="structure_aware" if document_sections else "sliding_window",
                chunk_overlap=chunk_overlap,
                word_count=len(chunk_data['content'].split()),
                sentence_count=chunk_data['content'].count('.') + chunk_data['content'].count('!') + chunk_data['content'].count('?')
            )

            db.add(chunk)
            chunks_created += 1
            chunk_index += 1

        await db.commit()
        self.logger.info(f"Created {chunks_created} chunks for document {document.id}")
        return chunks_created

    def _determine_chunk_pages(
        self,
        start_char: int,
        end_char: int,
        pages: List[Dict[str, Any]]
    ) -> Dict[str, Optional[int]]:
        """
        Determine which pages a chunk spans based on character positions.

        Args:
            start_char: Starting character position
            end_char: Ending character position
            pages: List of page data with character positions

        Returns:
            Dictionary with start_page and end_page
        """
        start_page = None
        end_page = None
        current_pos = 0

        for page in pages:
            page_start = current_pos
            page_end = current_pos + page['char_count']

            # Check if chunk starts in this page
            if start_page is None and start_char >= page_start and start_char < page_end:
                start_page = page['page_number']

            # Check if chunk ends in this page
            if end_char >= page_start and end_char <= page_end:
                end_page = page['page_number']

            current_pos = page_end + 1  # +1 for page break

        return {'start_page': start_page, 'end_page': end_page}

    async def _create_structure_aware_chunks(
        self,
        full_text: str,
        document_sections: List,
        chunk_size: int,
        chunk_overlap: int
    ) -> List[Dict[str, Any]]:
        """
        Create chunks that respect document structure boundaries.

        Args:
            full_text: Full document text
            document_sections: Detected document sections
            chunk_size: Maximum chunk size
            chunk_overlap: Overlap between chunks

        Returns:
            List of chunk data dictionaries
        """
        chunks_data = []

        for section in document_sections:
            section_text = section.content
            section_start = section.start_pos

            # Handle large sections by splitting them
            if len(section_text) > chunk_size:
                # Split section into sub-chunks while preserving structure
                section_chunks = await self._split_section_into_chunks(
                    section_text, section_start, chunk_size, chunk_overlap
                )
                chunks_data.extend(section_chunks)
            else:
                # Small section becomes a single chunk
                if section_text.strip():
                    chunks_data.append({
                        'content': section_text.strip(),
                        'start_char': section_start,
                        'end_char': section_start + len(section_text),
                        'section_type': section.section_type.value,
                        'section_title': section.title
                    })

            # Process subsections
            for subsection in section.subsections:
                subsection_text = subsection.content
                subsection_start = subsection.start_pos

                if len(subsection_text) > chunk_size:
                    subsection_chunks = await self._split_section_into_chunks(
                        subsection_text, subsection_start, chunk_size, chunk_overlap
                    )
                    chunks_data.extend(subsection_chunks)
                else:
                    if subsection_text.strip():
                        chunks_data.append({
                            'content': subsection_text.strip(),
                            'start_char': subsection_start,
                            'end_char': subsection_start + len(subsection_text),
                            'section_type': subsection.section_type.value,
                            'section_title': subsection.title
                        })

        # Sort chunks by position
        chunks_data.sort(key=lambda x: x['start_char'])
        return chunks_data

    async def _split_section_into_chunks(
        self,
        section_text: str,
        section_start: int,
        chunk_size: int,
        chunk_overlap: int
    ) -> List[Dict[str, Any]]:
        """Split a large section into smaller chunks."""
        chunks = []
        text_length = len(section_text)
        start_pos = 0

        while start_pos < text_length:
            end_pos = min(start_pos + chunk_size, text_length)

            # Try to break at sentence boundaries for better readability
            if end_pos < text_length:
                # Look for sentence endings
                for punct in ['. ', '! ', '? ']:
                    last_sentence = section_text.rfind(punct, start_pos, end_pos)
                    if last_sentence > start_pos:
                        end_pos = last_sentence + len(punct)
                        break
                else:
                    # Fallback to word boundary
                    last_space = section_text.rfind(' ', start_pos, end_pos)
                    if last_space > start_pos:
                        end_pos = last_space

            chunk_text = section_text[start_pos:end_pos].strip()

            if chunk_text:
                chunks.append({
                    'content': chunk_text,
                    'start_char': section_start + start_pos,
                    'end_char': section_start + end_pos,
                    'section_type': 'content',
                    'section_title': None
                })

            # Move to next chunk with overlap
            start_pos = max(start_pos + chunk_size - chunk_overlap, end_pos)

        return chunks

    async def _create_sliding_window_chunks(
        self,
        full_text: str,
        chunk_size: int,
        chunk_overlap: int
    ) -> List[Dict[str, Any]]:
        """
        Create chunks using sliding window approach (fallback method).

        Args:
            full_text: Full document text
            chunk_size: Maximum chunk size
            chunk_overlap: Overlap between chunks

        Returns:
            List of chunk data dictionaries
        """
        chunks_data = []
        text_length = len(full_text)
        start_pos = 0

        while start_pos < text_length:
            end_pos = min(start_pos + chunk_size, text_length)

            # Try to break at word boundary
            if end_pos < text_length:
                last_space = full_text.rfind(' ', start_pos, end_pos)
                if last_space > start_pos:
                    end_pos = last_space

            chunk_text = full_text[start_pos:end_pos].strip()

            if chunk_text:
                chunks_data.append({
                    'content': chunk_text,
                    'start_char': start_pos,
                    'end_char': end_pos,
                    'section_type': 'content',
                    'section_title': None
                })

            # Move to next chunk with overlap
            start_pos = max(start_pos + chunk_size - chunk_overlap, end_pos)

        return chunks_data

    async def _create_document_metadata(
        self,
        db: AsyncSession,
        document: Document,
        processing_result: Dict[str, Any]
    ) -> None:
        """
        Create or update document metadata from processing results.

        Args:
            db: Database session
            document: Document model
            processing_result: Results from document processing
        """
        # Check if metadata already exists
        result = await db.execute(
            select(DocumentMetadata).where(DocumentMetadata.document_id == document.id)
        )
        metadata = result.scalar_one_or_none()

        processing_metadata = processing_result.get('metadata', {})

        if not metadata:
            metadata = DocumentMetadata(
                document_id=document.id,
                figures=processing_metadata.get('figures'),
                tables=processing_metadata.get('tables'),
                custom_fields={
                    'processing_method': 'pymupdf' if processing_result['content_type'] == 'pdf' else 'text',
                    'content_type': processing_result['content_type'],
                    **processing_metadata
                }
            )
            db.add(metadata)
        else:
            # Update existing metadata
            metadata.figures = processing_metadata.get('figures')
            metadata.tables = processing_metadata.get('tables')
            if not metadata.custom_fields:
                metadata.custom_fields = {}
            metadata.custom_fields.update({
                'processing_method': 'pymupdf' if processing_result['content_type'] == 'pdf' else 'text',
                'content_type': processing_result['content_type'],
                **processing_metadata
            })

        await db.commit()

    async def get_supported_types(self) -> List[str]:
        """
        Get list of supported MIME types.

        Returns:
            List of supported MIME types
        """
        return list(self.supported_types.keys())

    async def validate_document(
        self,
        file_data: bytes,
        filename: str,
        mime_type: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Validate a document before processing.

        Args:
            file_data: Raw file data
            filename: Original filename
            mime_type: MIME type (optional, will be guessed if not provided)

        Returns:
            Validation results
        """
        # Determine MIME type
        if not mime_type:
            mime_type, _ = mimetypes.guess_type(filename)

        # Check file size
        file_size = len(file_data)
        max_size = settings.MAX_FILE_SIZE * 1024 * 1024  # Convert MB to bytes

        validation_result = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'file_size': file_size,
            'mime_type': mime_type
        }

        # Size validation
        if file_size > max_size:
            validation_result['valid'] = False
            validation_result['errors'].append(
                f"File size ({file_size / 1024 / 1024:.1f}MB) exceeds maximum "
                f"allowed size ({settings.MAX_FILE_SIZE}MB)"
            )

        # Type validation
        if mime_type not in self.supported_types:
            validation_result['valid'] = False
            validation_result['errors'].append(f"Unsupported file type: {mime_type}")

        # Basic content validation for PDFs
        if mime_type == 'application/pdf':
            if not file_data.startswith(b'%PDF-'):
                validation_result['valid'] = False
                validation_result['errors'].append("Invalid PDF file format")

        return validation_result