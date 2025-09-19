"""
Unit tests for the document processing service.
"""

import pytest
import tempfile
from pathlib import Path

from src.services.document import DocumentProcessor
from src.models.document import Document


@pytest.fixture
def document_processor():
    """Create document processor instance."""
    return DocumentProcessor()


@pytest.mark.asyncio
async def test_validate_document_valid_pdf(document_processor, sample_pdf_data):
    """Test document validation with valid PDF."""
    result = await document_processor.validate_document(
        sample_pdf_data,
        "test.pdf",
        "application/pdf"
    )

    assert result['valid'] is True
    assert result['mime_type'] == "application/pdf"
    assert result['file_size'] == len(sample_pdf_data)
    assert len(result['errors']) == 0


@pytest.mark.asyncio
async def test_validate_document_invalid_type(document_processor):
    """Test document validation with invalid file type."""
    data = b"invalid data"
    result = await document_processor.validate_document(
        data,
        "test.xyz",
        "application/xyz"
    )

    assert result['valid'] is False
    assert "Unsupported file type" in result['errors'][0]


@pytest.mark.asyncio
async def test_validate_document_too_large(document_processor):
    """Test document validation with file too large."""
    # Create data larger than max size
    large_data = b"x" * (55 * 1024 * 1024)  # 55MB (over limit)

    result = await document_processor.validate_document(
        large_data,
        "test.pdf",
        "application/pdf"
    )

    assert result['valid'] is False
    assert "exceeds maximum allowed size" in result['errors'][0]


@pytest.mark.asyncio
async def test_process_pdf_document(document_processor, test_session, sample_document, sample_pdf_data):
    """Test PDF document processing."""
    result = await document_processor.process_document(
        test_session,
        sample_document,
        sample_pdf_data
    )

    assert result['status'] == 'success'
    assert result['file_hash'] is not None
    assert result['chunks_created'] > 0
    assert sample_document.is_processed is True
    assert sample_document.processing_status == 'completed'


@pytest.mark.asyncio
async def test_process_text_document(document_processor, test_session):
    """Test text document processing."""
    # Create text document
    text_data = b"This is a test text document with multiple sentences. It contains research content for testing purposes."

    document = Document(
        title="Test Text Document",
        file_name="test.txt",
        mime_type="text/plain",
        document_type="research_paper",
        source="upload"
    )
    test_session.add(document)
    await test_session.commit()

    result = await document_processor.process_document(
        test_session,
        document,
        text_data
    )

    assert result['status'] == 'success'
    assert result['word_count'] > 0
    assert result['character_count'] == len(text_data.decode())
    assert document.is_processed is True


@pytest.mark.asyncio
async def test_get_supported_types(document_processor):
    """Test getting supported document types."""
    supported_types = await document_processor.get_supported_types()

    assert isinstance(supported_types, list)
    assert 'application/pdf' in supported_types
    assert 'text/plain' in supported_types


def test_determine_chunk_pages(document_processor):
    """Test chunk page determination."""
    pages = [
        {'page_number': 1, 'char_count': 100},
        {'page_number': 2, 'char_count': 150},
        {'page_number': 3, 'char_count': 200}
    ]

    # Test chunk in first page
    result = document_processor._determine_chunk_pages(10, 50, pages)
    assert result['start_page'] == 1
    assert result['end_page'] == 1

    # Test chunk spanning multiple pages
    result = document_processor._determine_chunk_pages(90, 160, pages)
    assert result['start_page'] == 1
    assert result['end_page'] == 2


@pytest.mark.asyncio
async def test_process_document_error_handling(document_processor, test_session):
    """Test error handling in document processing."""
    # Create document with invalid data
    document = Document(
        title="Invalid Document",
        file_name="invalid.pdf",
        mime_type="application/pdf",
        document_type="research_paper",
        source="upload"
    )
    test_session.add(document)
    await test_session.commit()

    invalid_data = b"This is not a valid PDF"

    with pytest.raises(Exception):
        await document_processor.process_document(
            test_session,
            document,
            invalid_data
        )

    # Check that error status is recorded
    await test_session.refresh(document)
    assert document.processing_status == 'failed'
    assert document.processing_error is not None