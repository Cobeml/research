"""
Pytest configuration and fixtures for the Local AI Research Assistant.

This module provides shared fixtures and configuration for testing.
"""

import asyncio
import tempfile
from pathlib import Path
from typing import AsyncGenerator, Generator
from uuid import uuid4

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.pool import StaticPool

from src.main import app
from src.models.database import Base, get_db
from src.models.document import Document, DocumentChunk
from src.models.zotero import ZoteroItem
from src.core.config import settings


# Override database URL for testing
TEST_DATABASE_URL = "sqlite+aiosqlite:///./test.db"


@pytest.fixture(scope="session")
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    """Create event loop for testing."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture
async def test_engine():
    """Create test database engine."""
    engine = create_async_engine(
        TEST_DATABASE_URL,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    yield engine

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)

    await engine.dispose()


@pytest_asyncio.fixture
async def test_session(test_engine) -> AsyncGenerator[AsyncSession, None]:
    """Create test database session."""
    async_session_maker = async_sessionmaker(
        test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    async with async_session_maker() as session:
        yield session


@pytest.fixture
def test_client(test_session) -> TestClient:
    """Create test client with database dependency override."""
    def override_get_db():
        return test_session

    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)
    yield client
    app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def async_client(test_session) -> AsyncGenerator[AsyncClient, None]:
    """Create async test client."""
    def override_get_db():
        return test_session

    app.dependency_overrides[get_db] = override_get_db

    async with AsyncClient(app=app, base_url="http://test") as client:
        yield client

    app.dependency_overrides.clear()


@pytest.fixture
def sample_pdf_data() -> bytes:
    """Create sample PDF data for testing."""
    # This is a minimal valid PDF structure
    pdf_content = b"""%PDF-1.4
1 0 obj
<<
/Type /Catalog
/Pages 2 0 R
>>
endobj
2 0 obj
<<
/Type /Pages
/Kids [3 0 R]
/Count 1
>>
endobj
3 0 obj
<<
/Type /Page
/Parent 2 0 R
/MediaBox [0 0 612 792]
/Contents 4 0 R
>>
endobj
4 0 obj
<<
/Length 44
>>
stream
BT
/F1 12 Tf
72 720 Td
(Hello World) Tj
ET
endstream
endobj
xref
0 5
0000000000 65535 f
0000000015 00000 n
0000000068 00000 n
0000000125 00000 n
0000000213 00000 n
trailer
<<
/Size 5
/Root 1 0 R
>>
startxref
308
%%EOF"""
    return pdf_content


@pytest.fixture
def sample_document_data() -> dict:
    """Create sample document data for testing."""
    return {
        "title": "Test Research Paper",
        "authors": [{"name": "Test Author", "role": "author"}],
        "publication_year": 2024,
        "doi": "10.1234/test.2024.001",
        "abstract": "This is a test abstract for a research paper.",
        "file_name": "test_paper.pdf",
        "mime_type": "application/pdf",
        "document_type": "research_paper",
        "source": "upload"
    }


@pytest_asyncio.fixture
async def sample_document(test_session: AsyncSession, sample_document_data: dict) -> Document:
    """Create a sample document in the database."""
    document = Document(**sample_document_data)
    test_session.add(document)
    await test_session.commit()
    await test_session.refresh(document)
    return document


@pytest_asyncio.fixture
async def sample_document_with_chunks(test_session: AsyncSession, sample_document: Document) -> Document:
    """Create a sample document with chunks."""
    # Add some chunks to the document
    for i in range(3):
        chunk = DocumentChunk(
            document_id=sample_document.id,
            chunk_index=i,
            content=f"This is test chunk {i} with some sample content.",
            content_length=50,
            chunk_type="content"
        )
        test_session.add(chunk)

    await test_session.commit()
    await test_session.refresh(sample_document)
    return sample_document


@pytest.fixture
def temp_file() -> Generator[Path, None, None]:
    """Create a temporary file for testing."""
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        temp_path = Path(tmp.name)

    yield temp_path

    # Cleanup
    if temp_path.exists():
        temp_path.unlink()


@pytest.fixture
def sample_zotero_item_data() -> dict:
    """Create sample Zotero item data."""
    return {
        "zotero_key": "TEST123",
        "zotero_version": 1,
        "item_type": "journal_article",
        "title": "Test Zotero Article",
        "creators": [{"creatorType": "author", "firstName": "John", "lastName": "Doe"}],
        "publication_title": "Test Journal",
        "publication_year": 2024,
        "doi": "10.1234/test.zotero.001",
        "abstract_note": "Test abstract from Zotero"
    }


@pytest_asyncio.fixture
async def sample_zotero_item(test_session: AsyncSession, sample_zotero_item_data: dict) -> ZoteroItem:
    """Create a sample Zotero item in the database."""
    zotero_item = ZoteroItem(**sample_zotero_item_data)
    test_session.add(zotero_item)
    await test_session.commit()
    await test_session.refresh(zotero_item)
    return zotero_item


class MockEmbeddingService:
    """Mock embedding service for testing."""

    async def initialize(self):
        pass

    async def generate_single_embedding(self, text: str):
        import numpy as np
        # Return a fixed-size mock embedding
        return np.random.random(384).astype(np.float32)

    async def generate_embeddings(self, texts: list):
        import numpy as np
        return np.random.random((len(texts), 384)).astype(np.float32)

    def get_embedding_dimension(self):
        return 384

    async def cleanup(self):
        pass


class MockLLMService:
    """Mock LLM service for testing."""

    async def initialize(self):
        pass

    async def generate_text(self, prompt: str, **kwargs):
        return f"Mock response to: {prompt[:50]}..."

    async def summarize_document(self, text: str, **kwargs):
        return {
            "main_findings": "Mock main findings",
            "methodology": "Mock methodology",
            "contributions": "Mock contributions",
            "limitations": "Mock limitations",
            "implications": "Mock implications"
        }

    async def extract_insights(self, text: str, **kwargs):
        return {
            "key_insights": ["Mock insight 1", "Mock insight 2"],
            "research_questions": ["Mock question 1", "Mock question 2"],
            "concepts": ["Mock concept 1", "Mock concept 2"],
            "potential_gaps": ["Mock gap 1"],
            "connections": ["Mock connection 1"]
        }

    def count_tokens(self, text: str):
        return len(text.split())

    async def cleanup(self):
        pass


@pytest.fixture
def mock_embedding_service():
    """Provide mock embedding service for testing."""
    return MockEmbeddingService()


@pytest.fixture
def mock_llm_service():
    """Provide mock LLM service for testing."""
    return MockLLMService()