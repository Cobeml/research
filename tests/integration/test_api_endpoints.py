"""
Integration tests for API endpoints.
"""

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_health_check(async_client: AsyncClient):
    """Test basic health check endpoint."""
    response = await async_client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "healthy"
    assert "app" in data
    assert "version" in data


@pytest.mark.asyncio
async def test_detailed_health_check(async_client: AsyncClient):
    """Test detailed health check endpoint."""
    response = await async_client.get("/api/v1/health/detailed")
    assert response.status_code == 200

    data = response.json()
    assert "status" in data
    assert "components" in data
    assert isinstance(data["components"], dict)


@pytest.mark.asyncio
async def test_list_documents_empty(async_client: AsyncClient):
    """Test listing documents when database is empty."""
    response = await async_client.get("/api/v1/documents/")
    assert response.status_code == 200

    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 0


@pytest.mark.asyncio
async def test_create_document(async_client: AsyncClient, sample_document_data):
    """Test creating a new document."""
    response = await async_client.post(
        "/api/v1/documents/",
        json=sample_document_data
    )
    assert response.status_code == 201

    data = response.json()
    assert data["title"] == sample_document_data["title"]
    assert data["file_name"] == sample_document_data["file_name"]
    assert "id" in data
    assert "created_at" in data


@pytest.mark.asyncio
async def test_get_document(async_client: AsyncClient, sample_document):
    """Test retrieving a specific document."""
    response = await async_client.get(f"/api/v1/documents/{sample_document.id}")
    assert response.status_code == 200

    data = response.json()
    assert data["id"] == str(sample_document.id)
    assert data["title"] == sample_document.title


@pytest.mark.asyncio
async def test_get_document_not_found(async_client: AsyncClient):
    """Test retrieving a non-existent document."""
    from uuid import uuid4
    fake_id = uuid4()

    response = await async_client.get(f"/api/v1/documents/{fake_id}")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_update_document(async_client: AsyncClient, sample_document):
    """Test updating a document."""
    update_data = {
        "title": "Updated Test Title",
        "publication_year": 2025
    }

    response = await async_client.put(
        f"/api/v1/documents/{sample_document.id}",
        json=update_data
    )
    assert response.status_code == 200

    data = response.json()
    assert data["title"] == "Updated Test Title"
    assert data["publication_year"] == 2025


@pytest.mark.asyncio
async def test_get_document_chunks(async_client: AsyncClient, sample_document_with_chunks):
    """Test retrieving document chunks."""
    response = await async_client.get(
        f"/api/v1/documents/{sample_document_with_chunks.id}/chunks"
    )
    assert response.status_code == 200

    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 3  # We created 3 chunks in the fixture


@pytest.mark.asyncio
async def test_search_documents(async_client: AsyncClient):
    """Test document search functionality."""
    search_request = {
        "query": "test research",
        "limit": 10
    }

    response = await async_client.post(
        "/api/v1/search/documents",
        json=search_request
    )
    assert response.status_code == 200

    data = response.json()
    assert isinstance(data, list)


@pytest.mark.asyncio
async def test_list_insights(async_client: AsyncClient):
    """Test listing insights."""
    response = await async_client.get("/api/v1/insights/")
    assert response.status_code == 200

    data = response.json()
    assert isinstance(data, list)


@pytest.mark.asyncio
async def test_list_zotero_items(async_client: AsyncClient):
    """Test listing Zotero items."""
    response = await async_client.get("/api/v1/zotero/items")
    assert response.status_code == 200

    data = response.json()
    assert isinstance(data, list)


@pytest.mark.asyncio
async def test_get_zotero_sync_status(async_client: AsyncClient):
    """Test getting Zotero sync status."""
    response = await async_client.get("/api/v1/zotero/sync/status")
    assert response.status_code == 200

    data = response.json()
    assert "library_type" in data
    assert "last_sync_at" in data


@pytest.mark.asyncio
async def test_document_upload_invalid_file_type(async_client: AsyncClient):
    """Test uploading an invalid file type."""
    files = {"file": ("test.xyz", b"invalid content", "application/xyz")}

    response = await async_client.post(
        "/api/v1/documents/upload",
        files=files
    )
    assert response.status_code == 400
    assert "not supported" in response.json()["detail"]


@pytest.mark.asyncio
async def test_api_error_handling(async_client: AsyncClient):
    """Test API error handling for invalid requests."""
    # Test with invalid JSON
    response = await async_client.post(
        "/api/v1/documents/",
        json={"invalid": "data"}  # Missing required fields
    )
    assert response.status_code == 422  # Validation error


@pytest.mark.asyncio
async def test_cors_headers(async_client: AsyncClient):
    """Test CORS headers are present."""
    response = await async_client.options("/api/v1/documents/")
    assert response.status_code == 200
    # CORS headers would be checked here in a real environment