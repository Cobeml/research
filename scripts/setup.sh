#!/bin/bash
# Setup script for Local AI Research Assistant

set -e

echo "🚀 Setting up Local AI Research Assistant..."

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo -e "${RED}❌ Docker is not installed. Please install Docker first.${NC}"
    exit 1
fi

# Check if Docker Compose is installed
if ! command -v docker-compose &> /dev/null; then
    echo -e "${RED}❌ Docker Compose is not installed. Please install Docker Compose first.${NC}"
    exit 1
fi

# Check if .env file exists
if [ ! -f .env ]; then
    echo -e "${YELLOW}⚠️  .env file not found. Copying from .env.example...${NC}"
    cp .env.example .env
    echo -e "${YELLOW}📝 Please edit .env file with your Zotero API credentials${NC}"
    echo -e "${BLUE}   - Get your API key from: https://www.zotero.org/settings/keys${NC}"
    echo -e "${BLUE}   - Find your User ID in the 'Your userID for use in API calls' section${NC}"
fi

# Create necessary directories
echo -e "${BLUE}📁 Creating necessary directories...${NC}"
mkdir -p logs temp_files processed_docs alembic/versions

# Check if Python is available (for local development)
if command -v python3 &> /dev/null; then
    echo -e "${GREEN}🐍 Python found. You can also run locally with:${NC}"
    echo -e "${BLUE}   python -m venv venv${NC}"
    echo -e "${BLUE}   source venv/bin/activate${NC}"
    echo -e "${BLUE}   pip install -r requirements.txt${NC}"
fi

# Start services
echo -e "${BLUE}🐳 Starting Docker services...${NC}"
docker-compose pull
docker-compose up -d postgres redis qdrant

echo -e "${YELLOW}⏳ Waiting for services to be ready...${NC}"
sleep 10

# Check if services are running
if docker-compose ps | grep -q "Up"; then
    echo -e "${GREEN}✅ Database services are running${NC}"
else
    echo -e "${RED}❌ Failed to start database services${NC}"
    exit 1
fi

# Run database migrations (when available)
echo -e "${BLUE}🗃️  Setting up database schema...${NC}"
# docker-compose exec app alembic upgrade head

# Start the application
echo -e "${BLUE}🚀 Starting the application...${NC}"
docker-compose up -d app worker

echo -e "${GREEN}✅ Setup complete!${NC}"
echo ""
echo -e "${BLUE}🌐 Application URLs:${NC}"
echo -e "   API Documentation: ${GREEN}http://localhost:8000/api/v1/docs${NC}"
echo -e "   Health Check: ${GREEN}http://localhost:8000/health${NC}"
echo -e "   Metrics: ${GREEN}http://localhost:8000/metrics${NC}"
echo ""
echo -e "${BLUE}📊 Service Status:${NC}"
docker-compose ps

echo ""
echo -e "${YELLOW}📝 Next steps:${NC}"
echo -e "   1. Edit .env file with your Zotero API credentials"
echo -e "   2. Visit http://localhost:8000/api/v1/docs to explore the API"
echo -e "   3. Check logs with: docker-compose logs -f app"
echo -e "   4. Run tests with: docker-compose exec app pytest"

echo ""
echo -e "${GREEN}🎉 Local AI Research Assistant is ready!${NC}"