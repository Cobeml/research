"""
RQ Worker script for background task processing.

This script starts RQ workers to handle background tasks like document processing,
embedding generation, and AI analysis.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import redis
from rq import Worker, Queue, Connection
from rq.job import Job

from src.core.config import settings
from src.core.logging import setup_logging, get_logger

# Setup logging
setup_logging()
logger = get_logger(__name__)


def main():
    """Main worker function."""
    # Connect to Redis
    redis_conn = redis.from_url(str(settings.REDIS_URL))

    # Create queues
    queues = [
        Queue('documents', connection=redis_conn),
        Queue('embeddings', connection=redis_conn),
        Queue('analysis', connection=redis_conn),
        Queue('zotero', connection=redis_conn),
        Queue('default', connection=redis_conn),
    ]

    # Create worker
    worker = Worker(
        queues,
        connection=redis_conn,
        name=f'research-worker-{os.getpid()}'
    )

    logger.info(f"Starting RQ worker: {worker.name}")
    logger.info(f"Listening on queues: {[q.name for q in queues]}")

    # Start worker
    try:
        with Connection(redis_conn):
            worker.work(with_scheduler=True)
    except KeyboardInterrupt:
        logger.info("Worker interrupted by user")
    except Exception as e:
        logger.error(f"Worker error: {e}")
        raise
    finally:
        logger.info("Worker stopped")


if __name__ == '__main__':
    main()