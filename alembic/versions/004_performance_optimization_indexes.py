"""Add performance optimization indexes

Revision ID: 004_performance_optimization
Revises: 003_initial_tables
Create Date: 2025-01-20 10:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID


# revision identifiers
revision = '004_performance_optimization'
down_revision = '003_initial_tables'  # Replace with actual previous revision
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add performance optimization indexes and constraints."""

    # Performance indexes for documents table
    op.create_index(
        'idx_documents_title_search',
        'documents',
        ['title'],
        postgresql_using='gin',
        postgresql_ops={'title': 'gin_trgm_ops'}
    )

    op.create_index(
        'idx_documents_content_search',
        'documents',
        ['content'],
        postgresql_using='gin',
        postgresql_ops={'content': 'gin_trgm_ops'}
    )

    op.create_index(
        'idx_documents_created_at',
        'documents',
        ['created_at']
    )

    op.create_index(
        'idx_documents_updated_at',
        'documents',
        ['updated_at']
    )

    op.create_index(
        'idx_documents_document_type',
        'documents',
        ['document_type']
    )

    op.create_index(
        'idx_documents_file_hash',
        'documents',
        ['file_hash']
    )

    # Composite indexes for common query patterns
    op.create_index(
        'idx_documents_type_created',
        'documents',
        ['document_type', 'created_at']
    )

    # Performance indexes for document_chunks table
    op.create_index(
        'idx_chunks_document_id',
        'document_chunks',
        ['document_id']
    )

    op.create_index(
        'idx_chunks_content_search',
        'document_chunks',
        ['content'],
        postgresql_using='gin',
        postgresql_ops={'content': 'gin_trgm_ops'}
    )

    op.create_index(
        'idx_chunks_chunk_index',
        'document_chunks',
        ['chunk_index']
    )

    op.create_index(
        'idx_chunks_section_type',
        'document_chunks',
        ['section_type']
    )

    # Composite index for chunk retrieval
    op.create_index(
        'idx_chunks_doc_chunk_idx',
        'document_chunks',
        ['document_id', 'chunk_index']
    )

    # Performance indexes for embeddings table
    op.create_index(
        'idx_embeddings_document_id',
        'embeddings',
        ['document_id']
    )

    op.create_index(
        'idx_embeddings_chunk_id',
        'embeddings',
        ['chunk_id']
    )

    op.create_index(
        'idx_embeddings_model_name',
        'embeddings',
        ['model_name']
    )

    op.create_index(
        'idx_embeddings_created_at',
        'embeddings',
        ['created_at']
    )

    # Performance indexes for insights table
    op.create_index(
        'idx_insights_document_id',
        'insights',
        ['document_id']
    )

    op.create_index(
        'idx_insights_insight_type',
        'insights',
        ['insight_type']
    )

    op.create_index(
        'idx_insights_confidence_level',
        'insights',
        ['confidence_level']
    )

    op.create_index(
        'idx_insights_created_at',
        'insights',
        ['created_at']
    )

    # Composite index for insight queries
    op.create_index(
        'idx_insights_doc_type_confidence',
        'insights',
        ['document_id', 'insight_type', 'confidence_level']
    )

    # Performance indexes for research_connections table
    op.create_index(
        'idx_connections_source_insight',
        'research_connections',
        ['source_insight_id']
    )

    op.create_index(
        'idx_connections_target_insight',
        'research_connections',
        ['target_insight_id']
    )

    op.create_index(
        'idx_connections_connection_type',
        'research_connections',
        ['connection_type']
    )

    op.create_index(
        'idx_connections_strength',
        'research_connections',
        ['strength']
    )

    # Performance indexes for zotero_items table
    op.create_index(
        'idx_zotero_items_zotero_key',
        'zotero_items',
        ['zotero_key']
    )

    op.create_index(
        'idx_zotero_items_item_type',
        'zotero_items',
        ['item_type']
    )

    op.create_index(
        'idx_zotero_items_last_modified',
        'zotero_items',
        ['last_modified']
    )

    op.create_index(
        'idx_zotero_items_version',
        'zotero_items',
        ['version']
    )

    # Performance indexes for zotero_annotations table
    op.create_index(
        'idx_zotero_annotations_item_id',
        'zotero_annotations',
        ['item_id']
    )

    op.create_index(
        'idx_zotero_annotations_document_id',
        'zotero_annotations',
        ['document_id']
    )

    op.create_index(
        'idx_zotero_annotations_annotation_type',
        'zotero_annotations',
        ['annotation_type']
    )

    # Enable PostgreSQL extensions for better text search
    op.execute('CREATE EXTENSION IF NOT EXISTS pg_trgm')
    op.execute('CREATE EXTENSION IF NOT EXISTS btree_gin')
    op.execute('CREATE EXTENSION IF NOT EXISTS btree_gist')

    # Add materialized view for document statistics
    op.execute('''
        CREATE MATERIALIZED VIEW document_stats AS
        SELECT
            d.id,
            d.title,
            d.document_type,
            d.created_at,
            COUNT(DISTINCT dc.id) as chunk_count,
            COUNT(DISTINCT e.id) as embedding_count,
            COUNT(DISTINCT i.id) as insight_count,
            AVG(i.confidence_level::numeric) as avg_confidence
        FROM documents d
        LEFT JOIN document_chunks dc ON d.id = dc.document_id
        LEFT JOIN embeddings e ON d.id = e.document_id
        LEFT JOIN insights i ON d.id = i.document_id
        GROUP BY d.id, d.title, d.document_type, d.created_at
    ''')

    # Index for the materialized view
    op.create_index(
        'idx_document_stats_id',
        'document_stats',
        ['id']
    )

    op.create_index(
        'idx_document_stats_type',
        'document_stats',
        ['document_type']
    )

    op.create_index(
        'idx_document_stats_created',
        'document_stats',
        ['created_at']
    )

    # Function to refresh materialized view
    op.execute('''
        CREATE OR REPLACE FUNCTION refresh_document_stats()
        RETURNS void AS $$
        BEGIN
            REFRESH MATERIALIZED VIEW CONCURRENTLY document_stats;
        END;
        $$ LANGUAGE plpgsql;
    ''')

    # Create optimized search function
    op.execute('''
        CREATE OR REPLACE FUNCTION search_documents(
            search_term text,
            document_types text[] DEFAULT NULL,
            limit_count integer DEFAULT 50
        )
        RETURNS TABLE(
            id uuid,
            title text,
            document_type text,
            rank real
        ) AS $$
        BEGIN
            RETURN QUERY
            SELECT
                d.id,
                d.title,
                d.document_type,
                ts_rank(
                    to_tsvector('english', d.title || ' ' || COALESCE(d.content, '')),
                    plainto_tsquery('english', search_term)
                ) as rank
            FROM documents d
            WHERE
                (document_types IS NULL OR d.document_type = ANY(document_types))
                AND (
                    to_tsvector('english', d.title || ' ' || COALESCE(d.content, ''))
                    @@ plainto_tsquery('english', search_term)
                )
            ORDER BY rank DESC
            LIMIT limit_count;
        END;
        $$ LANGUAGE plpgsql;
    ''')

    # Create function for similarity search optimization
    op.execute('''
        CREATE OR REPLACE FUNCTION find_similar_documents(
            target_doc_id uuid,
            similarity_threshold real DEFAULT 0.5,
            limit_count integer DEFAULT 10
        )
        RETURNS TABLE(
            id uuid,
            title text,
            similarity real
        ) AS $$
        BEGIN
            RETURN QUERY
            SELECT
                d.id,
                d.title,
                similarity(d.title, target.title) as similarity
            FROM documents d
            CROSS JOIN (
                SELECT title FROM documents WHERE id = target_doc_id
            ) target
            WHERE
                d.id != target_doc_id
                AND similarity(d.title, target.title) > similarity_threshold
            ORDER BY similarity DESC
            LIMIT limit_count;
        END;
        $$ LANGUAGE plpgsql;
    ''')

    # Add database-level constraints for data integrity
    op.create_check_constraint(
        'check_chunk_index_positive',
        'document_chunks',
        'chunk_index >= 0'
    )

    op.create_check_constraint(
        'check_start_char_positive',
        'document_chunks',
        'start_char >= 0'
    )

    op.create_check_constraint(
        'check_end_char_greater_start',
        'document_chunks',
        'end_char > start_char'
    )

    op.create_check_constraint(
        'check_insight_confidence_range',
        'insights',
        'confidence_level >= 0.0 AND confidence_level <= 1.0'
    )

    op.create_check_constraint(
        'check_connection_strength_range',
        'research_connections',
        'strength >= 0.0 AND strength <= 1.0'
    )


def downgrade() -> None:
    """Remove performance optimization indexes and constraints."""

    # Drop functions
    op.execute('DROP FUNCTION IF EXISTS search_documents(text, text[], integer)')
    op.execute('DROP FUNCTION IF EXISTS find_similar_documents(uuid, real, integer)')
    op.execute('DROP FUNCTION IF EXISTS refresh_document_stats()')

    # Drop materialized view
    op.execute('DROP MATERIALIZED VIEW IF EXISTS document_stats')

    # Drop constraints
    op.drop_constraint('check_connection_strength_range', 'research_connections')
    op.drop_constraint('check_insight_confidence_range', 'insights')
    op.drop_constraint('check_end_char_greater_start', 'document_chunks')
    op.drop_constraint('check_start_char_positive', 'document_chunks')
    op.drop_constraint('check_chunk_index_positive', 'document_chunks')

    # Drop indexes (in reverse order)
    op.drop_index('idx_document_stats_created')
    op.drop_index('idx_document_stats_type')
    op.drop_index('idx_document_stats_id')

    # Zotero annotation indexes
    op.drop_index('idx_zotero_annotations_annotation_type')
    op.drop_index('idx_zotero_annotations_document_id')
    op.drop_index('idx_zotero_annotations_item_id')

    # Zotero item indexes
    op.drop_index('idx_zotero_items_version')
    op.drop_index('idx_zotero_items_last_modified')
    op.drop_index('idx_zotero_items_item_type')
    op.drop_index('idx_zotero_items_zotero_key')

    # Research connections indexes
    op.drop_index('idx_connections_strength')
    op.drop_index('idx_connections_connection_type')
    op.drop_index('idx_connections_target_insight')
    op.drop_index('idx_connections_source_insight')

    # Insights indexes
    op.drop_index('idx_insights_doc_type_confidence')
    op.drop_index('idx_insights_created_at')
    op.drop_index('idx_insights_confidence_level')
    op.drop_index('idx_insights_insight_type')
    op.drop_index('idx_insights_document_id')

    # Embeddings indexes
    op.drop_index('idx_embeddings_created_at')
    op.drop_index('idx_embeddings_model_name')
    op.drop_index('idx_embeddings_chunk_id')
    op.drop_index('idx_embeddings_document_id')

    # Document chunks indexes
    op.drop_index('idx_chunks_doc_chunk_idx')
    op.drop_index('idx_chunks_section_type')
    op.drop_index('idx_chunks_chunk_index')
    op.drop_index('idx_chunks_content_search')
    op.drop_index('idx_chunks_document_id')

    # Documents indexes
    op.drop_index('idx_documents_type_created')
    op.drop_index('idx_documents_file_hash')
    op.drop_index('idx_documents_document_type')
    op.drop_index('idx_documents_updated_at')
    op.drop_index('idx_documents_created_at')
    op.drop_index('idx_documents_content_search')
    op.drop_index('idx_documents_title_search')