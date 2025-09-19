"""Add bidirectional sync support to annotations

Revision ID: 005_bidirectional_sync
Revises: 004_performance_optimization
Create Date: 2025-01-20 12:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID


# revision identifiers
revision = '005_bidirectional_sync'
down_revision = '004_performance_optimization'
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add bidirectional sync support fields to zotero_annotations table."""

    # Add new columns for bidirectional sync
    op.add_column(
        'zotero_annotations',
        sa.Column('source_insight_id', UUID(as_uuid=True), nullable=True)
    )

    op.add_column(
        'zotero_annotations',
        sa.Column('created_by_ai', sa.Boolean(), nullable=False, server_default='false')
    )

    op.add_column(
        'zotero_annotations',
        sa.Column('sync_to_zotero', sa.Boolean(), nullable=False, server_default='true')
    )

    op.add_column(
        'zotero_annotations',
        sa.Column('last_synced_to_zotero', sa.DateTime(timezone=True), nullable=True)
    )

    # Add indexes for the new columns
    op.create_index(
        'idx_zotero_annotations_source_insight',
        'zotero_annotations',
        ['source_insight_id']
    )

    op.create_index(
        'idx_zotero_annotations_created_by_ai',
        'zotero_annotations',
        ['created_by_ai']
    )

    op.create_index(
        'idx_zotero_annotations_sync_to_zotero',
        'zotero_annotations',
        ['sync_to_zotero']
    )

    # Add foreign key constraint for source_insight_id
    op.create_foreign_key(
        'fk_zotero_annotations_source_insight',
        'zotero_annotations',
        'insights',
        ['source_insight_id'],
        ['id']
    )


def downgrade() -> None:
    """Remove bidirectional sync support fields."""

    # Drop foreign key constraint
    op.drop_constraint('fk_zotero_annotations_source_insight', 'zotero_annotations', type_='foreignkey')

    # Drop indexes
    op.drop_index('idx_zotero_annotations_sync_to_zotero', table_name='zotero_annotations')
    op.drop_index('idx_zotero_annotations_created_by_ai', table_name='zotero_annotations')
    op.drop_index('idx_zotero_annotations_source_insight', table_name='zotero_annotations')

    # Drop columns
    op.drop_column('zotero_annotations', 'last_synced_to_zotero')
    op.drop_column('zotero_annotations', 'sync_to_zotero')
    op.drop_column('zotero_annotations', 'created_by_ai')
    op.drop_column('zotero_annotations', 'source_insight_id')