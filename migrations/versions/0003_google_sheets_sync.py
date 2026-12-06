"""google sheets sync schema

Revision ID: c9134e8b2d01
Revises: b8421d9a7c12
Create Date: 2026-12-06 17:55:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "c9134e8b2d01"
down_revision: Union[str, Sequence[str], None] = "b8421d9a7c12"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create google_sheet_configs table for two-way live Google Sheet scheduling sync."""
    op.create_table(
        "google_sheet_configs",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("sheet_url", sa.Text(), nullable=False),
        sa.Column("spreadsheet_id", sa.String(length=128), nullable=False),
        sa.Column("worksheet_name", sa.String(length=120), nullable=True),
        sa.Column("gid", sa.String(length=32), nullable=True),
        sa.Column("is_active", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column("last_synced_at", postgresql.TIMESTAMP(timezone=True), nullable=True),
        sa.Column("last_sync_status", sa.String(length=32), server_default=sa.text("'CONNECTED'"), nullable=False),
        sa.Column("last_sync_message", sa.Text(), nullable=True),
        sa.Column("updated_at", postgresql.TIMESTAMP(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    """Drop google_sheet_configs table."""
    op.drop_table("google_sheet_configs")

