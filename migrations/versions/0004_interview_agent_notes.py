"""add agent_notes to interviews

Revision ID: d41f8e2c9a10
Revises: c9134e8b2d01
Create Date: 2026-12-06 18:45:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "d41f8e2c9a10"
down_revision: Union[str, Sequence[str], None] = "c9134e8b2d01"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("interviews", sa.Column("agent_notes", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("interviews", "agent_notes")

