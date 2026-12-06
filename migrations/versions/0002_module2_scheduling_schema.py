"""module2 scheduling schema

Revision ID: b8421d9a7c12
Revises: a7379c95f456
Create Date: 2026-12-06 16:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "b8421d9a7c12"
down_revision: Union[str, Sequence[str], None] = "a7379c95f456"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema with interviewers, interviewer_slots, and interviews tables."""
    op.create_table(
        "interviewers",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("external_emp_id", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("expertise_skills", postgresql.ARRAY(sa.Text()), server_default=sa.text("'{}'"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("email"),
        sa.UniqueConstraint("external_emp_id"),
    )

    op.create_table(
        "interviewer_slots",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("interviewer_id", sa.UUID(), nullable=False),
        sa.Column("slot_date", sa.Date(), nullable=False),
        sa.Column("start_time", sa.Time(), nullable=False),
        sa.Column("end_time", sa.Time(), nullable=False),
        sa.Column("status", sa.String(length=20), server_default=sa.text("'AVAILABLE'"), nullable=False),
        sa.Column("sheet_batch_id", sa.UUID(), nullable=False),
        sa.ForeignKeyConstraint(["interviewer_id"], ["interviewers.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("interviewer_id", "slot_date", "start_time", "end_time"),
    )
    op.create_index("idx_slots_lookup", "interviewer_slots", ["slot_date", "start_time", "status"], unique=False)

    op.create_table(
        "interviews",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("application_id", sa.UUID(), nullable=False),
        sa.Column("job_id", sa.UUID(), nullable=False),
        sa.Column("candidate_id", sa.UUID(), nullable=False),
        sa.Column("interviewer_ids", postgresql.ARRAY(sa.UUID()), nullable=False),
        sa.Column("slot_ids", postgresql.ARRAY(sa.UUID()), nullable=False),
        sa.Column("scheduled_date", sa.Date(), nullable=False),
        sa.Column("start_time", sa.Time(), nullable=False),
        sa.Column("end_time", sa.Time(), nullable=False),
        sa.Column("meeting_link", sa.Text(), nullable=True),
        sa.Column("notification_status", sa.String(length=20), server_default=sa.text("'PENDING'"), nullable=False),
        sa.Column("created_at", postgresql.TIMESTAMP(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["application_id"], ["applications.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["candidate_id"], ["candidates.id"]),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("application_id"),
    )


def downgrade() -> None:
    """Downgrade Module 2 tables."""
    op.drop_table("interviews")
    op.drop_index("idx_slots_lookup", table_name="interviewer_slots")
    op.drop_table("interviewer_slots")
    op.drop_table("interviewers")

