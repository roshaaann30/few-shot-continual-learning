"""At most one active job, enforced by the database.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-16

Adds ``jobs.active`` (1 while queued/running, NULL otherwise) with a unique constraint.
Jobs still queued or running when this migration runs cannot be alive (migrations run
before the API starts), so they are marked failed first; otherwise two of them would
violate the new constraint.
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "UPDATE jobs SET status = 'failed', error = 'interrupted: server restarted' "
        "WHERE status IN ('queued', 'running')"
    )
    with op.batch_alter_table("jobs", schema=None) as batch_op:
        batch_op.add_column(sa.Column("active", sa.Integer(), nullable=True))
        batch_op.create_unique_constraint("uq_jobs_active", ["active"])


def downgrade() -> None:
    with op.batch_alter_table("jobs", schema=None) as batch_op:
        batch_op.drop_constraint("uq_jobs_active", type_="unique")
        batch_op.drop_column("active")
