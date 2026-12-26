"""Jobs run in a separate worker: worker id and heartbeat.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-17

``jobs.worker_id`` names the worker that claimed a job; ``jobs.heartbeat_at`` is refreshed
while it runs. A running job with a stale heartbeat is failed as ``worker lost``.
"""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("jobs", schema=None) as batch_op:
        batch_op.add_column(sa.Column("worker_id", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("jobs", schema=None) as batch_op:
        batch_op.drop_column("heartbeat_at")
        batch_op.drop_column("worker_id")
