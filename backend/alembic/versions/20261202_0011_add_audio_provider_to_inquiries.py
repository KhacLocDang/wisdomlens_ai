"""add audio provider to inquiries

Revision ID: 0c43be4d0b3d
Revises: 0c43be4d0b3c
Create Date: 2026-12-02 00:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0c43be4d0b3d"
down_revision: Union[str, None] = "0c43be4d0b3c"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "inquiries",
        sa.Column("audio_provider", sa.String(length=20), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("inquiries", "audio_provider")
