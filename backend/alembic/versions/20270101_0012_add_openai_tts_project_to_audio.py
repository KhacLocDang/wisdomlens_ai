"""add OpenAI TTS project metadata to inquiry audio

Revision ID: 0c43be4d0b3e
Revises: 0c43be4d0b3d
Create Date: 2027-01-01 00:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0c43be4d0b3e"
down_revision: Union[str, None] = "0c43be4d0b3d"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "inquiries",
        sa.Column("audio_project_id", sa.String(length=100), nullable=True),
    )
    op.add_column(
        "inquiries",
        sa.Column("audio_project_name", sa.String(length=255), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("inquiries", "audio_project_name")
    op.drop_column("inquiries", "audio_project_id")
