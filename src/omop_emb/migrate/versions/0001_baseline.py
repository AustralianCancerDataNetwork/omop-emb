"""Bring a store created before schema versions were recorded to the baseline schema."""

revision = "0001"
down_revision = None


def upgrade() -> None:
    from alembic import op

    from omop_emb.migrate import steps

    steps.add_registry_storage_precision()
    steps.align_sqlite_vec_metrics(op.get_bind())
