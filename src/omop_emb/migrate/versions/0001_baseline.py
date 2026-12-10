"""Bring a store created before schema versions were recorded to the baseline schema."""

revision = "0001"
down_revision = None


def upgrade() -> None:
    from alembic import op

    from omop_emb.migrate import steps

    connection = op.get_bind()
    steps.add_registry_storage_precision(connection)
    steps.align_sqlite_vec_metrics(connection)
