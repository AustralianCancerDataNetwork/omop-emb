"""Add the ``is_classification`` column to every embedding table and fill it from the CDM."""

from __future__ import annotations

import logging
from itertools import batched

import sqlalchemy as sa
from oa_configurator.migrations import add_column_if_missing, revision_extra
from omop_alchemy.cdm.model.vocabulary import Concept
from sqlalchemy import Connection

from omop_emb.config import MetricType
from omop_emb.migrate import CDM_SESSIONS_EXTRA
from omop_emb.migrate.store_tables import Vec0Column, has_vec0_column, recreate_vec0, stored_tables
from omop_emb.utils.cdm import CDMSessionFactory

revision = "0002"
down_revision = "0001"

logger = logging.getLogger(__name__)

COLUMN = "is_classification"
VEC0_COLUMNS = (
    Vec0Column("concept_id", "INTEGER PRIMARY KEY"),
    Vec0Column("domain_id", "TEXT METADATA"),
    Vec0Column("vocabulary_id", "TEXT METADATA"),
    Vec0Column("is_standard", "BOOLEAN METADATA"),
    Vec0Column("is_valid", "BOOLEAN METADATA DEFAULT 1"),
)
VEC0_ADDED = Vec0Column(COLUMN, "BOOLEAN METADATA DEFAULT 0", "0")
STORED_COLUMN = sa.Column(COLUMN, sa.Boolean)


def upgrade() -> None:
    from alembic import op

    connection = op.get_bind()
    with revision_extra(CDM_SESSIONS_EXTRA)() as cdm_sessions:
        _add_column(connection)
        _backfill(connection, cdm_sessions)


def _add_column(connection: Connection) -> None:
    """Give each embedding table an ``is_classification`` column, false for every row.

    A sqlite-vec table is recreated from its stored vectors, because a vec0 table cannot be altered.
    DuckDB cannot add a column with a constraint, so there the column is nullable.
    """
    for row, table in stored_tables(connection, STORED_COLUMN):
        if connection.dialect.name == "sqlite":
            if not has_vec0_column(connection, table.name, COLUMN):
                metric = row.metric_type or MetricType.COSINE
                count = recreate_vec0(
                    connection, table.name, row.dimensions, metric, VEC0_COLUMNS, VEC0_ADDED
                )
                logger.info(f"Added {COLUMN} to '{table.name}' ({count} rows).")
        else:
            add_column_if_missing(
                table.name,
                sa.Column(
                    COLUMN,
                    sa.Boolean(),
                    nullable=connection.dialect.name == "duckdb",
                    server_default=sa.false(),
                ),
                schema=table.schema,
            )


def _backfill(
    connection: Connection, cdm_sessions: CDMSessionFactory, batch_size: int = 5_000
) -> None:
    """Mark the stored concepts that the CDM records as classification concepts.

    Parameters
    ----------
    connection : Connection
        Bound to the store, with the column already added.
    cdm_sessions : CDMSessionFactory
        Opens a session on the CDM database.
    batch_size : int
        Stored concept ids looked up in the CDM per query.
    """
    with cdm_sessions() as cdm:
        for _, table in stored_tables(connection, STORED_COLUMN):
            stored = connection.execute(sa.select(table.c.concept_id)).scalars().all()
            marked = 0
            for ids in batched(stored, batch_size):
                classification = list(
                    cdm.scalars(
                        sa.select(Concept.concept_id).where(
                            Concept.concept_id.in_(ids), Concept.is_classification_expr()
                        )
                    )
                )
                if classification:
                    connection.execute(
                        sa.update(table)
                        .where(table.c.concept_id.in_(classification))
                        .values({COLUMN: True})
                    )
                    marked += len(classification)
            logger.info(f"Marked {marked} classification concepts in '{table.name}'.")
