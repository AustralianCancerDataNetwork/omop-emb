"""Add the ``is_classification`` column to every embedding table and fill it from the CDM."""

from __future__ import annotations

import logging
from itertools import batched

import sqlalchemy as sa
from oa_configurator import database_config_name_of, physical_schema_of
from oa_configurator.migrations import add_column_if_missing, revision_extra
from omop_alchemy.cdm.model.vocabulary import Concept
from sqlalchemy import Connection, text
from sqlalchemy.orm import Session

from omop_emb.backends.sqlitevec.sqlitevec_sql import table_exists
from omop_emb.config import MetricType
from omop_emb.migrate import CDM_SESSIONS_EXTRA
from omop_emb.model_registry.model_registry_orm import ModelRegistry
from omop_emb.utils.cdm import CDMSessionFactory

revision = "0002"
down_revision = "0001"

logger = logging.getLogger(__name__)

COLUMN = "is_classification"


def upgrade() -> None:
    from alembic import op

    connection = op.get_bind()
    with revision_extra(CDM_SESSIONS_EXTRA)() as cdm_sessions:
        _add_column(connection)
        _backfill(connection, cdm_sessions)


def _stored_tables(connection: Connection) -> list[tuple[ModelRegistry, sa.TableClause]]:
    """Registered models of the store, each with its embedding table when that exists."""
    store = database_config_name_of(connection)
    schema = physical_schema_of(connection)
    found = []
    with Session(connection) as session:
        rows = session.scalars(
            sa.select(ModelRegistry).where(ModelRegistry.database_config_name == store)
        )
        for row in rows:
            name = row.storage_identifier
            if connection.dialect.name == "sqlite":
                exists = table_exists(connection, name)
            else:
                exists = sa.inspect(connection).has_table(name, schema=schema)
            if exists:
                table = sa.table(
                    name, sa.column("concept_id", sa.Integer), sa.column(COLUMN, sa.Boolean), schema=schema
                )
                found.append((row, table))
    return found


def _has_column(connection: Connection, table: str) -> bool:
    """Whether the sqlite-vec table already has the ``is_classification`` column."""
    rows = connection.exec_driver_sql(f'PRAGMA table_info("{table}")')
    return COLUMN in {row[1] for row in rows}


def _recreate_vec0(connection: Connection, table: str, dimensions: int, metric: MetricType) -> int:
    """Recreate a sqlite-vec table with the ``is_classification`` column, false for every row.

    Returns the row count. A vec0 table cannot be altered or renamed, so the rows go through a
    staging table. The transaction is opened explicitly because the sqlite driver does not open
    one for DDL.
    """
    staging = f"{table}__rebuild"
    old = "concept_id, domain_id, vocabulary_id, is_standard, is_valid"
    new = f"{old}, {COLUMN}, embedding"

    def create(name: str) -> str:
        return (
            f'CREATE VIRTUAL TABLE "{name}" USING vec0('
            "concept_id INTEGER PRIMARY KEY, domain_id TEXT METADATA, vocabulary_id TEXT METADATA, "
            "is_standard BOOLEAN METADATA, is_valid BOOLEAN METADATA DEFAULT 1, "
            f"{COLUMN} BOOLEAN METADATA DEFAULT 0, "
            f"embedding FLOAT[{dimensions}] distance_metric={metric.value})"
        )

    if not getattr(connection.connection.dbapi_connection, "in_transaction", False):
        connection.exec_driver_sql("BEGIN IMMEDIATE")
    connection.execute(text(f'DROP TABLE IF EXISTS "{staging}"'))
    connection.execute(text(create(staging)))
    connection.execute(
        text(f'INSERT INTO "{staging}"({new}) SELECT {old}, 0, embedding FROM "{table}"')
    )
    connection.execute(text(f'DROP TABLE "{table}"'))
    connection.execute(text(create(table)))
    connection.execute(text(f'INSERT INTO "{table}"({new}) SELECT {new} FROM "{staging}"'))
    count = connection.execute(text(f'SELECT count(*) FROM "{table}"')).scalar_one()
    connection.execute(text(f'DROP TABLE "{staging}"'))
    return int(count)


def _add_column(connection: Connection) -> None:
    """Give each embedding table an ``is_classification`` column, false for every row.

    A sqlite-vec table is recreated from its stored vectors, because a vec0 table cannot be altered.
    DuckDB cannot add a column with a constraint, so there the column is nullable.
    """
    for row, table in _stored_tables(connection):
        if connection.dialect.name == "sqlite":
            if not _has_column(connection, table.name):
                metric = row.metric_type or MetricType.COSINE
                count = _recreate_vec0(connection, table.name, row.dimensions, metric)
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


def _backfill(connection: Connection, cdm_sessions: CDMSessionFactory, batch_size: int = 5_000) -> None:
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
        for _, table in _stored_tables(connection):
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
