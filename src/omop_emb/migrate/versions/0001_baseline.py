"""Bring a store created before schema versions were recorded to the baseline schema."""

from __future__ import annotations

import logging

import sqlalchemy as sa
from oa_configurator import database_config_name_of
from oa_configurator.migrations import add_column_if_missing
from sqlalchemy import Connection, Enum, text
from sqlalchemy.orm import Session

from omop_emb.backends.index_config import FlatIndexConfig
from omop_emb.backends.sqlitevec.sqlitevec_sql import declared_metric, table_exists
from omop_emb.config import MetricType, VectorPrecision
from omop_emb.model_registry.model_registry_orm import (
    ModelRegistry,
    resolve_registry_physical_schema,
)

revision = "0001"
down_revision = None

logger = logging.getLogger(__name__)


def upgrade() -> None:
    from alembic import op

    connection = op.get_bind()
    _add_registry_storage_precision(connection)
    _align_sqlite_vec_metrics(connection)


def _add_registry_storage_precision(connection: Connection) -> None:
    """Add the nullable ``storage_precision`` column to a registry that lacks it."""
    add_column_if_missing(
        ModelRegistry.__tablename__,
        sa.Column("storage_precision", Enum(VectorPrecision, native_enum=False), nullable=True),
        schema=resolve_registry_physical_schema(connection),
    )


def _align_sqlite_vec_metrics(connection: Connection) -> None:
    """Make each sqlite-vec table of the store declare the metric its registry row records.

    A table created before models carried a metric declares none, and a registry
    row of that time records none. A row without a metric takes the metric its
    table declares, or cosine when the table declares none. A table that declares
    another metric than its row is recreated from its stored vectors.
    """
    if connection.dialect.name != "sqlite":
        return
    store = database_config_name_of(connection)
    with Session(connection) as session:
        rows = session.scalars(
            sa.select(ModelRegistry).where(ModelRegistry.database_config_name == store)
        )
        for row in rows:
            table = row.storage_identifier
            if not table_exists(connection, table):
                continue
            declared = declared_metric(connection, table)
            metric = row.metric_type or declared or MetricType.COSINE
            if declared != metric:
                count = _recreate_vec0(connection, table, row.dimensions, metric)
                logger.info(f"Recreated '{table}' with the {metric.value} metric ({count} rows).")
            if row.metric_type is None:
                row.index_config = FlatIndexConfig(metric_type=metric)
        session.flush()


def _recreate_vec0(connection: Connection, table: str, dimensions: int, metric: MetricType) -> int:
    """Recreate a sqlite-vec table with *metric*, keeping every stored row, and return the row count.

    The table has the columns of the baseline schema. A vec0 table cannot be altered or renamed,
    so the rows go through a staging table. The transaction is opened explicitly because the
    sqlite driver does not open one for DDL.
    """
    staging = f"{table}__rebuild"
    columns = "concept_id, domain_id, vocabulary_id, is_standard, is_valid, embedding"

    def create(name: str) -> str:
        return (
            f'CREATE VIRTUAL TABLE "{name}" USING vec0('
            "concept_id INTEGER PRIMARY KEY, domain_id TEXT METADATA, vocabulary_id TEXT METADATA, "
            "is_standard BOOLEAN METADATA, is_valid BOOLEAN METADATA DEFAULT 1, "
            f"embedding FLOAT[{dimensions}] distance_metric={metric.value})"
        )

    if not getattr(connection.connection.dbapi_connection, "in_transaction", False):
        connection.exec_driver_sql("BEGIN IMMEDIATE")
    connection.execute(text(f'DROP TABLE IF EXISTS "{staging}"'))
    connection.execute(text(create(staging)))
    connection.execute(
        text(f'INSERT INTO "{staging}"({columns}) SELECT {columns} FROM "{table}"')
    )
    connection.execute(text(f'DROP TABLE "{table}"'))
    connection.execute(text(create(table)))
    connection.execute(
        text(f'INSERT INTO "{table}"({columns}) SELECT {columns} FROM "{staging}"')
    )
    count = connection.execute(text(f'SELECT count(*) FROM "{table}"')).scalar_one()
    connection.execute(text(f'DROP TABLE "{staging}"'))
    return int(count)
