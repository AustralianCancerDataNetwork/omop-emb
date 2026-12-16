"""Schema changes that revisions apply, each safe to run on a store that already has the change."""

from __future__ import annotations

import logging

import sqlalchemy as sa
from oa_configurator import Role
from oa_configurator.migrations import add_column_if_missing, hosts, revision_schema
from sqlalchemy import Connection, Enum
from sqlalchemy.orm import Session

from omop_emb.backends.index_config import FlatIndexConfig
from omop_emb.backends.sqlitevec.sqlitevec_sql import (
    declared_metric,
    recreate_vec0,
    table_exists,
)
from omop_emb.config import REGISTRY_SCHEMA_KEY, MetricType, VectorPrecision
from omop_emb.model_registry.model_registry_orm import ModelRegistry

logger = logging.getLogger(__name__)


def add_registry_storage_precision() -> None:
    """Add the nullable ``storage_precision`` column to a registry that lacks it.

    Nothing changes in a schema that does not host the registry.
    """
    if not hosts(REGISTRY_SCHEMA_KEY):
        return
    add_column_if_missing(
        ModelRegistry.__tablename__,
        sa.Column("storage_precision", Enum(VectorPrecision, native_enum=False), nullable=True),
        schema=revision_schema(REGISTRY_SCHEMA_KEY),
    )


def align_sqlite_vec_metrics(connection: Connection) -> None:
    """Make each sqlite-vec table in the database declare the metric its registry row records.

    A table created before models carried a metric declares none, and a registry
    row of that time records none. A row without a metric takes the metric its
    table declares, or cosine when the table declares none. A table that declares
    another metric than its row is recreated from its stored vectors. Nothing
    changes on another dialect or in a schema that does not host the
    embedding tables.
    """
    if connection.dialect.name != "sqlite" or not hosts(Role.PRIMARY):
        return
    with Session(connection) as session:
        rows = session.scalars(sa.select(ModelRegistry)).all()
        for row in rows:
            table = row.storage_identifier
            if not table_exists(connection, table):
                continue
            declared = declared_metric(connection, table)
            metric = row.metric_type or declared or MetricType.COSINE
            if declared != metric:
                count = recreate_vec0(connection, table, row.dimensions, metric)
                logger.info(f"Recreated '{table}' with the {metric.value} metric ({count} rows).")
            if row.metric_type is None:
                row.index_config = FlatIndexConfig(metric_type=metric)
        session.flush()
