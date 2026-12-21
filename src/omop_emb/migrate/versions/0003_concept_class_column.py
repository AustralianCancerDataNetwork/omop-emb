"""Add the ``concept_class_id`` column to every embedding table and fill it from the CDM.

The revision fails before writing when the CDM lacks a stored concept.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterator, Sequence
from itertools import batched

import sqlalchemy as sa
from oa_configurator.migrations import add_column_if_missing, revision_extra
from omop_alchemy.cdm.model.vocabulary import Concept
from sqlalchemy import Connection
from sqlalchemy.orm import Session

from omop_emb.config import MetricType
from omop_emb.migrate import CDM_SESSIONS_EXTRA
from omop_emb.migrate.store_tables import Vec0Column, has_vec0_column, recreate_vec0, stored_tables
from omop_emb.model_registry.model_registry_orm import ModelRegistry
from omop_emb.utils.errors import StoredConceptsNotInCDMError

revision = "0003"
down_revision = "0002"

logger = logging.getLogger(__name__)

COLUMN = "concept_class_id"
VEC0_COLUMNS = (
    Vec0Column("concept_id", "INTEGER PRIMARY KEY"),
    Vec0Column("domain_id", "TEXT METADATA"),
    Vec0Column("vocabulary_id", "TEXT METADATA"),
    Vec0Column("is_standard", "BOOLEAN METADATA"),
    Vec0Column("is_valid", "BOOLEAN METADATA DEFAULT 1"),
    Vec0Column("is_classification", "BOOLEAN METADATA DEFAULT 0"),
)
VEC0_ADDED = Vec0Column(COLUMN, "TEXT METADATA", "''")
STORED_COLUMN = sa.Column(COLUMN, sa.String)


def upgrade() -> None:
    from alembic import op

    connection = op.get_bind()
    with revision_extra(CDM_SESSIONS_EXTRA)() as cdm_sessions, cdm_sessions() as cdm:
        tables = stored_tables(connection, STORED_COLUMN)
        _require_concepts_in_cdm(connection, cdm, [table for _, table in tables])
        _add_column(connection, tables)
        _backfill(connection, cdm, [table for _, table in tables])
        if connection.dialect.name == "postgresql":
            for _, table in tables:
                op.alter_column(
                    table.name,
                    COLUMN,
                    existing_type=sa.String(),
                    nullable=False,
                    schema=table.schema,
                )


def _classes_by_batch(
    connection: Connection, cdm: Session, table: sa.TableClause, batch_size: int
) -> Iterator[dict[int, str]]:
    """Concept class of each stored concept the CDM holds, one mapping per batch of stored ids.

    Parameters
    ----------
    connection : Connection
        Bound to the store.
    cdm : Session
        Session on the CDM database.
    table : sqlalchemy.TableClause
        Embedding table whose ``concept_id`` values are looked up.
    batch_size : int
        Stored concept ids looked up in the CDM per query.
    """
    stored = connection.execute(sa.select(table.c.concept_id)).scalars().all()
    for ids in batched(stored, batch_size):
        found = {
            concept_id: concept_class
            for concept_id, concept_class in cdm.execute(
                sa.select(Concept.concept_id, Concept.concept_class_id).where(
                    Concept.concept_id.in_(ids)
                )
            )
        }
        missing = [concept_id for concept_id in ids if concept_id not in found]
        if missing:
            raise StoredConceptsNotInCDMError(table.name, missing)
        yield found


def _require_concepts_in_cdm(
    connection: Connection, cdm: Session, tables: Sequence[sa.TableClause], batch_size: int = 5_000
) -> None:
    """Fail before anything is written when the CDM lacks a stored concept.

    Raises
    ------
    StoredConceptsNotInCDMError
        If an embedding table holds a concept id that the CDM does not.
    """
    for table in tables:
        for _ in _classes_by_batch(connection, cdm, table, batch_size):
            pass


def _add_column(
    connection: Connection, tables: Sequence[tuple[ModelRegistry, sa.TableClause]]
) -> None:
    """Give each embedding table a ``concept_class_id`` column.

    A sqlite-vec table is recreated from its stored vectors, because a vec0 table cannot be
    altered, and holds an empty class until the backfill runs. Elsewhere the column is nullable
    until the backfill has filled every row. DuckDB keeps it nullable because it cannot set a
    constraint on a table with an index.
    """
    for row, table in tables:
        if connection.dialect.name == "sqlite":
            if not has_vec0_column(connection, table.name, COLUMN):
                metric = row.metric_type or MetricType.COSINE
                count = recreate_vec0(
                    connection, table.name, row.dimensions, metric, VEC0_COLUMNS, VEC0_ADDED
                )
                logger.info(f"Added {COLUMN} to '{table.name}' ({count} rows).")
        else:
            add_column_if_missing(table.name, sa.Column(COLUMN, sa.String()), schema=table.schema)


def _backfill(
    connection: Connection,
    cdm: Session,
    tables: Sequence[sa.TableClause],
    batch_size: int = 5_000,
) -> None:
    """Set the concept class of every stored concept from the CDM.

    Parameters
    ----------
    connection : Connection
        Bound to the store, with the column already added.
    cdm : Session
        Session on the CDM database.
    tables : Sequence[sqlalchemy.TableClause]
        Embedding tables to fill.
    batch_size : int
        Stored concept ids looked up in the CDM per query.
    """
    for table in tables:
        filled = 0
        for classes in _classes_by_batch(connection, cdm, table, batch_size):
            by_class: defaultdict[str, list[int]] = defaultdict(list)
            for concept_id, concept_class in classes.items():
                by_class[concept_class].append(concept_id)
            for concept_class, concept_ids in by_class.items():
                connection.execute(
                    sa.update(table)
                    .where(table.c.concept_id.in_(concept_ids))
                    .values({COLUMN: concept_class})
                )
                filled += len(concept_ids)
        logger.info(f"Set the concept class of {filled} concepts in '{table.name}'.")
