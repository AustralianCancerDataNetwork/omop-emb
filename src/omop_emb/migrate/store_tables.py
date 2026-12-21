"""Helpers that revisions share to add a metadata column to every embedding table of a store."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import sqlalchemy as sa
from oa_configurator import database_config_name_of, physical_schema_of
from sqlalchemy import Connection, text
from sqlalchemy.orm import Session

from omop_emb.backends.sqlitevec.sqlitevec_sql import table_exists
from omop_emb.config import MetricType
from omop_emb.model_registry.model_registry_orm import ModelRegistry


@dataclass(frozen=True)
class Vec0Column:
    """One metadata column of a sqlite-vec table.

    Parameters
    ----------
    name : str
    ddl : str
        Column definition after the name in ``CREATE VIRTUAL TABLE ... USING vec0(...)``.
    initial : str
        SQL literal every existing row receives when the column is added.
    """

    name: str
    ddl: str
    initial: str = "NULL"


def stored_tables(
    connection: Connection, column: sa.Column
) -> list[tuple[ModelRegistry, sa.TableClause]]:
    """Registered models of the store, each with its embedding table when that exists.

    Parameters
    ----------
    connection : Connection
        Bound to the store.
    column : sqlalchemy.Column
        The column a revision adds, declared on the returned table next to ``concept_id``.
    """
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
                    name,
                    sa.column("concept_id", sa.Integer),
                    sa.column(column.name, column.type),
                    schema=schema,
                )
                found.append((row, table))
    return found


def has_vec0_column(connection: Connection, table: str, column: str) -> bool:
    """Whether the sqlite-vec table already has ``column``."""
    rows = connection.exec_driver_sql(f'PRAGMA table_info("{table}")')
    return column in {row[1] for row in rows}


def recreate_vec0(
    connection: Connection,
    table: str,
    dimensions: int,
    metric: MetricType,
    existing: Sequence[Vec0Column],
    added: Vec0Column,
) -> int:
    """Recreate a sqlite-vec table with one more metadata column.

    Returns the row count. A vec0 table cannot be altered or renamed, so the rows go through a
    staging table. The transaction is opened explicitly because the sqlite driver does not open
    one for DDL.

    Parameters
    ----------
    connection : Connection
        Bound to the store.
    table : str
        Name of the table to recreate.
    dimensions : int
        Vector dimensions of the table.
    metric : MetricType
        Distance metric the table declares.
    existing : Sequence[Vec0Column]
        Metadata columns the table has, starting with ``concept_id``.
    added : Vec0Column
        The column to add. Every row receives ``added.initial``.
    """
    staging = f"{table}__rebuild"
    old = ", ".join(column.name for column in existing)
    new = f"{old}, {added.name}, embedding"

    def create(name: str) -> str:
        definitions = ", ".join(f"{column.name} {column.ddl}" for column in (*existing, added))
        return (
            f'CREATE VIRTUAL TABLE "{name}" USING vec0({definitions}, '
            f"embedding FLOAT[{dimensions}] distance_metric={metric.value})"
        )

    if not getattr(connection.connection.dbapi_connection, "in_transaction", False):
        connection.exec_driver_sql("BEGIN IMMEDIATE")
    connection.execute(text(f'DROP TABLE IF EXISTS "{staging}"'))
    connection.execute(text(create(staging)))
    connection.execute(
        text(
            f'INSERT INTO "{staging}"({new}) SELECT {old}, {added.initial}, embedding FROM "{table}"'
        )
    )
    connection.execute(text(f'DROP TABLE "{table}"'))
    connection.execute(text(create(table)))
    connection.execute(text(f'INSERT INTO "{table}"({new}) SELECT {new} FROM "{staging}"'))
    count = connection.execute(text(f'SELECT count(*) FROM "{table}"')).scalar_one()
    connection.execute(text(f'DROP TABLE "{staging}"'))
    return int(count)
