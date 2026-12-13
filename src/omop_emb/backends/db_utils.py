"""Backend-agnostic database utilities shared across storage backends."""

import json
from collections.abc import Sequence
from typing import Any

from oa_configurator import Dialect
from omop_alchemy.cdm.query import ConceptFilter
from sqlalchemy import (
    Column,
    ColumnElement,
    Integer,
    Select,
    Table,
    any_,
    bindparam,
    func,
    or_,
    select,
)
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.sql.base import ColumnCollection


def table_for(model: type[DeclarativeBase]) -> Table:
    """Return the Table a mapped class is bound to.

    Declarative bases type ``__table__`` as ``FromClause``; this narrows it.

    Parameters
    ----------
    model : type[DeclarativeBase]
        Mapped class.

    Returns
    -------
    Table

    Raises
    ------
    TypeError
        If the class is mapped to a selectable other than a Table.
    """
    table = model.__table__
    if not isinstance(table, Table):
        raise TypeError(f"{model.__name__} is not mapped to a Table")
    return table


def in_values(column: Column[Any], values: Sequence[Any], *, dialect: str) -> ColumnElement[bool]:
    """Return ``column IN values`` with values sent as one bind parameter, whatever their number.

    PostgreSQL and DuckDB compare against one array parameter
    (``= ANY(:values)``); SQLite reads one JSON text parameter through
    ``json_each``. All are semi-joins, so duplicate values never duplicate
    rows.

    Parameters
    ----------
    column : Column
        Integer or text column to filter.
    values : Sequence
        Values to match.
    dialect : str
        ``'postgresql'``, ``'sqlite'``, or ``'duckdb'``.

    Returns
    -------
    ColumnElement[bool]
    """
    cast_value = int if isinstance(column.type, Integer) else str
    plain = [cast_value(v) for v in values]
    if dialect == Dialect.POSTGRESQL:
        return column == any_(bindparam(None, plain, type_=ARRAY(column.type)))
    if dialect == Dialect.DUCKDB:
        return column == any_(bindparam(None, plain))
    if dialect == Dialect.SQLITE:
        listed = func.json_each(bindparam(None, json.dumps(plain))).table_valued("value")
        return column.in_(select(listed.c.value))
    raise ValueError(f"Unsupported dialect: {dialect}")


def apply_concept_filter_where(
    stmt: Select,
    columns: ColumnCollection[str, Column[Any]],
    concept_filter: ConceptFilter,
    *,
    dialect: str,
    inline_single_domain: bool = False,
) -> Select:
    """Apply concept_filter's WHERE-clause constraints to stmt.

    Parameters
    ----------
    stmt : Select
    columns : ColumnCollection[str, Column[Any]]
        ``embedding_table.c`` (Core) or ``sa.inspect(embedding_table).columns``
        (ORM). Both expose the TEmbeddingTable columns as real ``Column`` objects.
    concept_filter : ConceptFilter
    dialect : str
        ``'postgresql'``, ``'sqlite'``, or ``'duckdb'``.
    inline_single_domain : bool, optional
        Compare a filter with exactly one domain by equality with the domain
        written into the statement. The database can then prove that the
        query implies the predicate of a partial index, which it cannot for a
        bound parameter.

    Returns
    -------
    Select
    """
    if concept_filter.concept_ids is not None:
        stmt = stmt.where(
            in_values(columns.concept_id, concept_filter.concept_ids, dialect=dialect)
        )
    if concept_filter.domains is not None:
        if inline_single_domain and len(concept_filter.domains) == 1:
            (domain,) = concept_filter.domains
            stmt = stmt.where(
                columns.domain_id
                == bindparam(None, str(domain), type_=columns.domain_id.type, literal_execute=True)
            )
        else:
            stmt = stmt.where(in_values(columns.domain_id, concept_filter.domains, dialect=dialect))
    if concept_filter.vocabularies is not None:
        stmt = stmt.where(
            in_values(columns.vocabulary_id, concept_filter.vocabularies, dialect=dialect)
        )
    if concept_filter.require_standard:
        stmt = stmt.where(
            or_(columns.is_standard == True, columns.is_classification == True)
            if concept_filter.include_classification
            else columns.is_standard == True
        )
    if concept_filter.require_active:
        stmt = stmt.where(columns.is_valid == True)
    return stmt
