"""Backend-agnostic database utilities shared across storage backends."""

from typing import Any

from omop_alchemy.cdm.query import ConceptColumns
from sqlalchemy import Column, Table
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


def concept_columns(columns: ColumnCollection[str, Column[Any]]) -> ConceptColumns:
    """Return the filterable concept columns of an embedding table.

    Parameters
    ----------
    columns : ColumnCollection[str, Column[Any]]
        ``embedding_table.c`` (Core) or ``sa.inspect(embedding_table).columns``
        (ORM). Both expose the TEmbeddingTable columns as real ``Column`` objects.

    Returns
    -------
    ConceptColumns
        Columns to pass to ``ConceptFilter.apply``.
    """
    return ConceptColumns(
        concept_id=columns.concept_id,
        domain_id=columns.domain_id,
        vocabulary_id=columns.vocabulary_id,
        is_standard=columns.is_standard,
        is_classification=columns.is_classification,
        concept_class_id=columns.concept_class_id,
        is_valid=columns.is_valid,
    )
