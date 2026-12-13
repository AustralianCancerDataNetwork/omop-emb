"""Backend-agnostic database utilities shared across storage backends."""

from typing import Any

from omop_alchemy.cdm.query import ConceptFilter
from omop_alchemy.statements import in_values
from sqlalchemy import (
    Column,
    Select,
    Table,
    bindparam,
    or_,
)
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


def apply_concept_filter_where(
    stmt: Select,
    columns: ColumnCollection[str, Column[Any]],
    concept_filter: ConceptFilter,
    *,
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
        stmt = stmt.where(in_values(columns.concept_id, concept_filter.concept_ids))
    if concept_filter.domains is not None:
        if inline_single_domain and len(concept_filter.domains) == 1:
            (domain,) = concept_filter.domains
            stmt = stmt.where(
                columns.domain_id
                == bindparam(None, str(domain), type_=columns.domain_id.type, literal_execute=True)
            )
        else:
            stmt = stmt.where(in_values(columns.domain_id, concept_filter.domains))
    if concept_filter.vocabularies is not None:
        stmt = stmt.where(in_values(columns.vocabulary_id, concept_filter.vocabularies))
    if concept_filter.require_standard:
        stmt = stmt.where(
            or_(columns.is_standard == True, columns.is_classification == True)
            if concept_filter.include_classification
            else columns.is_standard == True
        )
    if concept_filter.require_active:
        stmt = stmt.where(columns.is_valid == True)
    return stmt
