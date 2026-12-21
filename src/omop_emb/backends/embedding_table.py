from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from typing import Any

from sqlalchemy import Boolean, Integer, String
from sqlalchemy.orm import DeclarativeBase, MappedColumn, mapped_column
from sqlalchemy.sql.type_api import TypeEngine


@dataclass(frozen=True)
class EmbeddingColumnSpec:
    """One concept-metadata column shared by every embedding table backend.

    Parameters
    ----------
    name : str
    type_ : type[TypeEngine]
        SQLAlchemy Core type used to build sqlite-vec's ``Table``.
    vec0_ddl : str
        DDL fragment after the column name in ``CREATE VIRTUAL TABLE ... USING vec0(...)``.
    """

    name: str
    type_: type[TypeEngine]
    vec0_ddl: str


CONCEPT_METADATA_COLUMNS: tuple[EmbeddingColumnSpec, ...] = (
    EmbeddingColumnSpec("concept_id", Integer, "INTEGER PRIMARY KEY"),
    EmbeddingColumnSpec("domain_id", String, "TEXT METADATA"),
    EmbeddingColumnSpec("vocabulary_id", String, "TEXT METADATA"),
    EmbeddingColumnSpec("is_standard", Boolean, "BOOLEAN METADATA"),
    EmbeddingColumnSpec("is_valid", Boolean, "BOOLEAN METADATA DEFAULT 1"),
    EmbeddingColumnSpec("is_classification", Boolean, "BOOLEAN METADATA DEFAULT 0"),
    EmbeddingColumnSpec("concept_class_id", String, "TEXT METADATA"),
)

EMBEDDING_COLUMN_NAME = "embedding"


def _check_columns_match_spec[T: type](cls: T) -> T:
    """Class decorator: assert cls's declared columns match CONCEPT_METADATA_COLUMNS.

    Works for both dataclasses (checked via ``fields()``) and SQLAlchemy
    mapped classes (checked via their ``MappedColumn`` attributes).
    """
    if is_dataclass(cls):
        declared = {f.name for f in fields(cls)}
    else:
        declared = {name for name, value in vars(cls).items() if isinstance(value, MappedColumn)}
    expected = {c.name for c in CONCEPT_METADATA_COLUMNS}
    assert declared == expected, (
        f"{cls.__name__} columns {declared} do not match CONCEPT_METADATA_COLUMNS {expected}."
    )
    return cls


@_check_columns_match_spec
@dataclass(frozen=True)
class ConceptEmbeddingRecord:
    """Concept metadata for a single embedding upsert row.

    Populated from the OMOP CDM by the caller (interface layer) before being
    passed to the backend.

    Attributes
    ----------
    concept_id : int
        OMOP concept ID.
    domain_id : str
        OMOP domain (e.g. ``'Condition'``, ``'Drug'``).
    vocabulary_id : str
        Source vocabulary (e.g. ``'SNOMED'``, ``'RxNorm'``).
    is_standard : bool
        Value derived from ``Concept.is_standard_expr()``.
    is_valid : bool
        Value derived from ``Concept.is_valid_expr()``.
    is_classification : bool
        Value derived from ``Concept.is_classification_expr()``.
    concept_class_id : str
        OMOP concept class (e.g. ``'Clinical Drug'``).
    """

    concept_id: int
    domain_id: str
    vocabulary_id: str
    is_standard: bool
    is_valid: bool
    concept_class_id: str
    is_classification: bool = False

    def matches_cdm_row(self, row: Any) -> bool:
        """Whether row's domain, vocabulary, class, standardness, validity and classification equal this record's.

        Parameters
        ----------
        row : Any
            CDM concept row with ``domain_id``, ``vocabulary_id``, ``concept_class_id``,
            ``is_standard``, ``is_valid`` and ``is_classification``.

        Returns
        -------
        bool
        """
        return (
            str(row.domain_id) == self.domain_id
            and str(row.vocabulary_id) == self.vocabulary_id
            and bool(row.is_standard) == self.is_standard
            and bool(row.is_valid) == self.is_valid
            and bool(row.is_classification) == self.is_classification
            and str(row.concept_class_id) == self.concept_class_id
        )


class EmbeddingTableBase(DeclarativeBase):
    pass


@_check_columns_match_spec
class ConceptEmbeddingMixin:
    """Shared columns present in every embedding table across all backends.

    Notes
    -----
    The ``embedding`` column is added by backend-specific subclasses because
    the column type differs (pgvector ``Vector(N)`` vs sqlite-vec
    ``LargeBinary``). It is always named :data:`EMBEDDING_COLUMN_NAME` so
    shared query helpers can reference it uniformly.

    Attributes
    ----------
    concept_id : int
        Primary key. OMOP concept ID.
    domain_id : str
        OMOP domain (e.g. ``'Condition'``, ``'Drug'``).
    vocabulary_id : str
        Source vocabulary (e.g. ``'SNOMED'``, ``'RxNorm'``).
    is_standard : bool
        Value derived from ``Concept.is_standard_expr()``.
    is_valid : bool
        Value derived from ``Concept.is_valid_expr()``.
    is_classification : bool
        Value derived from ``Concept.is_classification_expr()``.
    concept_class_id : str
        OMOP concept class (e.g. ``'Clinical Drug'``).
    """

    concept_id = mapped_column(Integer, primary_key=True)
    domain_id = mapped_column(String, nullable=False)
    vocabulary_id = mapped_column(String, nullable=False)
    is_standard = mapped_column(Boolean, nullable=False)
    is_valid = mapped_column(Boolean, nullable=False, server_default="true")
    is_classification = mapped_column(Boolean, nullable=False, server_default="false")
    concept_class_id = mapped_column(String, nullable=False)


class PGEmbeddingTable(ConceptEmbeddingMixin, EmbeddingTableBase):
    """Abstract base for pgvector embedding tables.

    Concrete per-model subclasses come from
    :func:`~omop_emb.backends.pgvector.pg_sql.pg_embedding_table_descriptor`,
    which adds the ``embedding`` column (type depends on dimensionality, so
    it can't be declared statically here: access it via
    ``getattr(table, EMBEDDING_COLUMN_NAME)``).
    """

    __abstract__ = True


class DuckDBVSSEmbeddingTable(ConceptEmbeddingMixin, EmbeddingTableBase):
    """Abstract base for DuckDB VSS embedding tables.

    Concrete per-model subclasses come from
    :func:`~omop_emb.backends.duckdbvss.duckdbvss_sql.duckdbvss_embedding_table_descriptor`,
    which adds the ``embedding`` column (a fixed-size ``FLOAT[N]`` array,
    size depends on dimensionality, so it can't be declared statically here).
    """

    __abstract__ = True
