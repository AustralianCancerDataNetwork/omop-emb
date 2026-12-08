"""Row operations shared by backends that map each embedding table to an ORM class with a typed vector column."""

from __future__ import annotations

import logging
import typing
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

import numpy as np
from numpy import ndarray
from sqlalchemy import CursorResult, Insert, delete, func, inspect, select

from omop_emb.backends.base_backend import EmbeddingBackend
from omop_emb.backends.db_utils import apply_concept_filter_where, in_values
from omop_emb.backends.embedding_table import (
    EMBEDDING_COLUMN_NAME,
    ConceptEmbeddingRecord,
    EmbeddingTableBase,
)
from omop_emb.model_registry import EmbeddingModelRecord
from omop_emb.utils.embedding_utils import EmbeddingArray, EmbeddingConceptFilter

logger = logging.getLogger(__name__)


def _as_float32_array(value: object) -> ndarray:
    """Return a stored vector as a float32 array, converting driver vector types that expose ``to_numpy``."""
    to_numpy = getattr(value, "to_numpy", None)
    return np.asarray(to_numpy() if to_numpy else value, dtype=np.float32)


class VectorColumnEmbeddingBackend[TTable: EmbeddingTableBase](EmbeddingBackend[type[TTable]], ABC):
    """Backend whose embedding tables are ORM classes with a typed vector column.

    Implements the row operations once, against the backend's ``dialect``.
    """

    @abstractmethod
    def _upsert_statement(self, table: type[TTable], update_columns: Sequence[str]) -> Insert:
        """Return an ``INSERT`` into *table* that, on a ``concept_id`` conflict, overwrites *update_columns*.

        Upsert syntax differs between dialects, so the backend builds the statement.
        """

    def _upsert_embeddings_impl(
        self,
        *,
        model_record: EmbeddingModelRecord,
        records: Sequence[ConceptEmbeddingRecord],
        embeddings: EmbeddingArray,
    ) -> None:
        """Insert rows, updating those whose ``concept_id`` is already stored.

        Rows are sent as executemany parameter sets, which SQLAlchemy splits into
        batches below the database's bind-parameter limit, so any row count works.
        """
        table = self._storage_table(model_record)
        stmt = self._upsert_statement(
            table,
            ("domain_id", "vocabulary_id", "is_standard", "is_valid", EMBEDDING_COLUMN_NAME),
        )
        rows = [
            {
                "concept_id": rec.concept_id,
                "domain_id": rec.domain_id,
                "vocabulary_id": rec.vocabulary_id,
                "is_standard": rec.is_standard,
                "is_valid": rec.is_valid,
                EMBEDDING_COLUMN_NAME: emb.tolist(),
            }
            for rec, emb in zip(records, embeddings)
        ]
        try:
            with self.emb_session_factory.begin() as session:
                session.execute(stmt, rows)
        except Exception as exc:
            logger.error("Failed to upsert embeddings for '%s': %s", model_record.model_name, exc)
            raise

    def _delete_embeddings_impl(
        self,
        *,
        model_record: EmbeddingModelRecord,
        concept_ids: Sequence[int],
    ) -> int:
        table = self._storage_table(model_record)
        columns = inspect(table).columns
        with self.emb_session_factory.begin() as session:
            # A DML statement returns a CursorResult, which carries rowcount.
            result = session.execute(
                delete(table).where(
                    in_values(columns.concept_id, concept_ids, dialect=self.dialect)
                )
            )
            return int(typing.cast(CursorResult[typing.Any], result).rowcount)

    def _get_embeddings_by_concept_ids_impl(
        self,
        model_record: EmbeddingModelRecord,
        concept_ids: Sequence[int],
    ) -> Mapping[int, ndarray]:
        table = self._storage_table(model_record)
        columns = inspect(table).columns
        with self.emb_session_factory() as session:
            rows = session.execute(
                select(columns.concept_id, columns[EMBEDDING_COLUMN_NAME]).where(
                    in_values(columns.concept_id, concept_ids, dialect=self.dialect)
                )
            ).all()
        return {int(row[0]): _as_float32_array(row[1]) for row in rows}

    def _has_any_embeddings_impl(self, *, model_record: EmbeddingModelRecord) -> bool:
        columns = inspect(self._storage_table(model_record)).columns
        with self.emb_session_factory() as session:
            return session.execute(select(columns.concept_id).limit(1)).first() is not None

    def _get_all_stored_concept_ids_impl(self, *, model_record: EmbeddingModelRecord) -> set[int]:
        columns = inspect(self._storage_table(model_record)).columns
        with self.emb_session_factory() as session:
            return {int(row[0]) for row in session.execute(select(columns.concept_id))}

    def _get_concept_ids_matching_filter_impl(
        self,
        *,
        model_record: EmbeddingModelRecord,
        concept_filter: EmbeddingConceptFilter,
    ) -> set[int]:
        columns = inspect(self._storage_table(model_record)).columns
        stmt = apply_concept_filter_where(
            select(columns.concept_id), columns, concept_filter, dialect=self.dialect
        )
        with self.emb_session_factory() as session:
            return {int(row[0]) for row in session.execute(stmt)}

    def _get_concept_filter_metadata_impl(
        self,
        *,
        model_record: EmbeddingModelRecord,
        concept_ids: Sequence[int],
    ) -> Mapping[int, ConceptEmbeddingRecord]:
        if not concept_ids:
            return {}
        columns = inspect(self._storage_table(model_record)).columns
        stmt = apply_concept_filter_where(
            select(
                columns.concept_id,
                columns.domain_id,
                columns.vocabulary_id,
                columns.is_standard,
                columns.is_valid,
            ),
            columns,
            EmbeddingConceptFilter(concept_ids=tuple(concept_ids)),
            dialect=self.dialect,
        )
        with self.emb_session_factory() as session:
            rows = session.execute(stmt).all()
        return {
            int(row[0]): ConceptEmbeddingRecord(
                concept_id=int(row[0]),
                domain_id=row[1] or "",
                vocabulary_id=row[2] or "",
                is_standard=bool(row[3]),
                is_valid=bool(row[4]),
            )
            for row in rows
        }

    def _get_embedding_count_by_vocabulary_impl(
        self, *, model_record: EmbeddingModelRecord
    ) -> Mapping[str, int]:
        columns = inspect(self._storage_table(model_record)).columns
        stmt = select(columns.vocabulary_id, func.count(columns.concept_id)).group_by(
            columns.vocabulary_id
        )
        with self.emb_session_factory() as session:
            rows = session.execute(stmt).all()
        return {row[0]: int(row[1]) for row in rows}
