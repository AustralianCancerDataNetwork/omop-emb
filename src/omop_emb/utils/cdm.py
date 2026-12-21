"""OMOP CDM utilities. Since embeddings and OMOP CDM are separate, we have this helper utility in case we need to query the OMOP CDM."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy import ndarray
from omop_alchemy.cdm.model.vocabulary import Concept
from omop_alchemy.cdm.query import ConceptFilter
from sqlalchemy import Row, Select, select
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

if TYPE_CHECKING:
    from omop_emb.backends.base_backend import EmbeddingStoreReader

logger = logging.getLogger(__name__)


def streamed(stmt: Select, batch_size: int) -> Select:
    """Return *stmt* with server-side cursor streaming enabled."""
    return stmt.execution_options(stream_results=True, yield_per=batch_size)


def concept_embedding_projection() -> Select:
    """Select CDM fields and canonical derived flags used for embeddings."""

    return select(
        Concept.concept_id,
        Concept.concept_name,
        Concept.domain_id,
        Concept.vocabulary_id,
        Concept.standard_concept,
        Concept.invalid_reason,
        Concept.is_standard_expr().label("is_standard"),
        Concept.is_valid_expr().label("is_valid"),
        Concept.is_classification_expr().label("is_classification"),
        Concept.concept_class_id,
    )


CDMSessionFactory = Callable[[], Session]
"""Zero-argument callable returning a CDM session, e.g. from
``omop_alchemy.cross_database.cdm_sessionmaker``, which sends vocabulary reads
to whichever database hosts the vocabulary."""


def check_concept_cdm(cdm_session_factory: CDMSessionFactory) -> None:
    """Verify the OMOP CDM Concept table is reachable.

    Raises RuntimeError with a human-friendly message when the schema is
    missing, so callers can fail fast before expensive setup (e.g. model
    registration).
    """
    try:
        with cdm_session_factory() as session:
            session.execute(select(Concept.concept_id).limit(1))
    except DBAPIError as e:
        error_msg = str(e).lower()
        if "does not exist" in error_msg or "no such table" in error_msg:
            logger.error("Database schema is missing! Did you forget to run the ingestion CLI?")
            raise RuntimeError("Database not initialized.") from e
        raise


def fetch_cdm_concepts_for_filter(
    concept_filter: ConceptFilter | None,
    cdm_session_factory: CDMSessionFactory,
) -> dict[int, Row]:
    """Return CDM rows matching *concept_filter*, keyed by concept_id.

    Selects all columns needed for both concept name lookup and embedding
    metadata (domain_id, vocabulary_id, canonical is_standard/is_valid flags),
    while retaining the underlying OMOP flag columns for existing callers.
    """
    query = concept_embedding_projection()
    if concept_filter is not None:
        query = concept_filter.apply(query)
    with cdm_session_factory() as session:
        return {row.concept_id: row for row in session.execute(query)}


def iter_cdm_concepts_for_filter(
    concept_filter: ConceptFilter | None,
    cdm_session_factory: CDMSessionFactory,
    chunk_size: int = 5_000,
) -> Iterator[Row]:
    """Stream CDM concept rows matching *concept_filter*, server-side chunked.

    Uses ``yield_per`` so the database driver fetches *chunk_size* rows at a
    time instead of buffering the full result set.  The session is held open
    for the lifetime of the generator.
    """
    query = concept_embedding_projection()
    if concept_filter is not None:
        query = concept_filter.apply(query)
    with cdm_session_factory() as session:
        yield from session.execute(streamed(query, chunk_size))


def count_missing_concepts(
    concept_filter: ConceptFilter | None,
    cdm_session_factory: CDMSessionFactory,
    embedded_ids: set[int],
    chunk_size: int = 10_000,
) -> int:
    """Return how many CDM concepts match *concept_filter* but lack an embedding.

    Streams only ``concept_id`` (one integer column) and checks each against
    *embedded_ids* via O(1) set lookup, far cheaper than fetching full rows.
    """
    query = select(Concept.concept_id)
    if concept_filter is not None:
        query = concept_filter.apply(query)
    count = 0
    with cdm_session_factory() as session:
        for row in session.execute(streamed(query, chunk_size)):
            if row.concept_id not in embedded_ids:
                count += 1
    return count


def fetch_cdm_concept_ids(
    concept_filter: ConceptFilter | None,
    cdm_session_factory: CDMSessionFactory,
    chunk_size: int = 100_000,
) -> ndarray:
    """Return the sorted concept IDs matching *concept_filter* as an ``int64`` array.

    Streams only ``concept_id`` and never builds a Python collection of the
    IDs, so memory stays at 8 bytes per concept.
    """
    query = select(Concept.concept_id)
    if concept_filter is not None:
        query = concept_filter.apply(query)
    chunks: list[ndarray] = []
    with cdm_session_factory() as session:
        for part in session.execute(streamed(query, chunk_size)).scalars().partitions():
            chunks.append(np.asarray(part, dtype=np.int64))
    if not chunks:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(chunks))


@dataclass(frozen=True)
class CDMScope:
    """Which stored concepts the CDM lacks, as a filter that leaves them out.

    The embedding store and the CDM are separate databases, so either can hold
    concepts the other lacks. The scope is a snapshot of that difference by
    concept ID. The stored vocabulary, domain and flags are not compared.

    Attributes
    ----------
    concept_filter : ConceptFilter or None
        Admits exactly the stored concepts the CDM has, or ``None`` when the
        CDM has every stored concept. It lists whichever of the present and
        the missing concepts is shorter, so the list sent to the database is
        as short as it can be.
    n_stored_concepts : int
        Number of stored concepts.
    n_missing_concepts : int
        Number of stored concepts the CDM lacks.
    missing_vocabularies : tuple[str, ...]
        Stored vocabularies of which the CDM has no concept.
    """

    concept_filter: ConceptFilter | None
    n_stored_concepts: int
    n_missing_concepts: int
    missing_vocabularies: tuple[str, ...]

    @classmethod
    def build(
        cls,
        backend: EmbeddingStoreReader,
        *,
        model_name: str,
        cdm_session_factory: CDMSessionFactory,
        chunk_size: int = 100_000,
    ) -> CDMScope:
        """Look the stored concept IDs of *model_name* up in the CDM, one stored vocabulary at a time.

        Parameters
        ----------
        backend : EmbeddingStoreReader
            Store to read the stored concept IDs from.
        model_name : str
            Canonical model name including tag.
        cdm_session_factory : CDMSessionFactory
            Opens sessions on the CDM.
        chunk_size : int, optional
            Concept IDs per CDM lookup.

        Returns
        -------
        CDMScope
        """
        present: list[ndarray] = []
        missing: list[ndarray] = []
        missing_vocabularies: list[str] = []
        n_stored = n_missing = 0
        for vocabulary in sorted(backend.get_embedding_count_by_vocabulary(model_name=model_name)):
            ids = backend.get_stored_concept_ids(
                model_name=model_name, concept_filter=ConceptFilter(vocabularies=(vocabulary,))
            )
            stored = np.fromiter(ids, dtype=np.int64, count=len(ids))
            found = np.isin(
                stored,
                cls._cdm_ids_among(stored, cdm_session_factory, chunk_size),
                assume_unique=True,
            )
            n_stored += len(stored)
            n_missing += int(len(stored) - found.sum())
            if not found.any():
                missing_vocabularies.append(vocabulary)
                continue
            present.append(stored[found])
            missing.append(stored[~found])

        present_ids = np.concatenate(present) if present else np.empty(0, dtype=np.int64)
        missing_ids = np.concatenate(missing) if missing else np.empty(0, dtype=np.int64)
        concept_filter: ConceptFilter | None = None
        if n_missing:
            if len(missing_ids) + len(missing_vocabularies) < len(present_ids):
                concept_filter = ConceptFilter(
                    excluded_concept_ids=tuple(missing_ids.tolist()) or None,
                    excluded_vocabularies=tuple(missing_vocabularies) or None,
                )
            else:
                concept_filter = ConceptFilter(concept_ids=tuple(present_ids.tolist()))
        return cls(
            concept_filter=concept_filter,
            n_stored_concepts=n_stored,
            n_missing_concepts=n_missing,
            missing_vocabularies=tuple(missing_vocabularies),
        )

    @staticmethod
    def _cdm_ids_among(
        concept_ids: ndarray, cdm_session_factory: CDMSessionFactory, chunk_size: int
    ) -> ndarray:
        """Return those of *concept_ids* that the CDM holds, looked up by ID in chunks."""
        found = [
            fetch_cdm_concept_ids(
                ConceptFilter(concept_ids=tuple(concept_ids[start : start + chunk_size].tolist())),
                cdm_session_factory,
            )
            for start in range(0, len(concept_ids), chunk_size)
        ]
        return np.concatenate(found) if found else np.empty(0, dtype=np.int64)

    def narrow(self, concept_filter: ConceptFilter | None) -> ConceptFilter | None:
        """Return *concept_filter* limited to the concepts the CDM has.

        Parameters
        ----------
        concept_filter : ConceptFilter, optional
            The caller's constraints.

        Returns
        -------
        ConceptFilter or None
            *concept_filter* unchanged when the CDM has every stored concept.
        """
        if self.concept_filter is None:
            return concept_filter
        if concept_filter is None or concept_filter.is_empty():
            return self.concept_filter
        return self.concept_filter.intersect(concept_filter)

    def describe_gap(self) -> str:
        """Return a one-line summary of the concepts the CDM lacks."""
        text = (
            f"{self.n_missing_concepts:,} of {self.n_stored_concepts:,} stored concepts "
            "are not in the CDM"
        )
        if self.missing_vocabularies:
            text += (
                f" (vocabularies without any CDM concept: {', '.join(self.missing_vocabularies)})"
            )
        return text
