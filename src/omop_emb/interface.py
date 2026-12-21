"""Public reader and writer interfaces for omop-emb.

Design
------
* The reader interface accepts any ``EmbeddingStoreReader`` (a reader or a
  writer store); the writer interface requires an ``EmbeddingBackend`` opened
  for writing. Both are backend-agnostic.
* Table identity is ``(model_name, provider_type)``: one row per model in the
  registry. ``metric_type`` is supplied by the caller at query time.
* ``cdm_session_factory`` is **optional** on the reader interface.  When provided,
  KNN results are enriched with ``concept_name`` from the CDM.  When absent,
  ``NearestConceptMatch.concept_name`` is ``None``.
  ``domain_id``, ``vocabulary_id``, ``is_standard``, and ``is_active`` come
  from the embedding table directly and are always populated regardless.
  These attributes are necessary to be in the embedding table for filtering
  without round-tripping to the CDM, and are populated from the CDM at ingestion time.
* ``cdm_session_factory`` is **required** by the methods that read concepts
  from the CDM to decide what to embed, and they raise without it. It is
  given once, on the constructor.
* Model calling is entirely ``omop_llm.ModelBackend``'s job (construction,
  canonicalization, dimension discovery, batched embedding calls). The writer
  interface builds one at construction time and owns only the domain logic
  ``omop_llm`` doesn't: role-based text prefixing and shape validation.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace as dc_replace
from datetime import datetime
from typing import (
    TYPE_CHECKING,
)

import numpy as np
from numpy import ndarray
from oa_configurator import ResolvedModel
from omop_alchemy.cdm.query import ConceptFilter
from omop_llm import EmbeddingRole, ModelBackend, build_model_backend_from_resolved
from omop_llm.providers import canonical_model_name as resolve_canonical_model_name
from sqlalchemy import Row

from omop_emb.backends.base_backend import (
    CompactionResult,
    ConceptEmbeddingRecord,
    EmbeddingBackend,
    EmbeddingModelRecord,
    EmbeddingStoreReader,
    search_nearest,
)
from omop_emb.backends.index_config import IndexConfig
from omop_emb.config import BackendType, MetricType, SearchMode, VectorPrecision
from omop_emb.utils.cdm import (
    CDMScope,
    CDMSessionFactory,
    count_missing_concepts,
    fetch_cdm_concepts_for_filter,
    iter_cdm_concepts_for_filter,
)
from omop_emb.utils.embedding_utils import (
    EmbeddingArray,
    NearestConceptMatch,
    as_embedding_array,
)

if TYPE_CHECKING:
    from omop_emb.storage.faiss import FAISSCache

logger = logging.getLogger(__name__)


def _resolve_k(k: int | None, default: int) -> int:
    """Resolve the number of nearest neighbours to request.

    *k* wins when given; falls back to *default*. The resolved value must be
    positive.
    """
    resolved = default if k is None else k
    if resolved <= 0:
        raise ValueError("k must be greater than zero.")
    return resolved


# ---------------------------------------------------------------------------
# Reader interface
# ---------------------------------------------------------------------------


class EmbeddingReaderInterface[S: EmbeddingStoreReader]:
    """Backend-neutral read interface for embedding search and retrieval.

    Generic over the store type ``S`` it holds, so ``backend`` keeps the type
    of the store passed in.

    Parameters
    ----------
    backend : S
        Store from ``open_vector_store_reader()`` or ``open_vector_store_writer()``.
    metric_type : MetricType
        Distance metric used for KNN queries and validated against the registry.
    cdm_session_factory : CDMSessionFactory, optional
        Opens sessions on the user's OMOP CDM, e.g. from
        ``omop_alchemy.cross_database.cdm_sessionmaker``.  When provided, KNN
        results are enriched with ``concept_name`` from the CDM.  When absent,
        ``concept_name`` is ``None``. ``domain_id``, ``vocabulary_id``,
        ``is_standard``, and ``is_active`` are populated directly from the
        embedding table by the backend.
    model : str
        Model name that is expected to be canonicalized by the constructor.
        A possibly-canonical name is accepted as we cannot know if canonical or not.
    provider_type : str, optional
        omop-llm provider key. Defaults to ``'ollama'``.
    k : int
        Default number of nearest neighbors to return.
    faiss_cache_dir : str, optional
        Optional directory for FAISS index caching.  If provided, the interface
        will attempt to use FAISS for faster KNN search.  Only supported
        if the 'faiss' package is installed.
    """

    def __init__(
        self,
        model: str,
        backend: S,
        metric_type: MetricType,
        *,
        cdm_session_factory: CDMSessionFactory | None = None,
        provider_type: str = "ollama",
        k: int = EmbeddingBackend.DEFAULT_K_NEAREST,
        faiss_cache_dir: str | None = None,
    ):
        canonical_model_name = resolve_canonical_model_name(provider_type, model)

        self._backend = backend

        if not isinstance(metric_type, MetricType):
            raise TypeError(
                f"metric_type must be an instance of MetricType Enum, got {type(metric_type).__name__}"
            )
        self._metric_type = metric_type
        self._provider_type = provider_type
        self._canonical_model_name = canonical_model_name
        self._k = k
        self._cdm_session_factory = cdm_session_factory
        self._cdm_scope: tuple[datetime | None, CDMScope] | None = None
        self._cdm_scope_lock = threading.Lock()
        self._cdm_gap_reported = False

        self._faiss_cache: FAISSCache | None = None
        if faiss_cache_dir is not None:
            try:
                from omop_emb.storage.faiss import FAISSCache as _FAISSCache

                self._faiss_cache = _FAISSCache(
                    model_name=canonical_model_name,
                    cache_dir=faiss_cache_dir,
                )
            except ImportError as exc:
                raise ImportError(
                    "faiss_cache_dir was provided but the 'faiss' package is not installed. "
                    "Install it with: pip install omop-emb[faiss-cpu]"
                ) from exc

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def backend(self) -> S:
        return self._backend

    @property
    def backend_type(self) -> BackendType:
        return self._backend.backend_type

    @property
    def metric_type(self) -> MetricType:
        return self._metric_type

    @property
    def canonical_model_name(self) -> str:
        return self._canonical_model_name

    @property
    def provider_type(self) -> str:
        return self._provider_type

    # ------------------------------------------------------------------
    # Embedding generation (static -> no interface instance required)
    # ------------------------------------------------------------------

    @staticmethod
    def generate_embeddings(
        model_backend: ModelBackend,
        text: str | list[str] | tuple[str, ...],
        *,
        role: EmbeddingRole,
        batch_size: int | None = None,
    ) -> EmbeddingArray:
        """Embed *text* against *model_backend*, validating the resulting shape.

        Callable without an interface instance for callers that hold a
        ``ModelBackend`` directly (e.g. on-the-fly query embedding against a
        registry-resolved model, decoupled from any specific write session).
        Role-prefix application is ``model_backend``'s own job (see
        ``ModelBackend.embed_texts``'s ``role`` parameter); this method only
        forwards *role* and validates the returned shape.

        Parameters
        ----------
        model_backend : omop_llm.ModelBackend
            Backend to generate embeddings with.
        text : str | list[str] | tuple[str, ...]
            Input text(s) to embed.
        role : omop_llm.EmbeddingRole
            Role of the input text(s), used by *model_backend* to apply a
            configured prefix.
        batch_size : int, optional
            Forwarded to ``ModelBackend.embed_texts``.

        Returns
        -------
        EmbeddingArray
            Float32 array of shape ``(n_texts, embedding_dim)``.

        Raises
        ------
        RuntimeError
            If the model returns something other than a finite 2-D array, or a
            different number of vectors than texts.
        """
        if isinstance(text, str):
            text_tuple: tuple[str, ...] = (text,)
        else:
            text_tuple = tuple(text)

        vectors = model_backend.embed_texts(list(text_tuple), role=role, batch_size=batch_size)

        try:
            result = as_embedding_array(vectors)
        except ValueError as exc:
            # Adhere to the shape of consumers of this interface
            raise RuntimeError(str(exc)) from exc
        if result.shape[0] != len(text_tuple):
            raise RuntimeError(f"Expected {len(text_tuple)} embeddings, got {result.shape[0]}")
        return result

    # ------------------------------------------------------------------
    # Registry queries
    # ------------------------------------------------------------------

    def is_model_registered(self) -> bool:
        return self._backend.get_registered_model(model_name=self.canonical_model_name) is not None

    def has_any_embeddings(self) -> bool:
        return self._backend.has_any_embeddings(model_name=self.canonical_model_name)

    def get_embedding_count(self) -> int:
        return self._backend.get_embedding_count(model_name=self.canonical_model_name)

    def get_embedding_count_by_vocabulary(self) -> Mapping[str, int]:
        """Return stored embedding counts grouped by vocabulary_id.

        Returns
        -------
        Mapping[str, int]
            ``vocabulary_id`` to embedding count, for every vocabulary with at
            least one stored embedding.
        """
        return self._backend.get_embedding_count_by_vocabulary(model_name=self.canonical_model_name)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def get_nearest_concepts(
        self,
        query_embedding: EmbeddingArray,
        *,
        concept_filter: ConceptFilter | None = None,
        k: int | None = None,
        faiss_index_config: IndexConfig | None = None,
        search_mode: SearchMode = SearchMode.APPROXIMATE,
        distinct: bool = False,
        exclude_concept_ids: Sequence[int] | None = None,
        cdm_concepts_only: bool = False,
    ) -> tuple[tuple[NearestConceptMatch, ...], ...]:
        """Return nearest stored concepts for each query embedding row.

        Parameters
        ----------
        query_embedding : ndarray
            Shape ``(Q, D)``, Q query vectors of dimension D.  D must match the embedding dimension for the registered model.
        concept_filter : ConceptFilter, optional
            Restricts which concepts can appear in the results.
        k : int, optional
            Number of nearest neighbors (defaults to interface-level *k*).
        faiss_index_config : IndexConfig, optional
            Required if a FAISS cache is configured on this interface.
        search_mode : SearchMode, optional
            ``APPROXIMATE`` (default) lets an approximate index select the
            matches. ``EXHAUSTIVE`` evaluates every eligible vector and raises
            if the selected index cannot be bypassed. FLAT indexes and
            filtered DuckDB queries are always exhaustive.
        distinct : bool, optional
            Keep one match per concept name. This relies on ``concept_name``
            being the only embedded text: same-name concepts then have
            identical vectors and exactly equal similarity, which is how they
            are recognised. The kept match is a standard or classification
            concept, then the lowest concept ID.
        exclude_concept_ids : Sequence[int], optional
            One concept ID per query row, left out of that row's matches
            before any collapsing.
        cdm_concepts_only : bool, optional
            Return only concepts the CDM also holds, compared by concept ID.
            It is evaluated before the top-k cut, so rows stay full, and needs
            the interface to have a CDM session factory. See
            :meth:`refresh_cdm_scope`. The default searches every stored concept.

        Returns
        -------
        Tuple[Tuple[NearestConceptMatch, ...], ...]
            Shape ``(Q, ≤k)``. Each row is ordered by descending similarity,
            then ascending concept ID. A short row in exhaustive search means
            fewer than *k* eligible concepts exist. An approximate search may
            return a short row even if more eligible concepts exist.
            Exhaustive pgvector and DuckDB queries choose the lowest concept
            IDs when a distance tie crosses the cutoff. Approximate indexes
            choose which tied matches reach the cutoff.
            ``domain_id``, ``vocabulary_id``, ``is_standard``,
            and ``is_active`` are always populated from the embedding table.
            ``concept_name`` is ``None`` if no CDM engine was provided to the
            interface.
        """
        effective_k = _resolve_k(k, self._k)
        if cdm_concepts_only:
            concept_filter = self._narrow_to_cdm(concept_filter)

        faiss_cache = self._faiss_cache
        if faiss_cache is not None:
            if faiss_index_config is None:
                raise ValueError(
                    "faiss_index_config is required when a FAISS cache is configured. "
                    "Pass FlatIndexConfig() for exact search or HNSWIndexConfig(metric_type=...) "
                    "for approximate search."
                )
            record = self._backend.get_registered_model(model_name=self.canonical_model_name)
            if record is not None and faiss_cache.is_fresh(
                record, self._metric_type, faiss_index_config
            ):
                logger.info(
                    "Using FAISS cache for search (model='%s', cache='%s').",
                    self.canonical_model_name,
                    faiss_cache.model_dir,
                )

                def search(batch: EmbeddingArray, limit: int):
                    return faiss_cache.search(
                        batch,
                        limit,
                        self._metric_type,
                        faiss_index_config,
                        concept_filter=concept_filter,
                        backend=self._backend,
                        search_mode=search_mode,
                    )

                return self._enrich(
                    search_nearest(
                        search,
                        as_embedding_array(query_embedding),
                        effective_k,
                        distinct=distinct,
                        exclude_ids=exclude_concept_ids,
                    )
                )

        raw = self._backend.get_nearest_concepts(
            model_name=self.canonical_model_name,
            metric_type=self._metric_type,
            query_embeddings=query_embedding,
            concept_filter=concept_filter,
            k=effective_k,
            search_mode=search_mode,
            distinct=distinct,
            exclude_concept_ids=exclude_concept_ids,
        )
        return self._enrich(raw)

    def get_nearest_concepts_from_query_texts(
        self,
        query_texts: str | tuple[str, ...] | list[str],
        model_backend: ModelBackend | None = None,
        *,
        concept_filter: ConceptFilter | None = None,
        batch_size: int | None = None,
        k: int | None = None,
        faiss_index_config: IndexConfig | None = None,
        search_mode: SearchMode = SearchMode.APPROXIMATE,
        distinct: bool = False,
        cdm_concepts_only: bool = False,
    ) -> tuple[tuple[NearestConceptMatch, ...], ...]:
        """Embed *query_texts* then search for nearest concepts."""
        if model_backend is None:
            raise ValueError(
                "model_backend is required (EmbeddingReaderInterface has no default backend)."
            )
        if isinstance(query_texts, str):
            query_texts = (query_texts,)
        query_embeddings = self.generate_embeddings(
            model_backend,
            tuple(query_texts),
            role=EmbeddingRole.QUERY,
            batch_size=batch_size,
        )
        return self.get_nearest_concepts(
            query_embedding=query_embeddings,
            concept_filter=concept_filter,
            k=k,
            faiss_index_config=faiss_index_config,
            search_mode=search_mode,
            distinct=distinct,
            cdm_concepts_only=cdm_concepts_only,
        )

    def get_embeddings_by_concept_ids(
        self,
        concept_ids: tuple[int, ...],
    ) -> Mapping[int, ndarray]:
        return self._backend.get_embeddings_by_concept_ids(
            model_name=self.canonical_model_name,
            concept_ids=concept_ids,
        )

    def get_similar_concepts(
        self,
        concept_ids: int | Sequence[int],
        k: int | None = None,
        *,
        concept_filter: ConceptFilter | None = None,
        faiss_index_config: IndexConfig | None = None,
        search_mode: SearchMode = SearchMode.APPROXIMATE,
        distinct: bool = False,
        cdm_concepts_only: bool = False,
    ) -> tuple[tuple[NearestConceptMatch, ...], ...]:
        """Return nearest stored concepts for one or more already-embedded concepts.

        Convenience wrapper around :meth:`get_nearest_concepts`: resolves each
        of *concept_ids* to its own stored embedding (via
        :meth:`get_embeddings_by_concept_ids`) instead of requiring the caller
        to fetch and pass a raw vector. Each concept is excluded from its own
        row of results.

        Parameters
        ----------
        concept_ids : int or sequence of int
            One or more concept IDs to search neighbours for. Every ID must
            already have a stored embedding. A bare ``int`` is treated as a
            single-element sequence.
        k : int, optional
            Number of nearest neighbours to return per query concept (defaults
            to interface-level *k*).
        concept_filter : ConceptFilter, optional
            Restricts which concepts can appear in the results.
        faiss_index_config : IndexConfig, optional
            Required only if a FAISS cache is configured on this interface.
        search_mode : SearchMode, optional
            Search mode passed through to :meth:`get_nearest_concepts`.
        distinct : bool, optional
            Keep one match per concept name, as in :meth:`get_nearest_concepts`.
            The query concept is removed first, so a same-name concept can
            still appear once.
        cdm_concepts_only : bool, optional
            Return only concepts the CDM also holds, as in :meth:`get_nearest_concepts`.

        Returns
        -------
        Tuple[Tuple[NearestConceptMatch, ...], ...]
            Shape ``(Q, ≤k)`` where ``Q == len(concept_ids)`` (``1`` for a bare
            ``int``), in the same order as *concept_ids*. Each row excludes its
            own query concept.

        Raises
        ------
        ValueError
            If *concept_ids* is empty, or any entry has no stored embedding.
        """
        ids = (concept_ids,) if isinstance(concept_ids, int) else tuple(concept_ids)
        if not ids:
            raise ValueError("concept_ids must be non-empty.")

        stored = self.get_embeddings_by_concept_ids(ids)
        missing = [cid for cid in ids if cid not in stored]
        if missing:
            raise ValueError(f"No stored embedding for concept_ids: {missing}")

        vectors = as_embedding_array([stored[cid] for cid in ids])
        effective_k = _resolve_k(k, self._k)

        return self.get_nearest_concepts(
            vectors,
            concept_filter=concept_filter,
            k=effective_k,
            faiss_index_config=faiss_index_config,
            search_mode=search_mode,
            distinct=distinct,
            exclude_concept_ids=ids,
            cdm_concepts_only=cdm_concepts_only,
        )

    def get_joint_embedding(
        self,
        concept_ids: tuple[int, ...],
        weights: tuple[float, ...] | None = None,
    ) -> np.ndarray:
        """Return the (optionally weighted) centroid of stored concept embeddings.

        Parameters
        ----------
        concept_ids : tuple of int
            Concept IDs whose stored embeddings should be combined. Must be
            non-empty, and every ID must already have a stored embedding for
            the interface's model.
        weights : tuple of float, optional
            Per-concept weight, same length as *concept_ids*. Defaults to an
            unweighted mean.

        Returns
        -------
        ndarray
            Shape ``(D,)`` centroid vector, suitable as a single query row for
            :meth:`get_nearest_concepts`. Not normalised: backends compute
            cosine distance directly from raw vectors (and the FAISS cache
            normalises query vectors internally for ``COSINE``), so this
            method has no normalisation to do regardless of ``metric_type``.

        Raises
        ------
        ValueError
            If *concept_ids* is empty, *weights* has a mismatched length,
            *weights* sums to zero, or any *concept_ids* entry has no stored
            embedding.
        """
        if not concept_ids:
            raise ValueError("concept_ids must be non-empty.")
        if weights is not None and len(weights) != len(concept_ids):
            raise ValueError(
                f"weights must have the same length as concept_ids "
                f"({len(weights)} != {len(concept_ids)})."
            )
        if weights is not None and sum(weights) == 0:
            raise ValueError("weights sum to zero; cannot compute a weighted average.")

        vectors_by_id = self.get_embeddings_by_concept_ids(concept_ids)
        missing = [cid for cid in concept_ids if cid not in vectors_by_id]
        if missing:
            raise ValueError(f"No stored embedding for concept_ids: {missing}")

        vectors = np.asarray([vectors_by_id[cid] for cid in concept_ids], dtype=np.float64)
        return np.average(vectors, axis=0, weights=weights)

    # ------------------------------------------------------------------
    # Concepts without embedding (requires CDM)
    # ------------------------------------------------------------------

    def _require_cdm(self) -> CDMSessionFactory:
        """The CDM session factory, required by the methods that read concepts.

        Raises
        ------
        ValueError
            If the interface was built without ``cdm_session_factory``.
        """
        if self._cdm_session_factory is None:
            raise ValueError(
                f"{type(self).__name__} was built without cdm_session_factory, which this "
                "method needs to read concepts from the CDM."
            )
        return self._cdm_session_factory

    def get_concepts_without_embedding(
        self,
        *,
        concept_filter: ConceptFilter | None = None,
    ) -> Mapping[int, Row]:
        """Return CDM rows for concepts lacking embeddings, keyed by concept_id.

        Each row contains concept name and filter metadata, including canonical
        standardness and validity derived by omop-alchemy.
        """
        all_concepts = fetch_cdm_concepts_for_filter(
            concept_filter=concept_filter,
            cdm_session_factory=self._require_cdm(),
        )
        if not all_concepts:
            return {}

        stored_filter = None
        if concept_filter is not None and concept_filter.concept_ids is not None:
            stored_filter = ConceptFilter(concept_ids=tuple(all_concepts))
        embedded_ids = self._backend.get_stored_concept_ids(
            model_name=self.canonical_model_name, concept_filter=stored_filter
        )
        return {cid: row for cid, row in all_concepts.items() if cid not in embedded_ids}

    def count_concepts_without_embedding(
        self,
        *,
        concept_filter: ConceptFilter | None = None,
    ) -> int:
        """Return how many CDM concepts match *concept_filter* but lack an embedding."""
        stored_filter = None
        if concept_filter is not None and concept_filter.concept_ids is not None:
            stored_filter = ConceptFilter(concept_ids=concept_filter.concept_ids)
        embedded_ids = self._backend.get_stored_concept_ids(
            model_name=self.canonical_model_name, concept_filter=stored_filter
        )
        return count_missing_concepts(concept_filter, self._require_cdm(), embedded_ids)

    def get_concepts_without_embedding_batched(
        self,
        *,
        batch_size: int,
        concept_filter: ConceptFilter | None = None,
        limit: int | None = None,
    ) -> Iterable[Mapping[int, Row]]:
        """Yield ``{concept_id: Row}`` batches for concepts lacking embeddings.

        Streams CDM rows and filters against already-embedded IDs on-the-fly,
        so only one batch of CDM rows is in memory at a time.
        """
        embedded_ids = self._backend.get_stored_concept_ids(model_name=self.canonical_model_name)
        batch: dict[int, Row] = {}
        n_yielded = 0
        for row in iter_cdm_concepts_for_filter(concept_filter, self._require_cdm()):
            if row.concept_id in embedded_ids:
                continue
            batch[row.concept_id] = row
            if len(batch) >= batch_size:
                yield batch
                n_yielded += len(batch)
                batch = {}
                if limit is not None and n_yielded >= limit:
                    return
        if batch:
            if limit is not None:
                trimmed = dict(list(batch.items())[: limit - n_yielded])
                if trimmed:
                    yield trimmed
            else:
                yield batch

    def count_concepts_requiring_embedding(
        self,
        *,
        concept_filter: ConceptFilter | None = None,
        batch_size: int = 10_000,
    ) -> int:
        """Count missing concepts and concepts with changed filter metadata."""

        return sum(
            len(batch)
            for batch in self.get_concepts_requiring_embedding_batched(
                concept_filter=concept_filter,
                batch_size=batch_size,
            )
        )

    def get_concepts_requiring_embedding_batched(
        self,
        *,
        batch_size: int,
        concept_filter: ConceptFilter | None = None,
        limit: int | None = None,
    ) -> Iterable[Mapping[int, Row]]:
        """Yield concepts whose embedding is missing or has stale metadata.

        CDM rows are streamed and stored metadata is fetched in bounded
        batches. Existing embeddings are reprocessed only when their domain,
        vocabulary, standardness, or validity differs from the CDM.
        """

        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")
        if limit is not None and limit <= 0:
            raise ValueError("limit must be greater than zero.")

        candidate_batch: dict[int, Row] = {}
        pending_batch: dict[int, Row] = {}
        yielded = 0

        def pending_candidates() -> dict[int, Row]:
            concept_ids = tuple(candidate_batch)
            stored = self._backend.get_concept_filter_metadata(
                model_name=self.canonical_model_name,
                concept_ids=concept_ids,
            )
            return {
                concept_id: row
                for concept_id, row in candidate_batch.items()
                if concept_id not in stored or not stored[concept_id].matches_cdm_row(row)
            }

        for row in iter_cdm_concepts_for_filter(concept_filter, self._require_cdm()):
            candidate_batch[int(row.concept_id)] = row
            if len(candidate_batch) < batch_size:
                continue
            pending_batch.update(pending_candidates())
            candidate_batch = {}
            while len(pending_batch) >= batch_size:
                output = dict(list(pending_batch.items())[:batch_size])
                if limit is not None:
                    output = dict(list(output.items())[: limit - yielded])
                if not output:
                    return
                yield output
                yielded += len(output)
                for concept_id in output:
                    pending_batch.pop(concept_id)
                if limit is not None and yielded >= limit:
                    return

        if candidate_batch:
            pending_batch.update(pending_candidates())
        if pending_batch:
            output = pending_batch
            if limit is not None:
                output = dict(list(output.items())[: limit - yielded])
            if output:
                yield output

    # ------------------------------------------------------------------
    # CDM scope
    # ------------------------------------------------------------------

    def refresh_cdm_scope(self) -> CDMScope | None:
        """Compare the stored concepts with the CDM again and return the result.

        The comparison is made on the first search with ``cdm_concepts_only`` and
        again when the model's registry row changes, which happens on every write
        through this package. A change to the CDM itself is not noticed, so call
        this after loading or removing CDM concepts in a long-lived process. A gap
        is logged again.

        Returns
        -------
        CDMScope or None
            ``None`` if the model is not registered.

        Raises
        ------
        ValueError
            If the interface was built without ``cdm_session_factory``.
        """
        with self._cdm_scope_lock:
            self._cdm_scope = None
            self._cdm_gap_reported = False
        return self._current_cdm_scope()

    def _narrow_to_cdm(self, concept_filter: ConceptFilter | None) -> ConceptFilter | None:
        """Limit *concept_filter* to the stored concepts the CDM also holds.

        Returns *concept_filter* unchanged for an unregistered model or when the CDM
        has every stored concept.
        """
        scope = self._current_cdm_scope()
        return concept_filter if scope is None else scope.narrow(concept_filter)

    def _current_cdm_scope(self) -> CDMScope | None:
        """Return the comparison with the CDM, building it if it is missing or out of date."""
        cdm_session_factory = self._require_cdm()
        record = self._backend.get_registered_model(model_name=self.canonical_model_name)
        if record is None:
            return None
        with self._cdm_scope_lock:
            if self._cdm_scope is not None and self._cdm_scope[0] == record.updated_at:
                return self._cdm_scope[1]
            scope = CDMScope.build(
                self._backend,
                model_name=self.canonical_model_name,
                cdm_session_factory=cdm_session_factory,
            )
            self._cdm_scope = (record.updated_at, scope)
            if scope.concept_filter is not None and not self._cdm_gap_reported:
                self._cdm_gap_reported = True
                logger.warning(self._gap_message(scope, record))
            return scope

    def _gap_message(self, scope: CDMScope, record: EmbeddingModelRecord) -> str:
        message = (
            f"Embedding store for {self.canonical_model_name!r}: {scope.describe_gap()}. "
            "Searches with cdm_concepts_only leave them out. The stored vocabulary, domain and "
            "flags are as of embedding; 'omop-emb add-embeddings' refreshes the ones that changed in the CDM. "
            "For a store that serves one CDM and can be written to, "
            "'omop-emb maintenance prune-embeddings' removes the rows the CDM lacks."
        )
        if self.backend_type == BackendType.DUCKDBVSS and record.index_config.is_approximate:
            message += " DuckDB scans every vector for a filtered search, so it no longer uses the HNSW index."
        return message

    # ------------------------------------------------------------------
    # CDM enrichment (internal)
    # ------------------------------------------------------------------

    def _enrich(
        self,
        raw: tuple[tuple[NearestConceptMatch, ...], ...],
    ) -> tuple[tuple[NearestConceptMatch, ...], ...]:
        """Enrich backend results with concept names from the CDM.

        Notes
        -----
        Enriched concepts (if a CDM session factory is provided) will have the following attributes:
            - `concept_name` (str): The name of the concept from the CDM.
        """
        if self._cdm_session_factory is None:
            return raw

        unique_ids = {r.concept_id for results in raw for r in results}
        concept_filter = ConceptFilter(concept_ids=tuple(unique_ids))
        rows = fetch_cdm_concepts_for_filter(
            concept_filter=concept_filter, cdm_session_factory=self._cdm_session_factory
        )

        return tuple(
            tuple(
                dc_replace(
                    r,
                    concept_name=rows[r.concept_id].concept_name if r.concept_id in rows else None,
                )
                for r in query_results
            )
            for query_results in raw
        )


# ---------------------------------------------------------------------------
# Writer interface
# ---------------------------------------------------------------------------


class EmbeddingWriterInterface(EmbeddingReaderInterface[EmbeddingBackend]):
    """Reader interface extended with embedding generation and write operations.

    Builds and owns an ``omop_llm.ModelBackend`` directly: there is no
    separate client object between this interface and the model backend.

    Parameters
    ----------
    backend : EmbeddingBackend
        Pre-constructed backend.
    metric_type : MetricType
        Distance metric for the table.
    resolved_model : oa_configurator.ResolvedModel
        A model resolved via ``oa_configurator.Resolver.resolve_model()``,
        e.g. ``Resolver.from_active_config().resolve_model(cfg.embedding_model_name)``.
        Provider, connection details, ``embedding_dim``, and
        ``document_prefix``/``query_prefix`` all come from this, not from
        ``omop-emb``'s own config.
    embedding_batch_size : int, optional
        Default number of texts per API call. Default is 32.
    cdm_session_factory : CDMSessionFactory, optional
        Opens CDM sessions, for result enrichment and for the methods that
        read concepts to decide what to embed.
    """

    def __init__(
        self,
        backend: EmbeddingBackend,
        metric_type: MetricType,
        resolved_model: ResolvedModel,
        embedding_batch_size: int = 32,
        *,
        cdm_session_factory: CDMSessionFactory | None = None,
    ):
        self._model_backend: ModelBackend = build_model_backend_from_resolved(resolved_model)
        self._embedding_batch_size = embedding_batch_size
        self._embedding_dim: int | None = None

        super().__init__(
            backend=backend,
            metric_type=metric_type,
            cdm_session_factory=cdm_session_factory,
            model=self._model_backend.model,
            provider_type=self._model_backend.provider,
        )

        logger.info(
            f"{EmbeddingWriterInterface.__name__} initialised for model={self.canonical_model_name!r}.\n"
            f"Provider: {self._model_backend.provider!r}"
        )

    @property
    def model_backend(self) -> ModelBackend:
        return self._model_backend

    @property
    def embedding_dim(self) -> int:
        """Embedding vector dimension, resolved on first access and cached.

        Delegates entirely to ``ModelBackend.dimensions()``'s three-tier
        lookup (configured override, provider fast path, live probe); the
        configured override was already passed in as ``configuration`` at
        construction time.
        """
        if self._embedding_dim is None:
            self._embedding_dim = self._model_backend.dimensions()
        return self._embedding_dim

    # ------------------------------------------------------------------
    # Model management
    # ------------------------------------------------------------------

    def register_model(
        self,
        *,
        index_config: IndexConfig | None = None,
        metadata: Mapping[str, object] | None = None,
        storage_precision: VectorPrecision | None = None,
    ) -> EmbeddingModelRecord:
        """Register the embedding model in the backend registry.

        Parameters
        ----------
        index_config : IndexConfig, optional
            Index configuration. Defaults to ``FlatIndexConfig()`` when not
            provided.
        metadata : Mapping[str, object], optional
            Free-form operational metadata. Must not contain reserved keys.
        storage_precision : VectorPrecision, optional
            Precision of the stored column. Defaults to the backend's choice,
            or to that of an already registered model.

        Returns
        -------
        EmbeddingModelRecord

        Raises
        ------
        UnsupportedIndexConfigError
            If the backend does not support the index type, its metric, the
            storage precision or the dimensionality.
        ValueError
            If ``index_config`` is not a FLAT config, or ``metadata`` contains a
            reserved key.
        """
        return self._backend.register_model(
            model_name=self.canonical_model_name,
            provider_type=self._model_backend.provider,
            dimensions=self.embedding_dim,
            index_config=index_config,
            metadata=metadata,
            storage_precision=storage_precision,
        )

    def delete_model(self) -> None:
        """Irreversibly delete the model and all associated embeddings."""
        self._backend.delete_model(model_name=self.canonical_model_name)

    def rebuild_index(self, index_config: IndexConfig, vacuum: bool = True) -> EmbeddingModelRecord:
        """Build or rebuild the index on the embedding table.

        Parameters
        ----------
        index_config : IndexConfig
            New index configuration.
        vacuum : bool
            Run the backend's maintenance step after the rebuild
            (``VACUUM (ANALYZE)`` on pgvector, ``VACUUM`` after a table
            recreation on sqlite-vec). Default ``True``.

        Returns
        -------
        EmbeddingModelRecord
            Updated registry record.

        Raises
        ------
        UnsupportedIndexConfigError
            If the backend does not support the index type or its metric.
        """
        return self._backend.rebuild_index(
            model_name=self.canonical_model_name,
            index_config=index_config,
            vacuum=vacuum,
        )

    # ------------------------------------------------------------------
    # Embedding generation
    # ------------------------------------------------------------------

    def embed_texts(
        self,
        texts: str | tuple[str, ...] | list[str],
        *,
        role: EmbeddingRole,
        batch_size: int | None = None,
    ) -> EmbeddingArray:
        return self.generate_embeddings(
            self._model_backend,
            texts,
            role=role,
            batch_size=batch_size if batch_size is not None else self._embedding_batch_size,
        )

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def upsert_concept_embeddings(
        self,
        *,
        records: Sequence[ConceptEmbeddingRecord],
        embeddings: EmbeddingArray,
    ) -> None:
        """Upsert pre-built ConceptEmbeddingRecords with their embeddings."""
        self._backend.upsert_embeddings(
            model_name=self.canonical_model_name,
            records=records,
            embeddings=embeddings,
        )
        self._backend.refresh_model_updated_at_timestamp(model_name=self.canonical_model_name)

    def delete_concept_embeddings(self, concept_ids: Sequence[int]) -> int:
        """Delete the stored embeddings of the given concepts and mark the model as updated.

        Parameters
        ----------
        concept_ids : Sequence[int]
            OMOP concept IDs whose embeddings are removed.

        Returns
        -------
        int
            Number of embedding rows deleted.
        """
        deleted = self._backend.delete_embeddings(
            model_name=self.canonical_model_name,
            concept_ids=concept_ids,
        )
        self._backend.refresh_model_updated_at_timestamp(model_name=self.canonical_model_name)
        return deleted

    def compact_storage(self) -> CompactionResult:
        """Return the disk space held by deleted or rewritten rows, see ``EmbeddingBackend.compact_storage``."""
        return self._backend.compact_storage(model_name=self.canonical_model_name)

    def bulk_upsert_concept_embeddings(
        self,
        batches: Iterable[tuple[Sequence[ConceptEmbeddingRecord], EmbeddingArray]],
        total_n_batches: int | None = None,
        disable_progress: bool = False,
    ) -> None:
        """Upsert from a lazy ``(records, embeddings)`` iterable."""
        try:
            self._backend.bulk_upsert_embeddings(
                model_name=self.canonical_model_name,
                batches=batches,
                total_n_batches=total_n_batches,
                disable_progress=disable_progress,
            )
        finally:
            # Earlier batches can remain committed when a later batch fails.
            self._backend.refresh_model_updated_at_timestamp(model_name=self.canonical_model_name)

    def embed_and_upsert_concepts(
        self,
        *,
        concept_ids: Sequence[int],
        concept_texts: Sequence[str],
        concept_meta: Mapping[int, Row],
        batch_size: int | None = None,
    ) -> EmbeddingArray:
        """Generate and store concept embeddings with their filter metadata.

        Parameters are the same as ``embed_concepts``. Returns the generated
        embedding array after writing the batch and refreshing its timestamp.
        """
        records, embeddings = self.embed_concepts(
            concept_ids=concept_ids,
            concept_texts=concept_texts,
            concept_meta=concept_meta,
            batch_size=batch_size,
        )
        self.upsert_concept_embeddings(records=records, embeddings=embeddings)
        return embeddings

    def embed_concepts(
        self,
        *,
        concept_ids: Sequence[int],
        concept_texts: Sequence[str],
        concept_meta: Mapping[int, Row],
        batch_size: int | None = None,
    ) -> tuple[Sequence[ConceptEmbeddingRecord], EmbeddingArray]:
        """Prepare records and embeddings without writing them to the store.

        The result can be yielded to ``bulk_upsert_concept_embeddings`` so
        index maintenance happens once across multiple generated batches.
        Concept IDs, texts and metadata must be aligned in the same order.
        `fetch_cdm_concepts_for_filter` can be used to get aligned concept_meta for a set of concept_ids.

        Parameters
        ----------
        concept_ids : Sequence[int]
            OMOP concept IDs to embed.
        concept_texts : Sequence[str]
            Text strings to embed (aligned with *concept_ids*).
        concept_meta : Mapping[int, Row]
            CDM rows keyed by concept_id, as returned by
            ``get_concepts_without_embedding``.  Used to populate
            domain_id, vocabulary_id, concept_class_id, is_standard, is_valid, and is_classification.

        Returns
        -------
        tuple
            Filter records in input order and their float32 embedding array.
        """
        if len(concept_ids) != len(concept_texts):
            raise ValueError(
                f"concept_ids ({len(concept_ids)}) and concept_texts ({len(concept_texts)}) "
                "must have the same length."
            )

        records = [
            ConceptEmbeddingRecord(
                concept_id=cid,
                domain_id=concept_meta[cid].domain_id if cid in concept_meta else "",
                vocabulary_id=concept_meta[cid].vocabulary_id if cid in concept_meta else "",
                is_standard=bool(concept_meta[cid].is_standard) if cid in concept_meta else False,
                is_valid=bool(concept_meta[cid].is_valid) if cid in concept_meta else True,
                is_classification=(
                    bool(concept_meta[cid].is_classification) if cid in concept_meta else False
                ),
                concept_class_id=(
                    str(concept_meta[cid].concept_class_id) if cid in concept_meta else ""
                ),
            )
            for cid in concept_ids
        ]

        # Check registered dimensions
        record = self._backend.get_registered_model(model_name=self.canonical_model_name)
        if record is not None and record.dimensions != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: client produces {self.embedding_dim}d "
                f"but registered model declares {record.dimensions}d."
            )

        embeddings = self.embed_texts(
            list(concept_texts),
            batch_size=batch_size,
            role=EmbeddingRole.DOCUMENT,
        )
        return records, embeddings

    def get_nearest_concepts_from_query_texts(
        self,
        query_texts: str | tuple[str, ...] | list[str],
        model_backend: ModelBackend | None = None,
        *,
        concept_filter: ConceptFilter | None = None,
        batch_size: int | None = None,
        k: int | None = None,
        faiss_index_config: IndexConfig | None = None,
        search_mode: SearchMode = SearchMode.APPROXIMATE,
        distinct: bool = False,
        cdm_concepts_only: bool = False,
    ) -> tuple[tuple[NearestConceptMatch, ...], ...]:
        return super().get_nearest_concepts_from_query_texts(
            query_texts=query_texts,
            model_backend=model_backend if model_backend is not None else self._model_backend,
            concept_filter=concept_filter,
            batch_size=batch_size,
            k=k,
            faiss_index_config=faiss_index_config,
            search_mode=search_mode,
            distinct=distinct,
            cdm_concepts_only=cdm_concepts_only,
        )
