"""Tests for the DuckDB VSS embedding backend.

In-memory DuckDB with the vss extension: no external service required.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip(
    "duckdb_sqlalchemy", reason="omop-emb[duckdbvss] not installed: skipping duckdbvss tests"
)

from omop_alchemy.cdm.query import ConceptFilter

from omop_emb.backends.base_backend import ConceptEmbeddingRecord
from omop_emb.backends.duckdbvss.duckdbvss_backend import DuckDBVSSEmbeddingBackend
from omop_emb.backends.duckdbvss.duckdbvss_sql import _build_knn_stmt
from omop_emb.backends.index_config import FlatIndexConfig, HNSWIndexConfig
from omop_emb.config import IndexType, MetricType, SearchMode
from omop_emb.utils.errors import UnsupportedIndexConfigError

from .conftest import (
    ASPIRIN_ID,
    CONCEPT_EMBEDDINGS,
    CONCEPT_RECORDS,
    DIABETES_ID,
    EMBEDDING_DIM,
    HYPERTENSION_ID,
    MODEL_NAME,
    PROVIDER_TYPE,
    QUERY_EMBEDDING,
    registered_model,
)
from .shared_backend_tests import SharedBackendTests


@pytest.mark.duckdbvss
@pytest.mark.db_dialect
class TestDuckDBVSSEmbeddingBackend(SharedBackendTests):
    """Runs the full shared suite against an in-memory DuckDBVSSEmbeddingBackend."""

    @pytest.fixture
    def backend(self, duckdbvss_backend: DuckDBVSSEmbeddingBackend):
        return duckdbvss_backend


@pytest.mark.duckdbvss
@pytest.mark.db_dialect
class TestDuckDBVSSHNSWBackend:
    """DuckDB VSS-specific HNSW index behaviour."""

    HNSW_CONFIG = HNSWIndexConfig(
        metric_type=MetricType.L2, num_neighbors=4, ef_search=8, ef_construction=16
    )

    def _register_and_upsert(self, backend, *, metric_type=MetricType.L2):
        """Register with FLAT (required at ingestion time) then upsert data."""
        backend.register_model(
            model_name=MODEL_NAME,
            provider_type=PROVIDER_TYPE,
            index_config=FlatIndexConfig(),
            dimensions=EMBEDDING_DIM,
        )
        backend.upsert_embeddings(
            model_name=MODEL_NAME,
            records=list(CONCEPT_RECORDS),
            embeddings=CONCEPT_EMBEDDINGS,
        )

    def test_rebuild_index_keeps_storage_identifier(
        self, duckdbvss_backend: DuckDBVSSEmbeddingBackend
    ):
        """Rebuilding from FLAT to HNSW keeps the same physical table name."""
        r_flat = duckdbvss_backend.register_model(
            model_name=MODEL_NAME,
            provider_type=PROVIDER_TYPE,
            index_config=FlatIndexConfig(),
            dimensions=EMBEDDING_DIM,
        )
        r_hnsw = duckdbvss_backend.rebuild_index(
            model_name=MODEL_NAME,
            index_config=self.HNSW_CONFIG,
        )
        assert r_flat.storage_identifier == r_hnsw.storage_identifier
        assert r_hnsw.index_type == IndexType.HNSW
        assert r_hnsw.metric_type == MetricType.L2

    def test_rebuild_leaves_exactly_the_configured_index(
        self, duckdbvss_backend: DuckDBVSSEmbeddingBackend
    ):
        """Switching metric replaces the HNSW index; reverting to FLAT drops it."""
        self._register_and_upsert(duckdbvss_backend)
        table = registered_model(duckdbvss_backend, MODEL_NAME).storage_identifier

        duckdbvss_backend.rebuild_index(
            model_name=MODEL_NAME, index_config=HNSWIndexConfig(metric_type=MetricType.COSINE)
        )
        assert duckdbvss_backend.physical_indexes(MODEL_NAME) == (f"idx_{table}_cosine",)

        duckdbvss_backend.rebuild_index(
            model_name=MODEL_NAME, index_config=HNSWIndexConfig(metric_type=MetricType.L2)
        )
        assert duckdbvss_backend.physical_indexes(MODEL_NAME) == (f"idx_{table}_l2",)

        duckdbvss_backend.rebuild_index(model_name=MODEL_NAME, index_config=FlatIndexConfig())
        assert duckdbvss_backend.physical_indexes(MODEL_NAME) == ()

    def test_set_hnsw_search_params_updates_ef_search_without_a_rebuild(
        self, duckdbvss_backend: DuckDBVSSEmbeddingBackend
    ):
        self._register_and_upsert(duckdbvss_backend)
        duckdbvss_backend.rebuild_index(model_name=MODEL_NAME, index_config=self.HNSW_CONFIG)
        before = duckdbvss_backend.physical_indexes(MODEL_NAME)

        record = duckdbvss_backend.set_hnsw_search_params(model_name=MODEL_NAME, ef_search=64)

        assert record.index_config == replace(self.HNSW_CONFIG, ef_search=64)
        assert duckdbvss_backend.physical_indexes(MODEL_NAME) == before

    def test_set_hnsw_search_params_rejects_max_scan_tuples(
        self, duckdbvss_backend: DuckDBVSSEmbeddingBackend
    ):
        self._register_and_upsert(duckdbvss_backend)
        duckdbvss_backend.rebuild_index(model_name=MODEL_NAME, index_config=self.HNSW_CONFIG)

        with pytest.raises(UnsupportedIndexConfigError, match="max_scan_tuples"):
            duckdbvss_backend.set_hnsw_search_params(model_name=MODEL_NAME, max_scan_tuples=1000)
        assert registered_model(duckdbvss_backend, MODEL_NAME).index_config == self.HNSW_CONFIG

    def test_rebuild_rejects_a_metric_the_backend_cannot_index(
        self, duckdbvss_backend: DuckDBVSSEmbeddingBackend
    ):
        self._register_and_upsert(duckdbvss_backend)
        duckdbvss_backend.rebuild_index(model_name=MODEL_NAME, index_config=self.HNSW_CONFIG)
        before = duckdbvss_backend.physical_indexes(MODEL_NAME)
        with pytest.raises(ValueError, match=MetricType.L1.value):
            duckdbvss_backend.rebuild_index(
                model_name=MODEL_NAME, index_config=HNSWIndexConfig(metric_type=MetricType.L1)
            )
        assert duckdbvss_backend.physical_indexes(MODEL_NAME) == before
        assert registered_model(duckdbvss_backend, MODEL_NAME).index_config == self.HNSW_CONFIG

    def test_hnsw_search_returns_correct_top1(self, duckdbvss_backend: DuckDBVSSEmbeddingBackend):
        self._register_and_upsert(duckdbvss_backend)
        duckdbvss_backend.rebuild_index(
            model_name=MODEL_NAME,
            index_config=self.HNSW_CONFIG,
        )
        results = duckdbvss_backend.get_nearest_concepts(
            model_name=MODEL_NAME,
            metric_type=MetricType.L2,
            query_embeddings=QUERY_EMBEDDING,
            k=1,
        )
        assert results[0][0].concept_id == DIABETES_ID

    @pytest.mark.parametrize(
        "indexed,filtered,mode",
        [
            (False, False, SearchMode.APPROXIMATE),
            (True, False, SearchMode.APPROXIMATE),
            (True, False, SearchMode.EXHAUSTIVE),
            (True, True, SearchMode.APPROXIMATE),
            (True, True, SearchMode.EXHAUSTIVE),
        ],
        ids=["flat", "hnsw", "exhaustive", "filtered-hnsw", "filtered-exhaustive"],
    )
    def test_distance_ties_at_the_cutoff(self, duckdbvss_backend, indexed, filtered, mode):
        backend = duckdbvss_backend
        backend.register_model(
            model_name=MODEL_NAME, provider_type=PROVIDER_TYPE, dimensions=EMBEDDING_DIM
        )
        shuffled_ids = np.random.default_rng(82).permutation(np.arange(1, 41))
        backend.upsert_embeddings(
            model_name=MODEL_NAME,
            records=[
                ConceptEmbeddingRecord(
                    int(cid), "Condition", "SNOMED", True, True, concept_class_id="Clinical Finding"
                )
                for cid in shuffled_ids
            ],
            embeddings=np.repeat(QUERY_EMBEDDING, len(shuffled_ids), axis=0),
        )
        if indexed:
            backend.rebuild_index(model_name=MODEL_NAME, index_config=self.HNSW_CONFIG)
        concept_filter = ConceptFilter(domains=("Condition",)) if filtered else None

        def search():
            (matches,) = backend.get_nearest_concepts(
                model_name=MODEL_NAME,
                metric_type=MetricType.L2,
                query_embeddings=QUERY_EMBEDDING,
                concept_filter=concept_filter,
                k=5,
                search_mode=mode,
            )
            return matches

        first = search()
        ids = [match.concept_id for match in first]
        assert len(first) == 5
        assert first == search()
        assert ids == sorted(ids)

        approximate = indexed and not filtered and mode == SearchMode.APPROXIMATE
        assert (
            self._knn_uses_hnsw_index(backend, search_mode=mode, concept_filter=concept_filter)
            == approximate
        )
        if not approximate:
            assert ids == [1, 2, 3, 4, 5]

    def _knn_uses_hnsw_index(
        self,
        backend: DuckDBVSSEmbeddingBackend,
        *,
        search_mode: SearchMode = SearchMode.APPROXIMATE,
        concept_filter: ConceptFilter | None = None,
    ) -> bool:
        """Check the plan for the statement built by the search path."""
        record = registered_model(backend, MODEL_NAME)
        stmt = _build_knn_stmt(
            backend._storage_table(record),
            QUERY_EMBEDDING[0].tolist(),
            MetricType.L2,
            k=5,
            dimensions=EMBEDDING_DIM,
            concept_filter=concept_filter,
            has_approximate_index=record.index_config.is_approximate,
            search_mode=search_mode,
        )
        with backend.emb_engine.connect() as conn:
            compiled = stmt.compile(
                dialect=conn.dialect,
                schema_translate_map=conn.get_execution_options().get("schema_translate_map"),
                render_schema_translate=True,
            )
            params = tuple(compiled.params[name] for name in compiled.positiontup or ())
            plan_rows = conn.exec_driver_sql(f"EXPLAIN {compiled}", params).all()
        return any("HNSW Index:" in row[1] for row in plan_rows)

    def test_flat_rebuild_query_no_longer_uses_hnsw_index(self, duckdbvss_backend):
        self._register_and_upsert(duckdbvss_backend)
        duckdbvss_backend.rebuild_index(model_name=MODEL_NAME, index_config=self.HNSW_CONFIG)
        duckdbvss_backend.rebuild_index(model_name=MODEL_NAME, index_config=FlatIndexConfig())

        assert not self._knn_uses_hnsw_index(duckdbvss_backend)

    def test_filtered_hnsw_query_returns_full_k(self, duckdbvss_backend: DuckDBVSSEmbeddingBackend):
        """Regression guard: DuckDB's built-in vss extension returns too few
        rows, often zero, on a filtered top-k query against an HNSW index,
        regardless of ef_search (confirmed empirically up to ef_search=20000
        on a 50k-row table: no effect at all). The backend must route a
        filtered HNSW query around the index instead of trusting it."""
        dim = 16
        n = 400
        rng = np.random.default_rng(0)
        records = [
            ConceptEmbeddingRecord(
                concept_id=i,
                domain_id="Condition",
                vocabulary_id="RARE" if i % 50 == 0 else "COMMON",
                is_standard=True,
                is_valid=True,
                concept_class_id="Clinical Finding",
            )
            for i in range(n)
        ]
        embeddings = rng.normal(size=(n, dim)).astype(np.float32)

        duckdbvss_backend.register_model(
            model_name=MODEL_NAME,
            provider_type=PROVIDER_TYPE,
            index_config=FlatIndexConfig(),
            dimensions=dim,
        )
        duckdbvss_backend.upsert_embeddings(
            model_name=MODEL_NAME, records=records, embeddings=embeddings
        )
        duckdbvss_backend.rebuild_index(
            model_name=MODEL_NAME,
            index_config=HNSWIndexConfig(metric_type=MetricType.COSINE, ef_search=16),
        )

        query = rng.normal(size=(1, dim)).astype(np.float32)
        results = duckdbvss_backend.get_nearest_concepts(
            model_name=MODEL_NAME,
            metric_type=MetricType.COSINE,
            query_embeddings=query,
            concept_filter=ConceptFilter(vocabularies=("RARE",)),
            k=5,
        )
        assert len(results[0]) == 5
        assert all(r.vocabulary_id == "RARE" for r in results[0])


@pytest.mark.duckdbvss
@pytest.mark.db_dialect
class TestDuckDBVSSCompactionAndDelete:
    """DuckDB VSS-specific delete and compaction behaviour."""

    def _register_and_upsert(self, backend):
        backend.register_model(
            model_name=MODEL_NAME,
            provider_type=PROVIDER_TYPE,
            index_config=FlatIndexConfig(),
            dimensions=EMBEDDING_DIM,
        )
        backend.upsert_embeddings(
            model_name=MODEL_NAME,
            records=list(CONCEPT_RECORDS),
            embeddings=CONCEPT_EMBEDDINGS,
        )

    def test_delete_embeddings_impl_removes_rows(
        self, duckdbvss_backend: DuckDBVSSEmbeddingBackend
    ):
        self._register_and_upsert(duckdbvss_backend)
        record = registered_model(duckdbvss_backend, MODEL_NAME)

        deleted = duckdbvss_backend._delete_embeddings_impl(
            model_record=record, concept_ids=[HYPERTENSION_ID, DIABETES_ID]
        )

        assert deleted == 2
        remaining = duckdbvss_backend.get_stored_concept_ids(model_name=MODEL_NAME)
        assert HYPERTENSION_ID not in remaining
        assert DIABETES_ID not in remaining
        assert ASPIRIN_ID in remaining

    def test_compact_storage_impl_checkpoints_without_crashing(
        self, duckdbvss_backend: DuckDBVSSEmbeddingBackend
    ):
        """Whether CHECKPOINT frees any blocks depends on how the deletes
        happen to fall across row groups, and a database's very first
        checkpoint can read as a jump from 0."""
        self._register_and_upsert(duckdbvss_backend)
        record = registered_model(duckdbvss_backend, MODEL_NAME)

        result = duckdbvss_backend._compact_storage_impl(model_record=record)

        assert result.size_before >= 0
        assert result.size_after >= 0
