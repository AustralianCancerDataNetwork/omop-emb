"""Searches with ``cdm_concepts_only`` return only concepts the CDM also holds, before the top-k cut."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator
from datetime import date
from unittest.mock import Mock

import numpy as np
import pytest
from omop_alchemy.cdm.model.vocabulary import Concept
from omop_alchemy.cdm.query import ConceptFilter
from omop_alchemy.cross_database import cdm_sessionmaker
from sqlalchemy import insert

from omop_emb.backends.base_backend import ConceptEmbeddingRecord
from omop_emb.backends.db_utils import table_for
from omop_emb.backends.index_config import FlatIndexConfig
from omop_emb.config import MetricType, SearchMode
from omop_emb.interface import EmbeddingReaderInterface
from omop_emb.storage.faiss.faiss_cache import FAISSCache
from omop_emb.utils.cdm import CDMScope, CDMSessionFactory

from .conftest import (
    ASPIRIN_ID,
    CONCEPT_EMBEDDINGS,
    CONCEPT_RECORDS,
    DIABETES_ID,
    HYPERTENSION_ID,
    MODEL_NAME,
    NON_STANDARD_ID,
    QUERY_EMBEDDING,
    make_svec_backend,
    populate,
    sqlite_cdm_database,
)

VOCABULARY_OF = {record.concept_id: record.vocabulary_id for record in CONCEPT_RECORDS}
DOMAIN_OF = {record.concept_id: record.domain_id for record in CONCEPT_RECORDS}
ALL_IDS = tuple(VOCABULARY_OF)
# Nearest first from QUERY_EMBEDDING: DIABETES (10 degrees), HYPERTENSION, ASPIRIN, NON_STANDARD.
BY_DISTANCE = (DIABETES_ID, HYPERTENSION_ID, ASPIRIN_ID, NON_STANDARD_ID)

BACKENDS = [
    pytest.param("svec_backend", marks=pytest.mark.unit, id="sqlitevec"),
    pytest.param(
        "pg_backend",
        marks=[
            pytest.mark.integration,
            pytest.mark.pgvector,
            pytest.mark.postgresql,
            pytest.mark.db_dialect,
        ],
        id="pgvector",
    ),
    pytest.param(
        "duckdbvss_backend", marks=[pytest.mark.duckdbvss, pytest.mark.db_dialect], id="duckdbvss"
    ),
]


def _concept_row(concept_id: int, vocabulary_id: str | None = None) -> dict:
    return {
        "concept_id": concept_id,
        "concept_name": f"Concept {concept_id}",
        "domain_id": DOMAIN_OF.get(concept_id, "Condition"),
        "vocabulary_id": vocabulary_id or VOCABULARY_OF.get(concept_id, "SNOMED"),
        "concept_class_id": "Clinical Finding",
        "standard_concept": "S",
        "concept_code": str(concept_id),
        "valid_start_date": date(2020, 1, 1),
        "valid_end_date": date(2099, 12, 31),
    }


@pytest.fixture
def cdm_with() -> Iterator[Callable[..., CDMSessionFactory]]:
    """Build a CDM holding the given concept IDs and return its session factory.

    ``vocabulary_of`` gives the CDM's vocabulary of a concept that differs from the store's.
    """
    engines = []

    def build(concept_ids: Iterable[int], vocabulary_of: dict[int, str] | None = None):
        engine, _ = sqlite_cdm_database().create_engines()
        engines.append(engine)
        table_for(Concept).create(engine)
        with engine.begin() as connection:
            connection.execute(
                insert(Concept),
                [_concept_row(i, (vocabulary_of or {}).get(i)) for i in concept_ids],
            )
        return cdm_sessionmaker(sqlite_cdm_database(), primary=engine, vocab=engine)

    yield build
    for engine in engines:
        engine.dispose()


@pytest.fixture(params=BACKENDS)
def backend(request):
    store = request.getfixturevalue(request.param)
    populate(store, CONCEPT_RECORDS, CONCEPT_EMBEDDINGS)
    return store


def _reader(backend, cdm_factory) -> EmbeddingReaderInterface:
    return EmbeddingReaderInterface(
        MODEL_NAME, backend, MetricType.COSINE, cdm_session_factory=cdm_factory
    )


def _ids(result) -> list[int]:
    return [match.concept_id for match in result[0]]


class TestFullRowsBeforeTheCut:
    @pytest.mark.parametrize(
        ("in_cdm", "expected"),
        [
            pytest.param(
                (HYPERTENSION_ID, ASPIRIN_ID, NON_STANDARD_ID),
                [HYPERTENSION_ID, ASPIRIN_ID, NON_STANDARD_ID],
                id="nearest-is-missing",
            ),
            pytest.param(
                (DIABETES_ID, HYPERTENSION_ID, ASPIRIN_ID),
                [DIABETES_ID, HYPERTENSION_ID, ASPIRIN_ID],
                id="farthest-is-missing",
            ),
            pytest.param((ASPIRIN_ID,), [ASPIRIN_ID], id="most-are-missing"),
        ],
    )
    def test_rows_hold_every_cdm_concept_up_to_k(self, backend, cdm_with, in_cdm, expected):
        reader = _reader(backend, cdm_with(in_cdm))

        result = reader.get_nearest_concepts(
            QUERY_EMBEDDING, k=3, search_mode=SearchMode.EXHAUSTIVE, cdm_concepts_only=True
        )

        assert _ids(result) == expected

    def test_a_missing_nearest_concept_does_not_shorten_the_row(self, backend, cdm_with):
        reader = _reader(backend, cdm_with(ALL_IDS[:1] + ALL_IDS[2:]))
        stored = _ids(reader.get_nearest_concepts(QUERY_EMBEDDING, k=3))

        scoped = _ids(reader.get_nearest_concepts(QUERY_EMBEDDING, k=3, cdm_concepts_only=True))

        assert stored[0] == DIABETES_ID
        assert DIABETES_ID not in scoped
        assert len(scoped) == 3

    def test_similar_concepts_leave_out_missing_concepts_and_the_query(self, backend, cdm_with):
        reader = _reader(backend, cdm_with((HYPERTENSION_ID, ASPIRIN_ID, NON_STANDARD_ID)))

        result = reader.get_similar_concepts(HYPERTENSION_ID, k=3, cdm_concepts_only=True)

        assert _ids(result) == [ASPIRIN_ID, NON_STANDARD_ID]

    def test_the_callers_filter_is_applied_with_the_scope(self, backend, cdm_with):
        reader = _reader(backend, cdm_with((HYPERTENSION_ID, ASPIRIN_ID, NON_STANDARD_ID)))

        result = reader.get_nearest_concepts(
            QUERY_EMBEDDING,
            k=3,
            concept_filter=ConceptFilter(domains=("Condition",)),
            cdm_concepts_only=True,
        )

        assert _ids(result) == [HYPERTENSION_ID]


class TestScopeForm:
    def test_a_short_missing_list_is_sent_as_an_exclusion(self, backend, cdm_with):
        scope = CDMScope.build(
            backend, model_name=MODEL_NAME, cdm_session_factory=cdm_with(ALL_IDS[1:])
        )

        assert scope.concept_filter == ConceptFilter(excluded_concept_ids=(HYPERTENSION_ID,))
        assert (scope.n_stored_concepts, scope.n_missing_concepts) == (4, 1)

    def test_a_short_present_list_is_sent_as_an_inclusion(self, backend, cdm_with):
        scope = CDMScope.build(
            backend, model_name=MODEL_NAME, cdm_session_factory=cdm_with((ASPIRIN_ID,))
        )

        assert scope.concept_filter == ConceptFilter(concept_ids=(ASPIRIN_ID,))

    def test_a_vocabulary_without_cdm_concepts_is_excluded_by_name(self, backend, cdm_with):
        snomed = tuple(i for i in ALL_IDS if VOCABULARY_OF[i] == "SNOMED")
        reader = _reader(backend, cdm_with(snomed))

        scope = CDMScope.build(backend, model_name=MODEL_NAME, cdm_session_factory=cdm_with(snomed))

        assert scope.concept_filter == ConceptFilter(excluded_vocabularies=("RxNorm",))
        assert scope.missing_vocabularies == ("RxNorm",)
        result = reader.get_nearest_concepts(QUERY_EMBEDDING, k=4, cdm_concepts_only=True)
        assert set(_ids(result)) == set(snomed)

    def test_a_cdm_holding_every_stored_concept_adds_no_filter(self, backend, cdm_with):
        scope = CDMScope.build(
            backend, model_name=MODEL_NAME, cdm_session_factory=cdm_with(ALL_IDS)
        )
        spy = Mock(wraps=backend.get_nearest_concepts)
        backend.get_nearest_concepts = spy
        caller_filter = ConceptFilter(domains=("Condition",))

        _reader(backend, cdm_with(ALL_IDS)).get_nearest_concepts(
            QUERY_EMBEDDING, k=2, concept_filter=caller_filter, cdm_concepts_only=True
        )

        assert scope.concept_filter is None
        assert scope.narrow(caller_filter) is caller_filter
        assert spy.call_args.kwargs["concept_filter"] is caller_filter

    def test_a_concept_the_cdm_files_under_another_vocabulary_is_held(self, backend, cdm_with):
        """Presence is by concept ID, so a stale stored vocabulary does not hide a concept."""
        scope = CDMScope.build(
            backend,
            model_name=MODEL_NAME,
            cdm_session_factory=cdm_with(ALL_IDS, vocabulary_of={DIABETES_ID: "OTHER"}),
        )

        assert scope.concept_filter is None
        assert scope.n_missing_concepts == 0

    def test_a_lookup_in_small_chunks_finds_the_same_concepts(self, backend, cdm_with):
        factory = cdm_with(ALL_IDS[1:])

        whole = CDMScope.build(backend, model_name=MODEL_NAME, cdm_session_factory=factory)
        chunked = CDMScope.build(
            backend, model_name=MODEL_NAME, cdm_session_factory=factory, chunk_size=1
        )

        assert chunked == whole

    def test_concepts_only_in_the_cdm_are_ignored(self, backend, cdm_with):
        scope = CDMScope.build(
            backend, model_name=MODEL_NAME, cdm_session_factory=cdm_with((*ALL_IDS, 999))
        )

        assert scope.concept_filter is None


class TestOptInAndSnapshot:
    def test_the_default_searches_every_stored_concept(self, backend, cdm_with):
        reader = _reader(backend, cdm_with(ALL_IDS[1:]))
        build = Mock(wraps=CDMScope.build)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(CDMScope, "build", build)
            result = reader.get_nearest_concepts(QUERY_EMBEDDING, k=4)

        assert _ids(result) == list(BY_DISTANCE)
        build.assert_not_called()

    def test_opting_in_without_a_cdm_session_factory_raises(self, backend):
        reader = EmbeddingReaderInterface(MODEL_NAME, backend, MetricType.COSINE)

        assert _ids(reader.get_nearest_concepts(QUERY_EMBEDDING, k=4)) == list(BY_DISTANCE)
        with pytest.raises(ValueError, match="cdm_session_factory"):
            reader.get_nearest_concepts(QUERY_EMBEDDING, k=4, cdm_concepts_only=True)

    def test_the_comparison_is_made_once_per_snapshot(self, backend, cdm_with, monkeypatch):
        reader = _reader(backend, cdm_with(ALL_IDS[1:]))
        build = Mock(wraps=CDMScope.build)
        monkeypatch.setattr(CDMScope, "build", build)

        reader.get_nearest_concepts(QUERY_EMBEDDING, k=2, cdm_concepts_only=True)
        reader.get_nearest_concepts(QUERY_EMBEDDING, k=2, cdm_concepts_only=True)
        assert build.call_count == 1

    def test_refreshing_compares_again_at_once_and_returns_the_scope(
        self, backend, cdm_with, monkeypatch
    ):
        reader = _reader(backend, cdm_with(ALL_IDS[1:]))
        build = Mock(wraps=CDMScope.build)
        monkeypatch.setattr(CDMScope, "build", build)
        reader.get_nearest_concepts(QUERY_EMBEDDING, k=2, cdm_concepts_only=True)

        scope = reader.refresh_cdm_scope()

        assert build.call_count == 2
        assert scope is not None and scope.n_missing_concepts == 1
        reader.get_nearest_concepts(QUERY_EMBEDDING, k=2, cdm_concepts_only=True)
        assert build.call_count == 2

    def test_refreshing_sees_a_changed_cdm(self, backend, cdm_with):
        cdm = cdm_with(ALL_IDS[1:])
        reader = _reader(backend, cdm)
        first = reader.refresh_cdm_scope()
        with cdm() as session:
            session.execute(insert(Concept), [_concept_row(ALL_IDS[0])])
            session.commit()

        second = reader.refresh_cdm_scope()

        assert first is not None and first.n_missing_concepts == 1
        assert second is not None and second.n_missing_concepts == 0

    def test_a_write_to_the_store_renews_the_snapshot(self, backend, cdm_with):
        new_id = 77
        reader = _reader(backend, cdm_with((*ALL_IDS[1:], new_id)))
        assert new_id not in _ids(
            reader.get_nearest_concepts(QUERY_EMBEDDING, k=5, cdm_concepts_only=True)
        )

        backend.upsert_embeddings(
            model_name=MODEL_NAME,
            records=[
                ConceptEmbeddingRecord(
                    concept_id=new_id,
                    domain_id="Condition",
                    vocabulary_id="SNOMED",
                    is_standard=True,
                    is_valid=True,
                    concept_class_id="Clinical Finding",
                )
            ],
            embeddings=np.array([[1.0, 0.0]], dtype=np.float32),
        )
        backend.refresh_model_updated_at_timestamp(model_name=MODEL_NAME)

        result = reader.get_nearest_concepts(QUERY_EMBEDDING, k=5, cdm_concepts_only=True)
        assert _ids(result)[0] == new_id

    def test_the_gap_is_reported_once_and_again_after_a_refresh(self, backend, cdm_with, caplog):
        reader = _reader(backend, cdm_with(ALL_IDS[1:]))

        def gap_messages() -> list[str]:
            return [r.getMessage() for r in caplog.records if "not in the CDM" in r.getMessage()]

        with caplog.at_level(logging.WARNING, logger="omop_emb.interface"):
            reader.get_nearest_concepts(QUERY_EMBEDDING, k=2, cdm_concepts_only=True)
            reader.get_nearest_concepts(QUERY_EMBEDDING, k=2, cdm_concepts_only=True)
            assert len(gap_messages()) == 1
            reader.refresh_cdm_scope()

        messages = gap_messages()
        assert len(messages) == 2
        assert "1 of 4 stored concepts" in messages[0]
        assert "prune-embeddings" in messages[0]
        assert "add-embeddings" in messages[0]

    def test_a_complete_store_is_not_reported(self, backend, cdm_with, caplog):
        reader = _reader(backend, cdm_with(ALL_IDS))

        with caplog.at_level(logging.WARNING, logger="omop_emb.interface"):
            reader.get_nearest_concepts(QUERY_EMBEDDING, k=2, cdm_concepts_only=True)

        assert not [r for r in caplog.records if "not in the CDM" in r.getMessage()]


class TestBackendExclusions:
    """Exclusions in a ConceptFilter reach the database before the top-k cut."""

    @pytest.mark.parametrize(
        ("concept_filter", "expected"),
        [
            pytest.param(
                ConceptFilter(excluded_concept_ids=(DIABETES_ID,)),
                [HYPERTENSION_ID, ASPIRIN_ID, NON_STANDARD_ID],
                id="concept-ids",
            ),
            pytest.param(
                ConceptFilter(excluded_vocabularies=("SNOMED",)),
                [ASPIRIN_ID, NON_STANDARD_ID],
                id="vocabularies",
            ),
            pytest.param(
                ConceptFilter(excluded_domains=("Condition",)),
                [ASPIRIN_ID, NON_STANDARD_ID],
                id="domains",
            ),
            pytest.param(
                ConceptFilter(
                    excluded_vocabularies=("RxNorm",), excluded_concept_ids=(DIABETES_ID,)
                ),
                [HYPERTENSION_ID],
                id="vocabulary-and-ids",
            ),
            pytest.param(
                ConceptFilter(vocabularies=("SNOMED",), excluded_concept_ids=(DIABETES_ID,)),
                [HYPERTENSION_ID],
                id="include-vocabulary-exclude-ids",
            ),
            pytest.param(
                ConceptFilter(
                    concept_ids=(DIABETES_ID, ASPIRIN_ID), excluded_domains=("Condition",)
                ),
                [ASPIRIN_ID],
                id="include-ids-exclude-domain",
            ),
            pytest.param(ConceptFilter(excluded_concept_ids=ALL_IDS), [], id="everything-excluded"),
        ],
    )
    def test_rows_are_full_after_the_exclusion(self, backend, concept_filter, expected):
        result = backend.get_nearest_concepts(
            model_name=MODEL_NAME,
            metric_type=MetricType.COSINE,
            query_embeddings=QUERY_EMBEDDING,
            concept_filter=concept_filter,
            k=len(expected) or 1,
        )

        assert _ids(result) == expected


def test_faiss_selector_leaves_out_missing_concepts(tmp_path, cdm_with):
    pytest.importorskip("faiss")
    backend = make_svec_backend()
    populate(backend, CONCEPT_RECORDS, CONCEPT_EMBEDDINGS)
    config = FlatIndexConfig()
    cache = FAISSCache(model_name=MODEL_NAME, cache_dir=tmp_path / "faiss")
    cache.build_from_backend(backend, metric_type=MetricType.COSINE, index_config=config)
    reader = EmbeddingReaderInterface(
        MODEL_NAME,
        backend,
        MetricType.COSINE,
        cdm_session_factory=cdm_with((HYPERTENSION_ID, ASPIRIN_ID, NON_STANDARD_ID)),
        faiss_cache_dir=str(tmp_path / "faiss"),
    )

    result = reader.get_nearest_concepts(
        QUERY_EMBEDDING, k=3, faiss_index_config=config, cdm_concepts_only=True
    )

    assert _ids(result) == [HYPERTENSION_ID, ASPIRIN_ID, NON_STANDARD_ID]
