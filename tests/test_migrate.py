"""Schema versions of a store, the gate that enforces them, and the revisions that upgrade one."""

from __future__ import annotations

import numpy as np
import pytest
import sqlalchemy as sa
from oa_configurator import ResolvedVectorStore, physical_schema_of, qualified
from oa_configurator.migrations import (
    MigrationError,
    SchemaRevisionError,
    current_revision,
    head_revision,
    history,
    pending,
    stamp,
    upgrade,
    validate_chain,
    version_table_name,
)

from omop_emb import migrate
from omop_emb.backends import open_vector_store_reader, open_vector_store_writer
from omop_emb.backends.base_backend import _writer_engine
from omop_emb.backends.index_config import FlatIndexConfig
from omop_emb.backends.sqlitevec.sqlitevec_sql import declared_metric
from omop_emb.config import MetricType
from omop_emb.model_registry.model_registry_orm import (
    ModelRegistry,
    resolve_registry_physical_schema,
)
from omop_emb.utils.errors import StoredConceptsNotInCDMError, StoreVersionError

from .conftest import (
    CLASSIFICATION_ID,
    CONCEPT_EMBEDDINGS,
    CONCEPT_RECORDS,
    COSINE_SIMILARITY,
    MODEL_NAME,
    QUERY_EMBEDDING,
    make_pre_cosine_table,
    make_pre_version_store,
    register_flat,
    version_table_of,
)


def _migration_engine(store: ResolvedVectorStore) -> sa.Engine:
    """Engine on *store* that opens it at any schema revision."""
    return _writer_engine(store.backend_type, store.database)


def stored_columns(engine: sa.Engine, table: str) -> set[str]:
    """Column names of a sqlite-vec table."""
    with engine.connect() as conn:
        return {row[1] for row in conn.exec_driver_sql(f'PRAGMA table_info("{table}")')}


def _registry_columns(engine: sa.Engine) -> set[str]:
    return {
        column["name"]
        for column in sa.inspect(engine).get_columns(
            ModelRegistry.__tablename__, schema=resolve_registry_physical_schema(engine)
        )
    }


def test_new_store_is_stamped_with_the_current_revision(resolved_store) -> None:
    with open_vector_store_writer(resolved_store) as backend:
        assert current_revision(migrate.SPEC, backend.emb_engine) == head_revision(migrate.SPEC)


def test_revisions_form_one_sequential_chain() -> None:
    validate_chain(migrate.SPEC)
    assert history(migrate.SPEC)[-1].revision == head_revision(migrate.SPEC)


def test_version_error_is_also_a_schema_revision_error(pre_version_store) -> None:
    with pytest.raises(SchemaRevisionError):
        open_vector_store_writer(pre_version_store)


def test_registry_engine_functions_do_not_check_the_revision(pre_version_store) -> None:
    engine = _migration_engine(pre_version_store)

    assert current_revision(migrate.SPEC, engine) is None
    engine.dispose()


def test_writer_and_reader_refuse_a_store_without_a_revision(pre_version_store) -> None:
    with pytest.raises(StoreVersionError, match="migrate upgrade") as writer_error:
        open_vector_store_writer(pre_version_store)
    with pytest.raises(StoreVersionError, match="migrate upgrade"):
        open_vector_store_reader(pre_version_store)

    assert writer_error.value.current is None
    assert writer_error.value.expected == head_revision(migrate.SPEC)


def test_unopened_store_reads_as_empty(resolved_store) -> None:
    with open_vector_store_reader(resolved_store) as reader:
        assert reader.get_registered_models() == ()


def test_store_ahead_of_omop_emb_is_refused(resolved_store) -> None:
    with open_vector_store_writer(resolved_store) as backend:
        table = version_table_of(backend.emb_engine)
        with backend.emb_engine.begin() as connection:
            connection.execute(sa.text(f"UPDATE \"{table}\" SET version_num = '9999'"))

    with pytest.raises(StoreVersionError, match="newer"):
        open_vector_store_writer(resolved_store)
    with pytest.raises(StoreVersionError, match="newer"):
        open_vector_store_reader(resolved_store)


def test_upgrade_brings_a_store_without_a_revision_to_the_current_one(
    pre_version_store, cdm_extras
) -> None:
    engine = _migration_engine(pre_version_store)
    assert current_revision(migrate.SPEC, engine) is None
    assert pending(migrate.SPEC, engine) == history(migrate.SPEC)

    upgrade(migrate.SPEC, engine, extras=cdm_extras)

    assert current_revision(migrate.SPEC, engine) == head_revision(migrate.SPEC)
    assert "storage_precision" in _registry_columns(engine)
    engine.dispose()

    with open_vector_store_writer(pre_version_store) as backend:
        record = backend.get_registered_model(model_name=MODEL_NAME)
        assert record is not None
        assert record.metric_type == MetricType.COSINE
        assert declared_metric(backend.emb_engine, record.storage_identifier) == MetricType.COSINE
        assert backend.get_embedding_count(model_name=MODEL_NAME) == len(CONCEPT_RECORDS)
        matches = backend.get_nearest_concepts(
            model_name=MODEL_NAME,
            metric_type=MetricType.COSINE,
            query_embeddings=QUERY_EMBEDDING,
            k=1,
        )
        assert matches[0][0].concept_id == max(COSINE_SIMILARITY, key=COSINE_SIMILARITY.__getitem__)


def test_upgrade_is_safe_to_repeat(pre_version_store, cdm_extras) -> None:
    engine = _migration_engine(pre_version_store)

    upgrade(migrate.SPEC, engine, extras=cdm_extras)
    upgrade(migrate.SPEC, engine, extras=cdm_extras)

    assert current_revision(migrate.SPEC, engine) == head_revision(migrate.SPEC)
    engine.dispose()


def test_upgrade_recreates_a_table_whose_metric_differs_from_its_registry_row(
    resolved_store, cdm_extras
) -> None:
    with open_vector_store_writer(resolved_store) as backend:
        record = backend.register_model(
            model_name=MODEL_NAME,
            provider_type="ollama",
            index_config=FlatIndexConfig(metric_type=MetricType.L2),
            dimensions=CONCEPT_EMBEDDINGS.shape[1],
        )
        backend.upsert_embeddings(
            model_name=MODEL_NAME, records=CONCEPT_RECORDS, embeddings=CONCEPT_EMBEDDINGS
        )
        make_pre_cosine_table(backend, record, CONCEPT_EMBEDDINGS)
        make_pre_version_store(backend.emb_engine)

    engine = _migration_engine(resolved_store)
    upgrade(migrate.SPEC, engine, extras=cdm_extras)

    table = record.storage_identifier
    assert declared_metric(engine, table) == MetricType.L2
    with engine.connect() as connection:
        assert connection.execute(sa.text(f'SELECT count(*) FROM "{table}"')).scalar_one() == len(
            CONCEPT_RECORDS
        )
    engine.dispose()
    with open_vector_store_reader(resolved_store) as reader:
        stored = reader.get_registered_model(model_name=MODEL_NAME)
        assert stored is not None
        assert stored.metric_type == MetricType.L2


def test_stamp_records_a_revision_without_changing_the_schema(pre_version_store) -> None:
    engine = _migration_engine(pre_version_store)

    stamp(migrate.SPEC, engine, head_revision(migrate.SPEC))

    assert current_revision(migrate.SPEC, engine) == head_revision(migrate.SPEC)
    assert "storage_precision" not in _registry_columns(engine)
    engine.dispose()


def test_version_table_is_named_after_the_store() -> None:
    assert (
        version_table_name(migrate.VERSION_TABLE_PREFIX, "My Store")
        == "omop_emb_alembic_version_my_store"
    )


@pytest.mark.pgvector
@pytest.mark.integration
def test_upgrade_adds_the_precision_column_on_postgres(pg_engine, cdm_extras) -> None:
    make_pre_version_store(pg_engine)

    upgrade(migrate.SPEC, pg_engine, extras=cdm_extras)

    assert "storage_precision" in _registry_columns(pg_engine)
    assert current_revision(migrate.SPEC, pg_engine) == head_revision(migrate.SPEC)


@pytest.mark.duckdbvss
@pytest.mark.db_dialect
def test_upgrade_adds_the_precision_column_on_duckdb(duckdbvss_engine, cdm_extras) -> None:
    make_pre_version_store(duckdbvss_engine)

    upgrade(migrate.SPEC, duckdbvss_engine, extras=cdm_extras)

    assert "storage_precision" in _registry_columns(duckdbvss_engine)
    assert current_revision(migrate.SPEC, duckdbvss_engine) == head_revision(migrate.SPEC)


def _store_at_first_revision(backend) -> str:
    """Leave *backend*'s store as revision 0001 left it and return its embedding table's name.

    The table has no ``is_classification`` column.
    """
    record = register_flat(backend)
    backend.upsert_embeddings(
        model_name=MODEL_NAME, records=CONCEPT_RECORDS, embeddings=CONCEPT_EMBEDDINGS
    )
    make_pre_cosine_table(backend, record, CONCEPT_EMBEDDINGS, metric=MetricType.COSINE)
    stamp(migrate.SPEC, backend.emb_engine, "0001")
    return record.storage_identifier


def _classification_flags(backend) -> dict[int, bool]:
    stored = backend.get_concept_filter_metadata(
        model_name=MODEL_NAME, concept_ids=[record.concept_id for record in CONCEPT_RECORDS]
    )
    return {concept_id: record.is_classification for concept_id, record in stored.items()}


def test_upgrade_adds_the_classification_column_and_fills_it_from_the_cdm(
    resolved_store, cdm_extras
) -> None:
    with open_vector_store_writer(resolved_store) as backend:
        table = _store_at_first_revision(backend)
        assert "is_classification" not in stored_columns(backend.emb_engine, table)

    engine = _migration_engine(resolved_store)
    upgrade(migrate.SPEC, engine, extras=cdm_extras)
    engine.dispose()

    with open_vector_store_writer(resolved_store) as backend:
        assert current_revision(migrate.SPEC, backend.emb_engine) == head_revision(migrate.SPEC)
        assert backend.get_embedding_count(model_name=MODEL_NAME) == len(CONCEPT_RECORDS)
        assert _classification_flags(backend) == {
            record.concept_id: record.concept_id == CLASSIFICATION_ID for record in CONCEPT_RECORDS
        }
        assert declared_metric(backend.emb_engine, table) == MetricType.COSINE


def test_classification_revision_needs_the_cdm_and_changes_nothing_without_it(
    resolved_store,
) -> None:
    with open_vector_store_writer(resolved_store) as backend:
        table = _store_at_first_revision(backend)

    engine = _migration_engine(resolved_store)
    with pytest.raises(MigrationError, match=migrate.CDM_SESSIONS_EXTRA):
        upgrade(migrate.SPEC, engine)

    assert current_revision(migrate.SPEC, engine) == "0001"
    assert "is_classification" not in stored_columns(engine, table)
    engine.dispose()


def _upgrade_adds_and_fills_classification(backend, cdm_extras) -> None:
    record = register_flat(backend)
    backend.upsert_embeddings(
        model_name=MODEL_NAME, records=CONCEPT_RECORDS, embeddings=CONCEPT_EMBEDDINGS
    )
    table = qualified(
        backend.emb_engine,
        record.storage_identifier,
        physical_schema=physical_schema_of(backend.emb_engine),
    )
    with backend.emb_engine.begin() as connection:
        connection.exec_driver_sql(f"ALTER TABLE {table} DROP COLUMN is_classification")
    stamp(migrate.SPEC, backend.emb_engine, "0001")
    backend._table_cache.clear()

    upgrade(migrate.SPEC, backend.emb_engine, extras=cdm_extras)

    assert _classification_flags(backend) == {
        stored.concept_id: stored.concept_id == CLASSIFICATION_ID for stored in CONCEPT_RECORDS
    }


@pytest.mark.pgvector
@pytest.mark.integration
def test_upgrade_adds_and_fills_the_classification_column_on_postgres(
    pg_backend, cdm_extras
) -> None:
    _upgrade_adds_and_fills_classification(pg_backend, cdm_extras)


@pytest.mark.duckdbvss
@pytest.mark.db_dialect
def test_upgrade_adds_and_fills_the_classification_column_on_duckdb(
    duckdbvss_backend, cdm_extras
) -> None:
    _upgrade_adds_and_fills_classification(duckdbvss_backend, cdm_extras)


def _concept_classes(backend) -> dict[int, str]:
    stored = backend.get_concept_filter_metadata(
        model_name=MODEL_NAME, concept_ids=[record.concept_id for record in CONCEPT_RECORDS]
    )
    return {concept_id: record.concept_class_id for concept_id, record in stored.items()}


def _expected_concept_classes() -> dict[int, str]:
    return {record.concept_id: record.concept_class_id for record in CONCEPT_RECORDS}


def test_upgrade_adds_the_concept_class_column_and_fills_it_from_the_cdm(
    resolved_store, cdm_extras
) -> None:
    with open_vector_store_writer(resolved_store) as backend:
        record = register_flat(backend)
        backend.upsert_embeddings(
            model_name=MODEL_NAME, records=CONCEPT_RECORDS, embeddings=CONCEPT_EMBEDDINGS
        )
        make_pre_cosine_table(
            backend,
            record,
            CONCEPT_EMBEDDINGS,
            metric=MetricType.COSINE,
            classification_column=True,
        )
        stamp(migrate.SPEC, backend.emb_engine, "0002")
        table = record.storage_identifier
        assert "concept_class_id" not in stored_columns(backend.emb_engine, table)

    engine = _migration_engine(resolved_store)
    upgrade(migrate.SPEC, engine, extras=cdm_extras)
    engine.dispose()

    with open_vector_store_writer(resolved_store) as backend:
        assert current_revision(migrate.SPEC, backend.emb_engine) == "0003"
        assert backend.get_embedding_count(model_name=MODEL_NAME) == len(CONCEPT_RECORDS)
        assert _concept_classes(backend) == _expected_concept_classes()
        assert declared_metric(backend.emb_engine, table) == MetricType.COSINE
        vectors = backend.get_embeddings_by_concept_ids(
            model_name=MODEL_NAME, concept_ids=[record.concept_id for record in CONCEPT_RECORDS]
        )
        for record, expected in zip(CONCEPT_RECORDS, CONCEPT_EMBEDDINGS):
            assert vectors[record.concept_id] == pytest.approx(expected, abs=1e-6)


def test_upgrade_fails_without_writing_when_the_cdm_lacks_a_stored_concept(
    resolved_store, cdm_extras
) -> None:
    with open_vector_store_writer(resolved_store) as backend:
        record = register_flat(backend)
        make_pre_cosine_table(
            backend,
            record,
            np.vstack([CONCEPT_EMBEDDINGS, CONCEPT_EMBEDDINGS[:1]]),
            metric=MetricType.COSINE,
            classification_column=True,
        )
        stamp(migrate.SPEC, backend.emb_engine, "0002")
        table = record.storage_identifier

    engine = _migration_engine(resolved_store)
    with pytest.raises(StoredConceptsNotInCDMError, match=str(len(CONCEPT_RECORDS) + 1)):
        upgrade(migrate.SPEC, engine, extras=cdm_extras)
    assert current_revision(migrate.SPEC, engine) == "0002"
    assert "concept_class_id" not in stored_columns(engine, table)
    engine.dispose()


def _upgrade_adds_and_fills_concept_class(backend, cdm_extras) -> None:
    record = register_flat(backend)
    backend.upsert_embeddings(
        model_name=MODEL_NAME, records=CONCEPT_RECORDS, embeddings=CONCEPT_EMBEDDINGS
    )
    table = qualified(
        backend.emb_engine,
        record.storage_identifier,
        physical_schema=physical_schema_of(backend.emb_engine),
    )
    with backend.emb_engine.begin() as connection:
        connection.exec_driver_sql(f"ALTER TABLE {table} DROP COLUMN concept_class_id")
    stamp(migrate.SPEC, backend.emb_engine, "0002")
    backend._table_cache.clear()

    upgrade(migrate.SPEC, backend.emb_engine, extras=cdm_extras)

    assert _concept_classes(backend) == _expected_concept_classes()


@pytest.mark.pgvector
@pytest.mark.integration
def test_upgrade_adds_and_fills_the_concept_class_column_on_postgres(
    pg_backend, cdm_extras
) -> None:
    _upgrade_adds_and_fills_concept_class(pg_backend, cdm_extras)


@pytest.mark.duckdbvss
@pytest.mark.db_dialect
def test_upgrade_adds_and_fills_the_concept_class_column_on_duckdb(
    duckdbvss_backend, cdm_extras
) -> None:
    _upgrade_adds_and_fills_concept_class(duckdbvss_backend, cdm_extras)
