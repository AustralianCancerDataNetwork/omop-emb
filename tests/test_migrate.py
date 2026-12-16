"""Schema versions of a store, the gate that enforces them, and the revisions that upgrade one."""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from oa_configurator import ResolvedVectorStore, Role
from oa_configurator.migrations import (
    SchemaRevisionError,
    current_revision,
    head_revision,
    history,
    pending,
    stamp,
    upgrade_or_stamp,
    validate_chain,
)

from omop_emb import migrate
from omop_emb.backends import open_vector_store_reader, open_vector_store_writer
from omop_emb.backends.base_backend import _writer_engine
from omop_emb.backends.index_config import FlatIndexConfig
from omop_emb.backends.sqlitevec.sqlitevec_sql import declared_metric
from omop_emb.config import REGISTRY_SCHEMA_KEY, MetricType
from omop_emb.model_registry.model_registry_orm import (
    ModelRegistry,
    resolve_registry_physical_schema,
    store_is_new,
)
from omop_emb.utils.errors import StoreVersionError

from .conftest import (
    CONCEPT_EMBEDDINGS,
    CONCEPT_RECORDS,
    COSINE_SIMILARITY,
    MODEL_NAME,
    QUERY_EMBEDDING,
    make_pre_cosine_table,
    make_pre_version_store,
    register_flat,
)


def _migration_engine(store: ResolvedVectorStore) -> sa.Engine:
    """Engine on *store* that opens it at any schema revision."""
    return _writer_engine(store.backend_type, store.database)


def _revisions(engine: sa.Engine) -> set[str | None]:
    """The revision recorded in each schema of the store."""
    return {
        current_revision(spec_at_schema, engine)
        for spec_at_schema in migrate.SPEC.at_each_schema(engine)
    }


def _registry_columns(engine: sa.Engine) -> set[str]:
    return {
        column["name"]
        for column in sa.inspect(engine).get_columns(
            ModelRegistry.__tablename__, schema=resolve_registry_physical_schema(engine)
        )
    }


def test_new_store_is_stamped_with_the_current_revision(resolved_store) -> None:
    with open_vector_store_writer(resolved_store) as backend:
        assert _revisions(backend.emb_engine) == {head_revision(migrate.SPEC)}


def test_revisions_form_one_sequential_chain() -> None:
    validate_chain(migrate.SPEC)
    assert history(migrate.SPEC)[-1].revision == head_revision(migrate.SPEC)


def test_version_error_is_also_a_schema_revision_error(pre_version_store) -> None:
    with pytest.raises(SchemaRevisionError):
        open_vector_store_writer(pre_version_store)


def test_registry_engine_functions_do_not_check_the_revision(pre_version_store) -> None:
    engine = _migration_engine(pre_version_store)

    assert _revisions(engine) == {None}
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


def test_another_stores_models_leave_only_the_embedding_schema_new(resolved_store) -> None:
    with open_vector_store_writer(resolved_store) as backend:
        register_flat(backend)
        with backend.emb_engine.begin() as connection:
            connection.execute(sa.update(ModelRegistry).values(database_config_name="other"))

        engine = backend.emb_engine
        assert store_is_new(engine, migrate.SPEC.at_schema(None, frozenset({Role.PRIMARY})))
        assert not store_is_new(
            engine, migrate.SPEC.at_schema(None, frozenset({REGISTRY_SCHEMA_KEY}))
        )


def test_store_ahead_of_omop_emb_is_refused(resolved_store) -> None:
    with (
        open_vector_store_writer(resolved_store) as backend,
        backend.emb_engine.begin() as connection,
    ):
        connection.execute(
            sa.text(f"UPDATE \"{migrate.SPEC.version_table}\" SET version_num = '9999'")
        )

    with pytest.raises(StoreVersionError, match="newer"):
        open_vector_store_writer(resolved_store)
    with pytest.raises(StoreVersionError, match="newer"):
        open_vector_store_reader(resolved_store)


def test_upgrade_brings_a_store_without_a_revision_to_the_current_one(pre_version_store) -> None:
    engine = _migration_engine(pre_version_store)
    assert _revisions(engine) == {None}
    assert all(
        pending(spec_at_schema, engine) == history(migrate.SPEC)
        for spec_at_schema in migrate.SPEC.at_each_schema(engine)
    )

    upgrade_or_stamp(migrate.SPEC, engine)

    assert _revisions(engine) == {head_revision(migrate.SPEC)}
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


def test_upgrade_is_safe_to_repeat(pre_version_store) -> None:
    engine = _migration_engine(pre_version_store)

    upgrade_or_stamp(migrate.SPEC, engine)
    upgrade_or_stamp(migrate.SPEC, engine)

    assert _revisions(engine) == {head_revision(migrate.SPEC)}
    engine.dispose()


def test_upgrade_recreates_a_table_whose_metric_differs_from_its_registry_row(
    resolved_store,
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
    upgrade_or_stamp(migrate.SPEC, engine)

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

    for spec_at_schema in migrate.SPEC.at_each_schema(engine):
        stamp(spec_at_schema, engine, head_revision(migrate.SPEC))

    assert _revisions(engine) == {head_revision(migrate.SPEC)}
    assert "storage_precision" not in _registry_columns(engine)
    engine.dispose()


@pytest.mark.pgvector
@pytest.mark.integration
def test_upgrade_adds_the_precision_column_on_postgres(pg_engine) -> None:
    make_pre_version_store(pg_engine)

    upgrade_or_stamp(migrate.SPEC, pg_engine)

    assert "storage_precision" in _registry_columns(pg_engine)
    assert _revisions(pg_engine) == {head_revision(migrate.SPEC)}


@pytest.mark.duckdbvss
@pytest.mark.db_dialect
def test_upgrade_adds_the_precision_column_on_duckdb(duckdbvss_engine) -> None:
    make_pre_version_store(duckdbvss_engine)

    upgrade_or_stamp(migrate.SPEC, duckdbvss_engine)

    assert "storage_precision" in _registry_columns(duckdbvss_engine)
    assert _revisions(duckdbvss_engine) == {head_revision(migrate.SPEC)}
