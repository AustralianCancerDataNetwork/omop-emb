"""Test configuration and shared fixtures."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from datetime import date
from typing import Any, Self

import numpy as np
import pytest
import sqlalchemy as sa
from oa_configurator import (
    CDMDatabaseConfig,
    ConnectionConfig,
    Dialect,
    GenericDatabaseConfig,
    ResolvedCDMDatabase,
    ResolvedDatabase,
    ResolvedVectorStore,
    Resolver,
    SchemaClaim,
    StackConfig,
    database_config_name_of,
    qualified,
)
from oa_configurator.migrations import version_table_name
from omop_alchemy.cdm.model.vocabulary import Concept
from omop_alchemy.cdm.query import ConceptFilter
from omop_alchemy.cross_database import cdm_sessionmaker

from omop_emb import migrate
from omop_emb.backends.base_backend import (
    ConceptEmbeddingRecord,
    EmbeddingBackend,
    EmbeddingStoreReader,
    open_vector_store_writer,
)
from omop_emb.backends.db_utils import table_for
from omop_emb.backends.index_config import FlatIndexConfig
from omop_emb.backends.sqlitevec import SQLiteVecEmbeddingBackend
from omop_emb.backends.sqlitevec.sqlitevec_backend import _load_sqlite_vec
from omop_emb.backends.sqlitevec.sqlitevec_sql import ddl_drop_vec0
from omop_emb.config import (
    MODEL_REGISTRY_SCHEMA,
    REGISTRY_SCHEMA_KEY,
    BackendType,
    MetricType,
    OmopEmbConfig,
    SearchMode,
)
from omop_emb.model_registry import ensure_registry_table, registry_writer_engine
from omop_emb.model_registry.model_registry_orm import (
    ModelRegistry,
    resolve_registry_physical_schema,
)
from omop_emb.model_registry.model_registry_types import EmbeddingModelRecord
from omop_emb.utils.embedding_utils import (
    EmbeddingArray,
    NearestConceptMatch,
)


def sqlite_resolved_database(database_name: str = ":memory:") -> ResolvedDatabase:
    """A plain oa-configurator ``ResolvedDatabase`` for a SQLite target, for
    test code that needs ``registry_writer_engine()``/``registry_reader_engine()``
    against a bare SQLite file or ``:memory:`` target with no config file
    involved."""
    cfg = StackConfig.for_session(
        connections={"db": ConnectionConfig(dialect=Dialect.SQLITE, database_name=database_name)},
        databases={"default": GenericDatabaseConfig(connection="db")},
    )
    return Resolver(cfg).resolve_database("default")


def sqlite_cdm_database(database_name: str = ":memory:") -> ResolvedCDMDatabase:
    """A SQLite CDM database entry, for test code reading concepts."""
    cfg = StackConfig.for_session(
        connections={"db": ConnectionConfig(dialect=Dialect.SQLITE, database_name=database_name)},
        databases={"cdm": CDMDatabaseConfig(connection="db")},
    )
    resolved = Resolver(cfg).resolve_database("cdm")
    assert isinstance(resolved, ResolvedCDMDatabase)
    return resolved


def sqlite_resolved_vector_store(database_name: str = ":memory:") -> ResolvedVectorStore:
    """A sqlite-vec ``ResolvedVectorStore`` on ``sqlite_resolved_database(database_name)``."""
    return ResolvedVectorStore(
        name="default",
        backend_type=BackendType.SQLITEVEC.value,
        database=sqlite_resolved_database(database_name),
        faiss_cache_dir=None,
        configuration={},
    )


def duckdbvss_resolved_vector_store(database_name: str) -> ResolvedVectorStore:
    """A duckdbvss ``ResolvedVectorStore`` on a plain, non-``test_only`` file
    target, mirroring ``sqlite_resolved_vector_store``.

    Deliberately not ``test_only`` to skip the  schema-claim drift check that
    would hide a real bug in the reader's own nonexistent-file handling.
    """
    cfg = StackConfig.for_session(
        connections={"db": ConnectionConfig(dialect=Dialect.DUCKDB, database_name=database_name)},
        databases={"default": GenericDatabaseConfig(connection="db")},
    )
    return ResolvedVectorStore(
        name="default",
        backend_type=BackendType.DUCKDBVSS.value,
        database=Resolver(cfg).resolve_database("default"),
        faiss_cache_dir=None,
        configuration={},
    )


def duckdb_test_resolver(database_name: str = ":memory:") -> Resolver:
    """A ``Resolver`` with a ``test_emb_db_duckdb`` entry, for
    ``isolated_test_database()``'s ``resolver=`` override.

    ``DuckDBTestStrategy.resolve_without_config()`` (the fallback
    ``isolated_test_database(..., dialect="duckdb")`` would otherwise use
    when nothing configures the field) fabricates a ``ResolvedCDMDatabase``,
    built for omop-alchemy's CDM fixtures. omop-emb's embedding store is a
    plain database, not a CDM one, so this builds a real, resolvable
    ``GenericDatabaseConfig`` entry instead of relying on that fallback.
    """
    cfg = StackConfig.for_session(
        connections={
            "db": ConnectionConfig(
                dialect=Dialect.DUCKDB, database_name=database_name, test_only=True
            )
        },
        databases={"test_emb_db_duckdb": GenericDatabaseConfig(connection="db")},
    )
    return Resolver(cfg)


# ---------------------------------------------------------------------------
# Test data constants
# ---------------------------------------------------------------------------

MODEL_NAME = "test-model:v1"
PROVIDER_TYPE = "ollama"
EMBEDDING_DIM = 2

HYPERTENSION_ID = 1
DIABETES_ID = 2
ASPIRIN_ID = 3
NON_STANDARD_ID = 4
CLASSIFICATION_ID = DIABETES_ID

CONCEPT_RECORDS: tuple[ConceptEmbeddingRecord, ...] = (
    ConceptEmbeddingRecord(
        concept_id=HYPERTENSION_ID,
        domain_id="Condition",
        vocabulary_id="SNOMED",
        is_standard=True,
        is_valid=True,
        concept_class_id="Clinical Finding",
    ),
    ConceptEmbeddingRecord(
        concept_id=DIABETES_ID,
        domain_id="Condition",
        vocabulary_id="SNOMED",
        is_standard=False,
        is_valid=True,
        is_classification=True,
        concept_class_id="Disorder",
    ),
    ConceptEmbeddingRecord(
        concept_id=ASPIRIN_ID,
        domain_id="Drug",
        vocabulary_id="RxNorm",
        is_standard=True,
        is_valid=True,
        concept_class_id="Ingredient",
    ),
    ConceptEmbeddingRecord(
        concept_id=NON_STANDARD_ID,
        domain_id="Drug",
        vocabulary_id="RxNorm",
        is_standard=False,
        is_valid=True,
        concept_class_id="Clinical Drug",
    ),
)

# Unit vectors at known angles from QUERY_EMBEDDING.
# On unit vectors cosine and L2 rank identically
CONCEPT_ANGLES_DEGREES = {
    HYPERTENSION_ID: 40.0,
    DIABETES_ID: 10.0,
    ASPIRIN_ID: 80.0,
    NON_STANDARD_ID: 120.0,
}


def _unit_vector(degrees: float) -> list[float]:
    angle = np.radians(degrees)
    return [float(np.cos(angle)), float(np.sin(angle))]


CONCEPT_EMBEDDINGS = np.array(
    [_unit_vector(CONCEPT_ANGLES_DEGREES[r.concept_id]) for r in CONCEPT_RECORDS], dtype=np.float32
)
QUERY_EMBEDDING = np.array([[1.0, 0.0]], dtype=np.float32)

# Similarity of QUERY_EMBEDDING to each concept as omop-emb reports it.
# cosine: 1 - distance / 2 = (1 + cos(angle)) / 2. L2: 1 / (1 + distance), distance = 2 sin(angle / 2).
COSINE_SIMILARITY = {
    concept_id: float((1.0 + np.cos(np.radians(angle))) / 2.0)
    for concept_id, angle in CONCEPT_ANGLES_DEGREES.items()
}
L2_SIMILARITY = {
    concept_id: float(1.0 / (1.0 + 2.0 * np.sin(np.radians(angle) / 2.0)))
    for concept_id, angle in CONCEPT_ANGLES_DEGREES.items()
}


def register_flat(
    backend: EmbeddingBackend, dimensions: int = EMBEDDING_DIM, model_name: str = MODEL_NAME
):
    """Register *model_name* on *backend* with a FLAT index."""
    return backend.register_model(
        model_name=model_name,
        provider_type=PROVIDER_TYPE,
        index_config=FlatIndexConfig(),
        dimensions=dimensions,
    )


def populate(
    backend: EmbeddingBackend,
    records: Sequence[ConceptEmbeddingRecord],
    vectors: np.ndarray,
    model_name: str = MODEL_NAME,
) -> None:
    """Register *model_name* with the dimension of *vectors* and store *records* with *vectors*."""
    register_flat(backend, dimensions=vectors.shape[1], model_name=model_name)
    backend.upsert_embeddings(model_name=model_name, records=list(records), embeddings=vectors)


def upsert_all(backend: EmbeddingBackend) -> None:
    """Register MODEL_NAME and store CONCEPT_RECORDS with CONCEPT_EMBEDDINGS."""
    populate(backend, CONCEPT_RECORDS, CONCEPT_EMBEDDINGS)


def make_svec_backend() -> SQLiteVecEmbeddingBackend:
    """A fresh in-memory sqlite-vec backend, for tests that need more than one."""
    engine = registry_writer_engine(sqlite_resolved_database(), extensions=[_load_sqlite_vec])
    return SQLiteVecEmbeddingBackend(emb_engine=engine)


# ---------------------------------------------------------------------------
# PostgreSQL config (integration tests only)
#
# Resolved via OA_Configurator resource 'test_emb_db_pg' in ~/.config/omop/config.toml.
# Run: omop-config configure omop_emb (answer Y when asked to configure test database).
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Fixtures: SQLiteVec (in-memory, function-scoped)
# ---------------------------------------------------------------------------


@pytest.fixture
def svec_engine(request):
    """Fresh SQLiteVec engine per test, via oa-configurator's canonical
    dialect-agnostic test-database entrypoint rather than a hand-built
    ``sa.create_engine()``. Claims the registry schema and ensures the
    registry table exists, matching what ``registry_writer_engine()``
    does for a real engine built straight off a ``ResolvedDatabase``."""
    from oa_configurator.testing import isolated_test_database

    with isolated_test_database(
        OmopEmbConfig,
        "test_emb_db_sqlite",
        dialect="sqlite",
        request=request,
        schema_claims=[
            SchemaClaim(
                schema_tag=REGISTRY_SCHEMA_KEY,
                physical_schema=MODEL_REGISTRY_SCHEMA,
                reserved=True,
                owner="omop_emb",
            )
        ],
        extensions=[_load_sqlite_vec],
    ) as db:
        engine = db.connection.engine
        ensure_registry_table(engine)
        yield engine


@pytest.fixture
def svec_backend(svec_engine) -> SQLiteVecEmbeddingBackend:
    """In-memory SQLiteVecEmbeddingBackend, fresh per test."""
    return SQLiteVecEmbeddingBackend(emb_engine=svec_engine)


# ---------------------------------------------------------------------------
# Fixtures: pgvector (session-scoped engine, function-scoped backend)
# ---------------------------------------------------------------------------


@pytest.fixture
def pg_db(request):
    """Canonical isolated PostgreSQL test database (Phase 0 of the
    schema_translate_map fix)."""
    from oa_configurator.testing import (
        install_postgres_extension,
        isolated_test_database,
    )

    with isolated_test_database(
        OmopEmbConfig,
        "test_emb_db_pg",
        extensions=[install_postgres_extension("vector")],
        request=request,
    ) as db:
        yield db


class FakeStoreReader(EmbeddingStoreReader):
    """An initialized store serving fixed identity records.

    Only what population planning reads is implemented; every other member of the
    reader interface raises ``NotImplementedError``.

    Parameters
    ----------
    records : Iterable[ConceptEmbeddingRecord]
        Records returned by ``iter_stored_embeddings``.
    expected_batch_size : int, optional
        When given, ``iter_stored_embeddings`` asserts it receives this batch size.
    """

    def __init__(
        self,
        records: Iterable[ConceptEmbeddingRecord] = (),
        *,
        expected_batch_size: int | None = None,
    ) -> None:
        self._records = tuple(records)
        self._expected_batch_size = expected_batch_size

    @property
    def initialized(self) -> bool:
        return True

    def iter_stored_embeddings(
        self, model_name: str, *, batch_size: int = 10_000
    ) -> Iterator[ConceptEmbeddingRecord]:
        if self._expected_batch_size is not None:
            assert batch_size == self._expected_batch_size
        return iter(self._records)

    @property
    def backend_type(self) -> BackendType:
        raise NotImplementedError

    def get_registered_model(self, *, model_name: str) -> EmbeddingModelRecord | None:
        raise NotImplementedError

    def get_registered_models(
        self, *, model_name: str | None = None, provider_type: str | None = None
    ) -> tuple[EmbeddingModelRecord, ...]:
        raise NotImplementedError

    def has_any_embeddings(self, *, model_name: str) -> bool:
        raise NotImplementedError

    def get_stored_concept_ids(
        self, *, model_name: str, concept_filter: ConceptFilter | None = None
    ) -> set[int]:
        raise NotImplementedError

    def get_embeddings_by_concept_ids(
        self, *, model_name: str, concept_ids: Sequence[int]
    ) -> Mapping[int, np.ndarray]:
        raise NotImplementedError

    def get_concept_filter_metadata(
        self, *, model_name: str, concept_ids: Sequence[int]
    ) -> Mapping[int, ConceptEmbeddingRecord]:
        raise NotImplementedError

    def get_embedding_count(self, *, model_name: str) -> int:
        raise NotImplementedError

    def get_embedding_count_by_vocabulary(self, *, model_name: str) -> Mapping[str, int]:
        raise NotImplementedError

    def get_nearest_concepts(
        self,
        *,
        model_name: str,
        metric_type: MetricType,
        query_embeddings: EmbeddingArray,
        concept_filter: ConceptFilter | None = None,
        k: int = 10,
        search_mode: SearchMode = SearchMode.APPROXIMATE,
        distinct: bool = False,
        exclude_concept_ids: Sequence[int] | None = None,
    ) -> tuple[tuple[NearestConceptMatch, ...], ...]:
        raise NotImplementedError

    def physical_indexes(self, model_name: str) -> tuple[str, ...]:
        raise NotImplementedError

    def drop_index_sql(self, model_name: str) -> tuple[str, ...]:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self) -> Self:
        raise NotImplementedError

    def __exit__(self, *_exc_info: object) -> None:
        raise NotImplementedError


def require_cdm(resolved: ResolvedDatabase | None) -> ResolvedCDMDatabase:
    """Narrow a resolved database to the CDM kind the CDM session factory requires."""
    assert isinstance(resolved, ResolvedCDMDatabase)
    return resolved


def engine_of(reader: EmbeddingStoreReader) -> sa.Engine:
    """The engine behind a store opened by open_vector_store_reader()."""
    assert isinstance(reader, EmbeddingBackend)
    return reader.emb_engine


def registered_model(store: Any, model_name: str) -> EmbeddingModelRecord:
    """The record registered for *model_name* on *store*, which must exist."""
    record = store.get_registered_model(model_name=model_name)
    assert record is not None, f"{model_name!r} is not registered"
    return record


def make_pre_cosine_table(
    backend: EmbeddingBackend[Any],
    record: EmbeddingModelRecord,
    vectors: np.ndarray,
    metric: MetricType | None = None,
    *,
    classification_column: bool = False,
    concept_class_column: bool = False,
) -> None:
    """Replace the storage table with one created before models carried a metric.

    The table declares no metric unless *metric* is given. It lacks the
    ``is_classification`` column unless *classification_column* is set and the
    ``concept_class_id`` column unless *concept_class_column* is set.
    """
    table = record.storage_identifier
    declared = f" distance_metric={metric.value}" if metric else ""
    extra_ddl = "is_classification BOOLEAN METADATA DEFAULT 0, " if classification_column else ""
    extra_column, extra_value = (", is_classification", ", 0") if classification_column else ("", "")
    if concept_class_column:
        extra_ddl += "concept_class_id TEXT METADATA, "
        extra_column += ", concept_class_id"
        extra_value += ", ''"
    with backend.emb_engine.begin() as conn:
        conn.execute(sa.text(ddl_drop_vec0(table)))
        conn.execute(
            sa.text(
                f'CREATE VIRTUAL TABLE "{table}" USING vec0(concept_id INTEGER PRIMARY KEY, '
                "domain_id TEXT METADATA, vocabulary_id TEXT METADATA, "
                "is_standard BOOLEAN METADATA, is_valid BOOLEAN METADATA DEFAULT 1, "
                f"{extra_ddl}embedding FLOAT[{vectors.shape[1]}]{declared})"
            )
        )
        for i, vector in enumerate(vectors, start=1):
            conn.execute(
                sa.text(
                    f'INSERT INTO "{table}"(concept_id, domain_id, vocabulary_id, is_standard, is_valid'
                    f"{extra_column}, embedding) "
                    f"VALUES (:i, 'Condition', 'SNOMED', 1, 1{extra_value}, :v)"
                ),
                {"i": i, "v": vector.astype(np.float32).tobytes()},
            )
    backend._table_cache.clear()


def concept_row(concept_id: int, **overrides: Any) -> dict[str, Any]:
    """Values of one CDM ``concept`` row, a valid standard Condition by default."""
    values: dict[str, Any] = {
        "concept_id": concept_id,
        "concept_name": f"Concept {concept_id}",
        "domain_id": "Condition",
        "vocabulary_id": "SNOMED",
        "concept_class_id": "Clinical Finding",
        "standard_concept": "S",
        "concept_code": str(concept_id),
        "valid_start_date": date(2020, 1, 1),
        "valid_end_date": date(2099, 12, 31),
        "invalid_reason": None,
    }
    values.update(overrides)
    return values


@pytest.fixture
def cdm_extras() -> Iterator[dict[str, Callable[[], AbstractContextManager[Any]]]]:
    """Revision extras that open a CDM where only ``CLASSIFICATION_ID`` is a classification concept."""
    cdm = sqlite_cdm_database()
    engine, _ = cdm.create_engines()
    table_for(Concept).create(engine)
    with engine.begin() as connection:
        connection.execute(
            sa.insert(Concept),
            [
                concept_row(
                    record.concept_id,
                    concept_class_id=record.concept_class_id,
                    standard_concept="C" if record.concept_id == CLASSIFICATION_ID else "S",
                )
                for record in CONCEPT_RECORDS
            ],
        )
    sessions = cdm_sessionmaker(cdm, primary=engine, vocab=engine)

    @contextmanager
    def open_sessions():
        yield sessions

    yield {migrate.CDM_SESSIONS_EXTRA: open_sessions}
    engine.dispose()


def version_table_of(bind: sa.Engine | sa.Connection) -> str:
    store = database_config_name_of(bind)
    assert store is not None
    return version_table_name(migrate.VERSION_TABLE_PREFIX, store)


def make_pre_version_store(engine: sa.Engine) -> None:
    """Make a registry look as a release that recorded no schema revision left it."""
    with engine.begin() as connection:
        schema = resolve_registry_physical_schema(connection)
        registry = qualified(connection, ModelRegistry.__tablename__, physical_schema=schema)
        version_table = qualified(connection, version_table_of(connection), physical_schema=schema)
        connection.exec_driver_sql(f"DROP TABLE {version_table}")
        connection.exec_driver_sql(f"ALTER TABLE {registry} DROP COLUMN storage_precision")


@pytest.fixture
def resolved_store(tmp_path):
    return sqlite_resolved_vector_store(str(tmp_path / "store.db"))


@pytest.fixture
def pre_version_store(resolved_store):
    """A sqlite-vec store as a release without recorded revisions left it."""
    with open_vector_store_writer(resolved_store) as backend:
        record = register_flat(backend)
        backend.upsert_embeddings(
            model_name=MODEL_NAME, records=CONCEPT_RECORDS, embeddings=CONCEPT_EMBEDDINGS
        )
        make_pre_cosine_table(backend, record, CONCEPT_EMBEDDINGS)
        make_pre_version_store(backend.emb_engine)
        with backend.emb_engine.begin() as connection:
            connection.execute(sa.update(ModelRegistry).values(metric_type=None))
    return resolved_store


def drop_all_models(backend: EmbeddingBackend[Any]) -> None:
    """Delete every model registered on *backend*, dropping its embedding table."""
    for record in backend.get_registered_models():
        backend.delete_model(model_name=record.model_name)


@pytest.fixture
def pg_backend(pg_db):
    """Function-scoped PGVectorEmbeddingBackend with a clean registry per test,
    built through ``_open_writer()`` so its engine claims the registry
    schema and installs pgvector exactly as production does."""
    from omop_emb.backends.base_backend import _open_writer
    from omop_emb.backends.embedding_table import EmbeddingTableBase

    backend = _open_writer(BackendType.PGVECTOR, database=pg_db.resolved)

    yield backend

    try:
        drop_all_models(backend)
    finally:
        # Remove the tables from the ORM cache
        EmbeddingTableBase.metadata.clear()
        EmbeddingTableBase.registry._class_registry.clear()
    backend.emb_engine.dispose()


@pytest.fixture
def pg_engine(pg_backend) -> sa.Engine:
    """``pg_backend``'s own committing engine: registry schema claimed and
    pgvector installed. Isolation comes from ``pg_backend``'s teardown."""
    return pg_backend.emb_engine


# ---------------------------------------------------------------------------
# Fixtures: DuckDB VSS (in-memory, function-scoped)
# ---------------------------------------------------------------------------


@pytest.fixture
def duckdbvss_db(request):
    """Canonical isolated DuckDB test database, VSS extension loaded."""
    from oa_configurator.testing import isolated_test_database

    from omop_emb.backends.duckdbvss.duckdbvss_backend import _install_vss

    with isolated_test_database(
        OmopEmbConfig,
        "test_emb_db_duckdb",
        resolver=duckdb_test_resolver(),
        extensions=[_install_vss],
        request=request,
    ) as db:
        yield db


@pytest.fixture
def duckdbvss_backend(duckdbvss_db):
    """Function-scoped DuckDBVSSEmbeddingBackend with a clean registry per
    test, built through ``_open_writer()`` so its engine claims the registry
    schema and loads the VSS extension exactly as production does."""
    from omop_emb.backends.base_backend import _open_writer
    from omop_emb.backends.embedding_table import EmbeddingTableBase

    backend = _open_writer(BackendType.DUCKDBVSS, database=duckdbvss_db.resolved)

    yield backend

    drop_all_models(backend)

    EmbeddingTableBase.metadata.clear()
    EmbeddingTableBase.registry._class_registry.clear()
    backend.emb_engine.dispose()


@pytest.fixture
def duckdbvss_engine(duckdbvss_backend) -> sa.Engine:
    """``duckdbvss_backend``'s own engine: registry schema claimed and VSS loaded."""
    return duckdbvss_backend.emb_engine
