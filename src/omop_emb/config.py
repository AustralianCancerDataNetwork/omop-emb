"""Configuration for omop-emb via oa-configurator."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, ClassVar

from oa_configurator import (
    CDMDatabaseConfig,
    GenericDatabaseConfig,
    ModelConfig,
    PackageConfigBase,
    RefTo,
    ResolvedCDMDatabase,
    ResolvedVectorStore,
    Resolver,
    VectorStoreConfig,
)
from pydantic import Field

if TYPE_CHECKING:
    from omop_emb.utils.cdm import CDMSessionFactory

MODEL_REGISTRY_SCHEMA: str = "omop_emb_registry"
REGISTRY_SCHEMA_KEY: str = "registry"


class OmopEmbConfig(PackageConfigBase):
    """oa-configurator config class for omop-emb.

    omop-emb owns the embedding database and requires the CDM database
    configured by omop-alchemy, shared purely by naming convention: this
    class's ``cdm_db`` field defaults to the same name as
    ``omop_alchemy.config.OmopAlchemyConfig.cdm_db``.

    Notes
    -----
    By design, this config is for internal use only and must not be
    imported or resolved by any other package.
    """

    tool_name: ClassVar[str] = "omop_emb"
    extra_logging_namespaces: ClassVar[tuple[str, ...]] = ("orm_loader", "omop_alchemy")

    cdm_db: Annotated[str, RefTo(CDMDatabaseConfig)] = "cdm_db"
    test_emb_db_pg: Annotated[str | None, RefTo(GenericDatabaseConfig, is_test=True)] = Field(
        default=None,
        description="Real PostgreSQL test database, for Postgres-only integration testing.",
    )
    test_emb_db_sqlite: Annotated[str | None, RefTo(GenericDatabaseConfig, is_test=True)] = Field(
        default=None,
        description=(
            "Disposable SQLite test database; left unconfigured by design "
            "since isolated_test_database(..., dialect='sqlite') provisions "
            "one without needing a config entry."
        ),
    )
    test_emb_db_duckdb: Annotated[str | None, RefTo(GenericDatabaseConfig, is_test=True)] = Field(
        default=None,
        description=(
            "Disposable DuckDB test database; left unconfigured by design "
            "since isolated_test_database(..., dialect='duckdb') provisions "
            "one without needing a config entry."
        ),
    )
    embedding_model_name: Annotated[str, RefTo(ModelConfig)] = Field(
        default="embedding-model",
        description=(
            "Name of a [models.*] entry (see 'omop-config models add') to use for "
            "generating concept embeddings."
        ),
    )
    vector_store_name: Annotated[str, RefTo(VectorStoreConfig)] = Field(
        default="vector_store",
        description=(
            "Name of a [vector_stores.*] entry (see 'omop-config vector-stores add') "
            "describing which storage backend to use for concept embeddings."
        ),
    )


@contextmanager
def open_cdm_sessions() -> Generator[CDMSessionFactory, None, None]:
    """Session factory on the CDM database named by ``OmopEmbConfig.cdm_db``.

    Sessions send each table to the engine hosting it, so concept reads reach
    the vocabulary wherever it lives. Both engines are disposed on exit.

    Raises
    ------
    TypeError
        If ``cdm_db`` does not name a CDM database entry.
    """
    from omop_alchemy.cross_database import cdm_sessionmaker

    resolved = Resolver.from_active_config().resolve_database(OmopEmbConfig.get_config().cdm_db)
    if not isinstance(resolved, ResolvedCDMDatabase):
        raise TypeError(
            f"OmopEmbConfig.cdm_db must name a CDM database, got {type(resolved).__name__}."
        )
    primary, vocab = resolved.create_engines()
    try:
        yield cdm_sessionmaker(resolved, primary=primary, vocab=vocab)
    finally:
        for engine in {primary, vocab}:
            engine.dispose()


def resolve_omop_vector_store() -> ResolvedVectorStore:
    """Resolve OmopEmbConfig's own configured vector store via oa-configurator.

    Callers that also need an ``EmbeddingBackend`` pass the result to
    ``omop_emb.backends.open_vector_store_writer``.
    """
    cfg = OmopEmbConfig.get_config()
    return Resolver.from_active_config().resolve_vector_store(cfg.vector_store_name)


class BackendType(StrEnum):
    """Embedding storage backend.

    Members
    -------
    SQLITEVEC
        Default backend. Requires no external database server.
    PGVECTOR
        Optional backend. Requires a PostgreSQL instance with the pgvector
        extension (``pip install omop-emb[pgvector]``).
    DUCKDBVSS
        Optional backend. Requires a DuckDB database and its VSS extension
        (``pip install omop-emb[duckdbvss]``).
    """

    SQLITEVEC = "sqlitevec"
    PGVECTOR = "pgvector"
    DUCKDBVSS = "duckdbvss"


class VectorPrecision(StrEnum):
    """Numeric precision of stored embedding values or of an index over them.

    Members
    -------
    FLOAT32
        Single precision. The default.
    FLOAT16
        Half precision. Halves the size at some loss of accuracy. Supported by
        pgvector only.
    """

    FLOAT32 = "float32"
    FLOAT16 = "float16"


class VectorColumnType(StrEnum):
    """PostgreSQL column type used to store embedding vectors (pgvector only).

    Members
    -------
    VECTOR
        ``pgvector`` ``vector`` type (float32).
    HALFVEC
        ``pgvector`` ``halfvec`` type (float16).

    Notes
    -----
    .. TODO: Include the storage options also for sqlite-vec
       https://alexgarcia.xyz/sqlite-vec/guides/scalar-quant.html
    """

    VECTOR = "vector"
    HALFVEC = "halfvec"


PGVECTOR_VECTOR_MAX_DIMENSIONS = 2_000
PGVECTOR_HALFVEC_MAX_DIMENSIONS = 4_000


class IndexType(StrEnum):
    """Index structure built on an embedding table for nearest-neighbor search.

    Members
    -------
    FLAT
        Exact sequential scan. Always correct, slower at scale.
    HNSW
        Approximate nearest-neighbor index. Supported by pgvector, DuckDB
        VSS, and FAISS, not by sqlite-vec.
    """

    FLAT = "flat"
    HNSW = "hnsw"
    IVFFLAT = "ivfflat"  # faiss only
    IVFPQ = "ivfpq"  # faiss only


class SearchMode(StrEnum):
    """Choose whether nearest-neighbour search may use an approximate index."""

    APPROXIMATE = "approximate"
    EXHAUSTIVE = "exhaustive"


class MetricType(StrEnum):
    """Distance metric used for nearest-neighbor search.

    Members
    -------
    L2
        Euclidean (L2) distance.
    COSINE
        Cosine distance.
    L1
        Manhattan (L1) distance.
    HAMMING
        Hamming distance (bit vectors).
    JACCARD
        Jaccard distance (bit vectors).
    """

    L2 = "l2"
    COSINE = "cosine"
    L1 = "l1"
    HAMMING = "hamming"
    JACCARD = "jaccard"


def parse_backend_type(value: str | BackendType) -> BackendType:
    """Parse a string or ``BackendType`` into a ``BackendType``.

    Parameters
    ----------
    value : str | BackendType
        Backend identifier string or enum member.

    Returns
    -------
    BackendType

    Raises
    ------
    ValueError
        If ``value`` is not a recognised backend type.
    """
    if isinstance(value, BackendType):
        return value
    try:
        return BackendType(value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid backend type {value!r}. Expected one of "
            f"{[member.value for member in BackendType]}."
        ) from exc


def parse_index_type(value: str | IndexType) -> IndexType:
    """Parse a string or ``IndexType`` into an ``IndexType``.

    Parameters
    ----------
    value : str | IndexType
        Index type identifier string or enum member.

    Returns
    -------
    IndexType

    Raises
    ------
    ValueError
        If ``value`` is not a recognised index type.
    """
    if isinstance(value, IndexType):
        return value
    try:
        return IndexType(value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid index type {value!r}. Expected one of "
            f"{[member.value for member in IndexType]}."
        ) from exc


def parse_metric_type(value: str | MetricType) -> MetricType:
    """Parse a string or ``MetricType`` into a ``MetricType``.

    Parameters
    ----------
    value : str | MetricType
        Metric type identifier string or enum member.

    Returns
    -------
    MetricType

    Raises
    ------
    ValueError
        If ``value`` is not a recognised metric type.
    """
    if isinstance(value, MetricType):
        return value
    try:
        return MetricType(value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid metric type {value!r}. Expected one of "
            f"{[member.value for member in MetricType]}."
        ) from exc
