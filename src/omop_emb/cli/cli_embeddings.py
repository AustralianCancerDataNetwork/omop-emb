"""Embedding-related CLI commands for omop-emb."""

import itertools
import logging
from collections.abc import Generator, Sequence
from contextlib import ExitStack, closing
from typing import Annotated, Any

import typer
from oa_configurator import ConfigurationError, ResolvedModel, Resolver
from omop_alchemy.cdm.query import ConceptFilter
from omop_llm import build_model_backend_from_resolved

from omop_emb.backends import open_vector_store_reader, open_vector_store_writer
from omop_emb.backends.index_config import (
    FlatIndexConfig,
    HNSWIndexConfig,
)
from omop_emb.cli.utils import build_index_config, get_config, resolve_model
from omop_emb.config import (
    IndexType,
    MetricType,
    VectorPrecision,
    open_cdm_sessions,
)
from omop_emb.interface import EmbeddingReaderInterface, EmbeddingWriterInterface
from omop_emb.utils.cdm import CDMSessionFactory, check_concept_cdm
from omop_emb.utils.embedding_utils import (
    NearestConceptMatch,
)
from omop_emb.utils.errors import UnsupportedIndexConfigError

logger = logging.getLogger(__name__)
app = typer.Typer(help="Commands related to embedding generation, storage, and management.")


def consolidate_queries(
    queries: str | list[str] | None,
    queries_file: str | None,
) -> Generator[str, None, None]:
    if queries is not None and queries_file is not None:
        raise ValueError("Cannot provide both --queries and --queries-file.")

    if queries_file is not None:
        with open(queries_file, "r") as f:
            for line in f:
                yield line.strip()
    elif queries is not None:
        if isinstance(queries, str):
            yield queries.strip()
        elif isinstance(queries, list):
            for query in queries:
                yield query.strip()
        else:
            raise ValueError("Invalid type for queries. Expected a string or a list of strings.")
    else:
        raise ValueError("No queries provided.")


def _render_search_results(
    *,
    query_id: int,
    query_text: str,
    matches: Sequence[NearestConceptMatch],
) -> list[str]:
    if not matches:
        return [f"{query_id}\t{query_text}\tNo matches found"]
    rendered_rows: list[str] = []
    for rank, match in enumerate(matches, start=1):
        concept_name = match.concept_name or ""
        rendered_rows.append(
            f"{query_id}\t{query_text}\t{rank}\t{match.concept_id}\t{match.similarity:.6f}\t{concept_name}"
        )
    return rendered_rows


@app.command()
def add_embeddings(
    batch_size: Annotated[
        int,
        typer.Option(
            "--batch-size",
            "-b",
            help="Batch size for generating and inserting embeddings.",
            rich_help_panel="Embedding API Options",
        ),
    ] = 100,
    model_name: Annotated[
        str | None,
        typer.Option(
            "--model-name",
            "-m",
            help="Name of a [models.*] entry to use (see 'omop-config models add'/'list'). "
            "Defaults to the value configured via omop-config.",
            rich_help_panel="Embedding API Options",
        ),
    ] = None,
    standard_only: Annotated[
        bool,
        typer.Option(
            "--standard-only",
            help="Only embed OMOP standard concepts (standard_concept 'S').",
            rich_help_panel="Concept Filters",
        ),
    ] = False,
    include_invalid: Annotated[
        bool,
        typer.Option(
            "--include-invalid",
            help="Also embed invalid concepts (invalid_reason 'D' or 'U'). Skipped by default.",
            rich_help_panel="Concept Filters",
        ),
    ] = False,
    vocabularies: Annotated[
        list[str] | None,
        typer.Option(
            "--vocabulary",
            help="Embed only concepts from specific OMOP vocabularies. Repeat to add multiple.",
            rich_help_panel="Concept Filters",
        ),
    ] = None,
    domains: Annotated[
        list[str] | None,
        typer.Option(
            "--domain",
            help="Embed only concepts from specific OMOP domains. Repeat to add multiple.",
            rich_help_panel="Concept Filters",
        ),
    ] = None,
    num_embeddings: Annotated[
        int | None,
        typer.Option(
            "--num-embeddings",
            "-n",
            help="Limit the number of concepts to embed. Useful for testing.",
            rich_help_panel="Concept Filters",
        ),
    ] = None,
    metric_type: Annotated[
        MetricType,
        typer.Option(
            "--metric-type",
            help="Distance metric of a new model's table. Locked in for FLAT on sqlite-vec. "
            "Ignored for FLAT on pgvector, which takes the metric per query, and for a model that is already registered.",
            rich_help_panel="Index Options",
        ),
    ] = MetricType.COSINE,
    storage_precision: Annotated[
        VectorPrecision | None,
        typer.Option(
            "--storage-precision",
            help="Precision of a new model's stored vectors (float16 is pgvector only). "
            "Defaults to float32, or float16 above 2,000 dimensions on pgvector. "
            "Ignored for a model that is already registered.",
            rich_help_panel="Index Options",
        ),
    ] = None,
    no_progress: Annotated[
        bool,
        typer.Option(
            "--no-progress",
            help="Suppress the progress bar, e.g. in a non-interactive or logged context.",
            rich_help_panel="Embedding API Options",
        ),
    ] = False,
):
    """Bulk generate and store embeddings for OMOP concepts.

    Models are always registered with a FLAT (exact scan) index. Use
    ``create-index`` afterwards to upgrade to an HNSW approximate index.
    """

    cfg = get_config()
    resolved_model = resolve_model(model_name, cfg)

    resolved_vector_store = Resolver.from_active_config().resolve_vector_store(
        cfg.vector_store_name
    )
    backend = open_vector_store_writer(resolved_vector_store)
    with open_cdm_sessions() as cdm_sessions:
        _add_embeddings(
            backend=backend,
            cdm_sessions=cdm_sessions,
            resolved_model=resolved_model,
            batch_size=batch_size,
            standard_only=standard_only,
            include_invalid=include_invalid,
            domains=domains,
            vocabularies=vocabularies,
            num_embeddings=num_embeddings,
            metric_type=metric_type,
            storage_precision=storage_precision,
            no_progress=no_progress,
        )


def _add_embeddings(
    *,
    backend,
    cdm_sessions: CDMSessionFactory,
    resolved_model: ResolvedModel,
    batch_size: int,
    standard_only: bool,
    include_invalid: bool,
    domains: list[str] | None,
    vocabularies: list[str] | None,
    num_embeddings: int | None,
    metric_type: MetricType = MetricType.COSINE,
    storage_precision: VectorPrecision | None = None,
    no_progress: bool = False,
) -> None:
    """Embed every concept matching the filters that lacks a current embedding."""
    # Ingestion runs no queries, so the interface's metric is never used here.
    embedding_writer = EmbeddingWriterInterface(
        backend=backend,
        metric_type=MetricType.COSINE,
        resolved_model=resolved_model,
        embedding_batch_size=batch_size,
        cdm_session_factory=cdm_sessions,
    )
    check_concept_cdm(cdm_sessions)

    try:
        embedding_writer.register_model(
            index_config=FlatIndexConfig(metric_type=metric_type),
            storage_precision=storage_precision,
        )

        # Filter concepts
        concept_filter = ConceptFilter(
            require_standard=standard_only,
            require_active=not include_invalid,
            domains=tuple(domains) if domains else None,
            vocabularies=tuple(vocabularies) if vocabularies else None,
        )
        n_pending = embedding_writer.count_concepts_requiring_embedding(
            concept_filter=concept_filter,
        )
        n_total = min(n_pending, num_embeddings) if num_embeddings is not None else n_pending
        typer.echo(f"Total concepts to process: {n_total:,}")

        n_processed = 0

        def batches():
            nonlocal n_processed
            for batch_dict in embedding_writer.get_concepts_requiring_embedding_batched(
                concept_filter=concept_filter,
                batch_size=batch_size,
                limit=num_embeddings,
            ):
                yield embedding_writer.embed_concepts(
                    concept_ids=tuple(batch_dict.keys()),
                    concept_texts=tuple(row.concept_name for row in batch_dict.values()),
                    concept_meta=batch_dict,
                    batch_size=batch_size,
                )
                n_processed += len(batch_dict)

        if n_total:
            total_n_batches = -(-n_total // batch_size)  # ceil division
            with closing(batches()) as stream:
                embedding_writer.bulk_upsert_concept_embeddings(
                    stream,
                    total_n_batches=total_n_batches,
                    disable_progress=no_progress,
                )

        typer.echo(f"Processed {n_processed:,} concepts.")
        logger.info("Completed embedding generation and storage.")
    except Exception:
        logger.exception("Error during embedding generation and storage.")
        if not embedding_writer.has_any_embeddings():
            logger.info("No embeddings were stored. Cleaning up model registration.")
            embedding_writer.delete_model()
        raise typer.Exit(code=1)


@app.command()
def create_index(
    model_name: Annotated[
        str | None,
        typer.Option(
            "--model-name",
            "-m",
            help="Name of a [models.*] entry to build the index for (see 'omop-config models add'/'list'). "
            "Defaults to the value configured via omop-config.",
            rich_help_panel="Embedding API Options",
        ),
    ] = None,
    metric_type: Annotated[
        MetricType,
        typer.Option(
            "--metric-type",
            help="Distance metric. Locked in for HNSW and for FLAT on sqlite-vec. "
            "Ignored for FLAT on pgvector, which takes the metric per query.",
            rich_help_panel="Index Options",
        ),
    ] = MetricType.COSINE,
    index_type: Annotated[
        IndexType,
        typer.Option(
            "--index-type",
            help="Index type to build (FLAT = exact scan, HNSW = approximate).",
            rich_help_panel="Index Options",
        ),
    ] = IndexType.FLAT,
    index_hnsw_num_neighbors: Annotated[
        int | None,
        typer.Option(
            "--index-hnsw-num-neighbors",
            help="HNSW: number of neighbors per graph node.",
            rich_help_panel="Index Options",
        ),
    ] = None,
    index_hnsw_ef_search: Annotated[
        int | None,
        typer.Option(
            "--index-hnsw-ef-search",
            help="HNSW: ef parameter controlling recall during search.",
            rich_help_panel="Index Options",
        ),
    ] = None,
    index_hnsw_ef_construction: Annotated[
        int | None,
        typer.Option(
            "--index-ef-construction",
            help="HNSW: ef parameter controlling graph quality during construction.",
            rich_help_panel="Index Options",
        ),
    ] = None,
    index_precision: Annotated[
        VectorPrecision | None,
        typer.Option(
            "--index-precision",
            help="HNSW: precision of the index (pgvector only). float16 over float32 vectors "
            "halves the index and allows up to 4,000 dimensions. Defaults to the current index's precision, or the stored precision for a new index.",
            rich_help_panel="Index Options",
        ),
    ] = None,
    partial_domain_indexes: Annotated[
        bool | None,
        typer.Option(
            "--partial-domain-indexes/--no-partial-domain-indexes",
            help="HNSW: also build one index per domain, next to the global one (pgvector only). "
            "A query that names one domain can then use that domain's index. "
            "Defaults to the current index's setting.",
            rich_help_panel="Index Options",
        ),
    ] = None,
    partial_valid_only: Annotated[
        bool | None,
        typer.Option(
            "--partial-valid-only/--no-partial-valid-only",
            help="HNSW: restrict the per-domain indexes to valid concepts. "
            "Requires --partial-domain-indexes. Defaults to the current index's setting.",
            rich_help_panel="Index Options",
        ),
    ] = None,
):
    """Create or rebuild the index on an existing embedding table.

    Index creation is expensive and should only be done after all desired
    embeddings are generated. When --index-type is HNSW the --metric-type is
    locked in and all subsequent queries must use the same metric.
    """

    _create_index(
        model_name=model_name,
        metric_type=metric_type,
        index_type=index_type,
        index_options={
            "num_neighbors": index_hnsw_num_neighbors,
            "ef_search": index_hnsw_ef_search,
            "ef_construction": index_hnsw_ef_construction,
            "index_precision": index_precision,
            "partial_domain_indexes": partial_domain_indexes,
            "partial_valid_only": partial_valid_only,
        },
    )


def _create_index(
    *,
    model_name: str | None,
    metric_type: MetricType,
    index_type: IndexType,
    index_options: dict[str, Any],
    skip_if_unchanged: bool = False,
) -> None:
    """Build the requested index, optionally reusing an existing matching HNSW index.

    Options left as ``None`` in ``index_options`` keep the settings of the
    current HNSW index. With ``skip_if_unchanged`` an HNSW index with the same
    build settings is kept, and only changed query-time settings are applied.
    """

    cfg = get_config()
    resolved_model = resolve_model(model_name, cfg)

    resolved_vector_store = Resolver.from_active_config().resolve_vector_store(
        cfg.vector_store_name
    )
    backend = open_vector_store_writer(resolved_vector_store)
    embedding_writer = EmbeddingWriterInterface(
        backend=backend,
        metric_type=metric_type,
        resolved_model=resolved_model,
    )
    canonical_name = embedding_writer.canonical_model_name

    current = backend.get_registered_model(model_name=canonical_name)
    current_config = current.index_config if current is not None else None
    index_config = build_index_config(
        index_type, current=current_config, metric_type=metric_type, **index_options
    )
    if (
        skip_if_unchanged
        and current is not None
        and isinstance(index_config, HNSWIndexConfig)
        and isinstance(current_config, HNSWIndexConfig)
        and current_config.same_build(index_config, backend.storage_precision_of(current))
        and backend.physical_indexes(canonical_name)
    ):
        typer.echo(f"HNSW index already matches for '{canonical_name}'.")
        changed = {
            name: getattr(index_config, name)
            for name in ("ef_search", "max_scan_tuples")
            if getattr(index_config, name) != getattr(current_config, name)
        }
        if changed:
            try:
                backend.set_hnsw_search_params(model_name=canonical_name, **changed)
            except UnsupportedIndexConfigError as exc:
                typer.echo(str(exc))
                raise typer.Exit(code=1)
            typer.echo(f"Updated {', '.join(f'{k}={v}' for k, v in changed.items())}.")
        return
    try:
        record = embedding_writer.rebuild_index(index_config=index_config)
    except UnsupportedIndexConfigError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    metric_info = f" (metric={record.metric_type.value})" if record.metric_type else ""
    typer.echo(
        f"Index ({index_config.index_type.value}) built for '{canonical_name}'{metric_info}."
    )


@app.command()
def add_embeddings_with_index(
    metric_type: Annotated[
        MetricType,
        typer.Option(
            "--metric-type",
            help="Distance metric. Locked in for HNSW and for FLAT on sqlite-vec. "
            "Ignored for FLAT on pgvector, which takes the metric per query.",
            rich_help_panel="Index Options",
        ),
    ] = MetricType.COSINE,
    index_type: Annotated[
        IndexType,
        typer.Option(
            "--index-type",
            help="Index type to build after ingestion (FLAT = no index, HNSW = approximate).",
            rich_help_panel="Index Options",
        ),
    ] = IndexType.FLAT,
    batch_size: Annotated[
        int,
        typer.Option(
            "--batch-size",
            "-b",
            help="Batch size for generating and inserting embeddings.",
            rich_help_panel="Embedding API Options",
        ),
    ] = 100,
    model_name: Annotated[
        str | None,
        typer.Option(
            "--model-name",
            "-m",
            help="Name of a [models.*] entry to use (see 'omop-config models add'/'list'). "
            "Defaults to the value configured via omop-config.",
            rich_help_panel="Embedding API Options",
        ),
    ] = None,
    standard_only: Annotated[
        bool,
        typer.Option(
            "--standard-only",
            help="Only embed OMOP standard concepts (standard_concept 'S').",
            rich_help_panel="Concept Filters",
        ),
    ] = False,
    include_invalid: Annotated[
        bool,
        typer.Option(
            "--include-invalid",
            help="Also embed invalid concepts (invalid_reason 'D' or 'U'). Skipped by default.",
            rich_help_panel="Concept Filters",
        ),
    ] = False,
    vocabularies: Annotated[
        list[str] | None,
        typer.Option(
            "--vocabulary",
            help="Embed only concepts from specific OMOP vocabularies. Repeat to add multiple.",
            rich_help_panel="Concept Filters",
        ),
    ] = None,
    domains: Annotated[
        list[str] | None,
        typer.Option(
            "--domain",
            help="Embed only concepts from specific OMOP domains. Repeat to add multiple.",
            rich_help_panel="Concept Filters",
        ),
    ] = None,
    num_embeddings: Annotated[
        int | None,
        typer.Option(
            "--num-embeddings",
            "-n",
            help="Limit the number of concepts to embed. Useful for testing.",
            rich_help_panel="Concept Filters",
        ),
    ] = None,
    index_hnsw_num_neighbors: Annotated[
        int | None,
        typer.Option(
            "--index-hnsw-num-neighbors",
            help="HNSW: number of neighbors per graph node.",
            rich_help_panel="Index Options",
        ),
    ] = None,
    index_hnsw_ef_search: Annotated[
        int | None,
        typer.Option(
            "--index-hnsw-ef-search",
            help="HNSW: ef parameter controlling recall during search.",
            rich_help_panel="Index Options",
        ),
    ] = None,
    index_hnsw_ef_construction: Annotated[
        int | None,
        typer.Option(
            "--index-ef-construction",
            help="HNSW: ef parameter controlling graph quality during construction.",
            rich_help_panel="Index Options",
        ),
    ] = None,
    index_precision: Annotated[
        VectorPrecision | None,
        typer.Option(
            "--index-precision",
            help="HNSW: precision of the index (pgvector only). float16 over float32 vectors "
            "halves the index and allows up to 4,000 dimensions. Defaults to the current index's precision, or the stored precision for a new index.",
            rich_help_panel="Index Options",
        ),
    ] = None,
    partial_domain_indexes: Annotated[
        bool | None,
        typer.Option(
            "--partial-domain-indexes/--no-partial-domain-indexes",
            help="HNSW: also build one index per domain, next to the global one (pgvector only). "
            "A query that names one domain can then use that domain's index. "
            "Defaults to the current index's setting.",
            rich_help_panel="Index Options",
        ),
    ] = None,
    partial_valid_only: Annotated[
        bool | None,
        typer.Option(
            "--partial-valid-only/--no-partial-valid-only",
            help="HNSW: restrict the per-domain indexes to valid concepts. "
            "Requires --partial-domain-indexes. Defaults to the current index's setting.",
            rich_help_panel="Index Options",
        ),
    ] = None,
    storage_precision: Annotated[
        VectorPrecision | None,
        typer.Option(
            "--storage-precision",
            help="Precision of a new model's stored vectors (float16 is pgvector only). "
            "Defaults to float32, or float16 above 2,000 dimensions on pgvector. "
            "Ignored for a model that is already registered.",
            rich_help_panel="Index Options",
        ),
    ] = None,
    no_progress: Annotated[
        bool,
        typer.Option(
            "--no-progress",
            help="Suppress the progress bar, e.g. in a non-interactive or logged context.",
            rich_help_panel="Embedding API Options",
        ),
    ] = False,
):
    """Generate embeddings then build an index. Combines ``add-embeddings`` and ``create-index``.

    New models start FLAT. Existing models keep their index during population;
    a matching HNSW index is reused after the population sync. Changed settings
    are applied afterwards. Use ``create-index`` to force a rebuild.
    """
    add_embeddings(
        batch_size=batch_size,
        model_name=model_name,
        standard_only=standard_only,
        include_invalid=include_invalid,
        vocabularies=vocabularies,
        domains=domains,
        num_embeddings=num_embeddings,
        metric_type=metric_type,
        storage_precision=storage_precision,
        no_progress=no_progress,
    )

    _create_index(
        model_name=model_name,
        metric_type=metric_type,
        index_type=index_type,
        index_options={
            "num_neighbors": index_hnsw_num_neighbors,
            "ef_search": index_hnsw_ef_search,
            "ef_construction": index_hnsw_ef_construction,
            "index_precision": index_precision,
            "partial_domain_indexes": partial_domain_indexes,
            "partial_valid_only": partial_valid_only,
        },
        skip_if_unchanged=True,
    )


@app.command()
def search(
    queries: Annotated[
        list[str] | None,
        typer.Option(
            "--query",
            help="Query text to search. Repeat to search multiple queries.",
        ),
    ] = None,
    queries_file: Annotated[
        str | None,
        typer.Option(
            "--queries-file",
            help="Path to a .txt file with one query per line.",
        ),
    ] = None,
    metric_type: Annotated[
        MetricType,
        typer.Option(
            "--metric-type",
            help="Distance metric for nearest-neighbor search. Must match the registered index metric for HNSW.",
            rich_help_panel="Search Options",
        ),
    ] = MetricType.COSINE,
    batch_size: Annotated[
        int,
        typer.Option(
            "--batch-size",
            "-b",
            help="Batch size for query embedding generation.",
            rich_help_panel="Embedding API Options",
        ),
    ] = 100,
    model_name: Annotated[
        str | None,
        typer.Option(
            "--model-name",
            "-m",
            help="Name of a [models.*] entry to use (see 'omop-config models add'/'list'). "
            "Defaults to the value configured via omop-config.",
            rich_help_panel="Embedding API Options",
        ),
    ] = None,
    k: Annotated[
        int,
        typer.Option(
            "--k",
            help="Number of nearest concepts to return.",
            rich_help_panel="Search Options",
        ),
    ] = 10,
    standard_only: Annotated[
        bool,
        typer.Option(
            "--standard-only",
            help="Only return standard OMOP concepts (standard_concept 'S').",
            rich_help_panel="Concept Filters",
        ),
    ] = False,
    include_classification: Annotated[
        bool,
        typer.Option(
            "--include-classification",
            help="With --standard-only, also return classification concepts (standard_concept 'C').",
            rich_help_panel="Concept Filters",
        ),
    ] = False,
    vocabularies: Annotated[
        list[str] | None,
        typer.Option(
            "--vocabulary",
            help="Filter results to specific OMOP vocabularies. Repeat to add multiple.",
            rich_help_panel="Concept Filters",
        ),
    ] = None,
    domains: Annotated[
        list[str] | None,
        typer.Option(
            "--domain",
            help="Filter results to specific OMOP domains. Repeat to add multiple.",
            rich_help_panel="Concept Filters",
        ),
    ] = None,
    faiss_cache_dir: Annotated[
        str | None,
        typer.Option(
            "--faiss-cache-dir",
            help="Directory to cache FAISS index files for on-disk search with FAISS instead of the regular backend.",
            rich_help_panel="Search Options",
        ),
    ] = None,
    distinct: Annotated[
        bool,
        typer.Option(
            "--distinct",
            help="Keep one concept per concept name, so same-name concepts do not fill several of the --k "
            "results. Names are recognised by equal similarity, which assumes only concept_name is embedded. "
            "Prefers standard or classification concepts, then the lowest concept ID.",
            rich_help_panel="Search Options",
        ),
    ] = False,
    cdm_concepts_only: Annotated[
        bool,
        typer.Option(
            "--cdm-concepts-only",
            help="Only return concepts the CDM also holds. Needs a configured CDM.",
            rich_help_panel="Search Options",
        ),
    ] = False,
):

    cfg = get_config()
    resolved_model = resolve_model(model_name, cfg)

    queries_generator = consolidate_queries(queries=queries, queries_file=queries_file)
    resolved_vector_store = Resolver.from_active_config().resolve_vector_store(
        cfg.vector_store_name
    )
    resolved_faiss_cache_dir = faiss_cache_dir or resolved_vector_store.faiss_cache_dir
    with ExitStack() as stack:
        store = stack.enter_context(open_vector_store_reader(resolved_vector_store))
        # CDM enrichment is optional for search
        cdm_sessions: CDMSessionFactory | None
        try:
            cdm_sessions = stack.enter_context(open_cdm_sessions())
        except (RuntimeError, ConfigurationError):
            cdm_sessions = None
            logger.info("CDM not configured; concept names will not be enriched in results.")
        if cdm_sessions is None and cdm_concepts_only:
            typer.echo("--cdm-concepts-only needs a configured CDM.")
            raise typer.Exit(code=1)
        _search(
            queries_generator,
            store=store,
            cdm_sessions=cdm_sessions,
            resolved_model=resolved_model,
            metric_type=metric_type,
            faiss_cache_dir=resolved_faiss_cache_dir,
            batch_size=batch_size,
            k=k,
            standard_only=standard_only,
            include_classification=include_classification,
            domains=domains,
            vocabularies=vocabularies,
            distinct=distinct,
            cdm_concepts_only=cdm_concepts_only,
        )


def _search(
    queries_generator: Generator[str, None, None],
    *,
    store,
    cdm_sessions: CDMSessionFactory | None,
    resolved_model: ResolvedModel,
    metric_type: MetricType,
    faiss_cache_dir: str | None,
    batch_size: int,
    k: int,
    standard_only: bool,
    include_classification: bool,
    domains: list[str] | None,
    vocabularies: list[str] | None,
    distinct: bool,
    cdm_concepts_only: bool = False,
) -> None:
    """Print the nearest concepts for each query, batch by batch."""

    model_backend = build_model_backend_from_resolved(resolved_model)
    embedding_reader = EmbeddingReaderInterface(
        model=model_backend.model,
        backend=store,
        metric_type=metric_type,
        cdm_session_factory=cdm_sessions,
        provider_type=model_backend.provider,
        faiss_cache_dir=faiss_cache_dir,
    )

    concept_filter = ConceptFilter(
        require_standard=standard_only,
        include_classification=include_classification,
        domains=tuple(domains) if domains else None,
        vocabularies=tuple(vocabularies) if vocabularies else None,
    )

    for batch_id, batched_queries in enumerate(itertools.batched(queries_generator, batch_size)):
        batched_matches = embedding_reader.get_nearest_concepts_from_query_texts(
            query_texts=batched_queries,
            model_backend=model_backend,
            concept_filter=concept_filter,
            k=k,
            distinct=distinct,
            cdm_concepts_only=cdm_concepts_only,
        )
        for query_id, (query_text, matches_per_query) in enumerate(
            zip(batched_queries, batched_matches)
        ):
            for row in _render_search_results(
                query_id=query_id + batch_id * batch_size,
                query_text=query_text,
                matches=matches_per_query,
            ):
                print(row)
