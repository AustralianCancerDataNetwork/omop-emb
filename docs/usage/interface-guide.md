# Interface Guide

`omop-emb` exposes two complementary Python interfaces:

- **`EmbeddingWriterInterface`**: write and read. Builds and owns an `omop_llm.ModelBackend` for embedding generation, model registration, and upsert.
- **`EmbeddingReaderInterface`**: read-only. No model backend owned by the interface; nearest-neighbour queries and registry lookups only.

Both interfaces accept a **pre-constructed** `EmbeddingBackend` (sqlite-vec or pgvector) and validate model names via `omop_llm`'s provider registry.

---

## Opening a vector store

Resolve the vector store named in `[tools.omop_emb]` (a `[vector_stores.*]` entry), then open it for writing or for reading:

```python
from oa_configurator import Resolver
from omop_emb.backends import open_vector_store_reader, open_vector_store_writer
from omop_emb.config import OmopEmbConfig

cfg = OmopEmbConfig.get_config()
resolved = Resolver.from_active_config().resolve_vector_store(cfg.vector_store_name)

backend = open_vector_store_writer(resolved)  # EmbeddingBackend
store = open_vector_store_reader(resolved)  # EmbeddingStoreReader
```

| | `open_vector_store_writer()` | `open_vector_store_reader()` |
|---|---|---|
| Returns | `EmbeddingBackend` | `EmbeddingStoreReader` |
| Registers the registry's schema claim | yes | no |
| Creates the registry table / pgvector extension | yes | no |
| Write methods | allowed | raise `ReadOnlyStoreError` |
| Database connection | read-write | read-only (PostgreSQL `READ ONLY` transactions, SQLite `query_only`) |

`EmbeddingStoreReader` is a `Protocol` listing every read: registry lookups (`get_registered_model()`, `get_registered_models()`), stored data (`iter_stored_embeddings()`, `has_any_embeddings()`, `get_stored_concept_ids()`, `get_embeddings_by_concept_ids()`, `get_concept_filter_metadata()`, the counts), `get_nearest_concepts()`, and index inspection (`physical_indexes()`, `drop_index_sql()`). Every backend satisfies it, and `EmbeddingReaderInterface`, `export_bundle()` and `FAISSCache.build_from_backend()` accept it. Only `get_nearest_concepts()` takes a `metric_type`; stored vectors do not depend on one, but a model locked to a metric accepts queries with that metric only. A store that was never set up reports an empty registry instead of being created by being looked at. On pgvector the `vector` extension must already exist in the database; the writer creates it.

---

## EmbeddingWriterInterface

### Creating the interface

```python
from oa_configurator import Resolver
from omop_emb import EmbeddingWriterInterface
from omop_emb.config import MetricType, OmopEmbConfig

cfg = OmopEmbConfig.get_config()
resolved_model = Resolver.from_active_config().resolve_model(cfg.embedding_model_name)

writer = EmbeddingWriterInterface(
    backend=backend,
    metric_type=MetricType.COSINE,
    resolved_model=resolved_model,
    cdm_session_factory=cdm_sessions,  # needed to read concepts; also enriches search results
)
```

`cdm_sessions` opens sessions on the OMOP CDM. Build it with `omop_alchemy.cross_database.cdm_sessionmaker`, which sends each table to the database hosting it, so concept reads reach the vocabulary even when it lives on its own server:

```python
from omop_alchemy.cross_database import cdm_sessionmaker

primary, vocab = resolved_cdm.create_engines()
cdm_sessions = cdm_sessionmaker(resolved_cdm, primary=primary, vocab=vocab)
```

Inside omop-emb's own CLI, `omop_emb.config.open_cdm_sessions()` does this for the configured `cdm_db`.

`resolved_model` is an `oa_configurator.ResolvedModel` — provider, connection details, `embedding_dim`, and `document_prefix`/`query_prefix` all live on the `[models.*]` entry it was resolved from (see [Asymmetric Embeddings](asymmetric-embeddings.md)), not on `omop-emb`'s own config. The interface builds and owns the `ModelBackend` itself via `omop_llm.build_model_backend_from_resolved(resolved_model)`; there is no separate client object to construct first.

### Register and initialise

```python
from omop_emb.backends.index_config import FlatIndexConfig

# Always register with FLAT first
writer.register_model()  # uses FlatIndexConfig() by default
writer.register_model(index_config=FlatIndexConfig())  # explicit equivalent
```

`register_model` is idempotent: calling it when the model is already registered is safe and returns the existing record.

### Generate and store embeddings

```python
# Fetch candidate concepts from the CDM, then pass the returned rows back as
# concept_meta so filter columns can be stored alongside the embeddings.
missing = writer.get_concepts_without_embedding()

writer.embed_and_upsert_concepts(
    concept_ids=tuple(missing.keys()),
    concept_texts=tuple(row.concept_name for row in missing.values()),
    concept_meta=missing,
)
```

!!! info "Asymmetric embedding models"
    `embed_and_upsert_concepts` always applies the **document** role, and `get_nearest_concepts_from_query_texts` always applies the **query** role. When calling `embed_texts` directly you must pass `role` explicitly. See [Asymmetric Embeddings](asymmetric-embeddings.md) for task prefix configuration.

For multiple batches, yield the `(records, embeddings)` pairs returned by `writer.embed_concepts(...)` to `writer.bulk_upsert_concept_embeddings(...)`. On DuckDB HNSW stores, ordinary writes rebuild the index after each call; the bulk method rebuilds once at the end, including after a partial failure. CLI population uses this bulk path. Earlier successful batches remain stored if a later batch fails, and the model's update timestamp is refreshed.

`add-embeddings-with-index` reuses the HNSW index when a model-owned physical index is present after population and its build settings match: metric, `num_neighbors`, `ef_construction` and index precision. A different `ef_search` or `max_scan_tuples` is applied without a rebuild, and FLAT transitions are still applied. The index commands keep every setting of an HNSW index that they are not given. Use `create-index` to force a rebuild even when the configuration is unchanged.

### Build an HNSW index

After all embeddings are ingested, optionally upgrade to an approximate index:

```python
from omop_emb.backends.index_config import HNSWIndexConfig
from omop_emb.config import MetricType

writer.rebuild_index(
    index_config=HNSWIndexConfig(
        metric_type=MetricType.COSINE,
        num_neighbors=16,
        ef_construction=64,
        ef_search=16,
    )
)
```

This is equivalent to running `omop-emb maintenance rebuild-index --index-type hnsw` from the CLI.

---

## EmbeddingReaderInterface

Use this when you only need to query stored embeddings: no embedding generation, no model backend owned by the interface.

```python
from omop_emb import EmbeddingReaderInterface
from omop_emb.config import MetricType

reader = EmbeddingReaderInterface(
    model="nomic-embed-text:v1.5",
    backend=store,
    metric_type=MetricType.COSINE,
    provider_type="ollama",
    cdm_session_factory=cdm_sessions,  # optional; enriches results with concept_name
)
```

### Query nearest concepts

```python
import numpy as np
from omop_emb import SearchMode
from omop_alchemy.cdm.query import ConceptFilter

query_vec = np.array([[...]], dtype=np.float32)  # shape (Q, D)

results = reader.get_nearest_concepts(
    query_embedding=query_vec,
    k=10,
    search_mode=SearchMode.EXHAUSTIVE,
    concept_filter=ConceptFilter(
        require_standard=True,
        domains=("Condition", "Drug"),
        require_active=True,
    ),
)
# results: tuple[tuple[NearestConceptMatch, ...], ...], one inner tuple per query row
```

Embedding arrays are `EmbeddingArray`s: 2-D arrays of shape `(N, D)`, with one vector per row and `D` the model's dimensionality. Every entry point (upsert, backend and FAISS queries, embedding-model output) converts them to float32 and raises `ValueError` for a 1-D array, a wrong width, or NaN or infinite values. A single query vector must be passed as a one-row matrix, for example `vector[None, :]`.

Pass `SearchMode.APPROXIMATE` (the default) to allow an approximate index to select neighbours. A short result may mean the index found only some of the eligible concepts. Pass `SearchMode.EXHAUSTIVE` to evaluate every eligible vector. A short result in exhaustive search means fewer than `k` eligible concepts exist. FLAT indexes and filtered DuckDB queries are always exhaustive. If a fresh FAISS cache serves the query, exhaustive search requires a FLAT FAISS index.

Results are ordered by decreasing similarity, with lower concept IDs first when scores tie. Exhaustive queries in pgvector and DuckDB return the lowest concept IDs when a tie crosses the cutoff. Approximate queries are reproducible for a given index state. Their index chooses which tied concepts reach the cutoff. SQLite's vec0 and FAISS also choose which tied concepts reach the cutoff on their FLAT paths.

Concepts with the same name can fill several of the `k` results. Pass `distinct=True` to `get_nearest_concepts` or `get_nearest_concepts_from_query_texts` to keep one match per name. **This relies on `concept_name` being the only embedded text: same-name concepts then have identical vectors and exactly equal similarities**. The kept match is a standard or classification concept, then the lowest concept ID. Collapsing is off by default because a non-standard concept sharing a name with a standard one is sometimes the one wanted.

### Query similar concepts

Find neighbours of concepts that are already embedded, without fetching and
passing a raw vector yourself. The query concept is excluded from its own
result row. With `distinct=True`, the query concept is removed first and the
rest collapse to one match per name, so a concept sharing the query's name can
still appear once.

```python
results = reader.get_similar_concepts(
    concept_ids=(201826, 320128),
    k=5,
    concept_filter=ConceptFilter(require_standard=True),
)
# results: tuple[tuple[NearestConceptMatch, ...], ...], one row per concept_id, same order
```

### Combine embeddings (joint/centroid queries)

Build a single query vector from several stored concept embeddings, e.g. to
search for concepts similar to a *combination* of conditions, then feed it
into `get_nearest_concepts`.

```python
joint_vec = reader.get_joint_embedding(
    concept_ids=(201826, 320128),
    weights=(0.7, 0.3),  # optional; defaults to an unweighted mean
)
results = reader.get_nearest_concepts(query_embedding=joint_vec[None, :], k=10)
```

### Query by text

`get_nearest_concepts_from_query_texts` takes a `ModelBackend` directly: build one with `omop_llm.build_model_backend` (the reader has no default backend of its own to embed with):

```python
from omop_llm import Capabilities, build_model_backend

model_backend = build_model_backend(
    "ollama",
    "nomic-embed-text:v1.5",
    model_capabilities=Capabilities(embeddings=True),
    base_url="http://localhost:11434",
)

results = reader.get_nearest_concepts_from_query_texts(
    query_texts=("high blood pressure", "type 2 diabetes"),
    model_backend=model_backend,
    k=5,
)
```

### FAISS fast path

Supply `faiss_cache_dir` to route searches through a pre-built FAISS index instead of the primary backend SQL path. The cache must have been built first with `omop-emb maintenance build-faiss-cache` (builds the FAISS index directly from the backend). Requires `omop-emb[faiss-cpu]`.

```python
reader = EmbeddingReaderInterface(
    model="nomic-embed-text:v1.5",
    backend=store,
    metric_type=MetricType.COSINE,
    provider_type="ollama",
    faiss_cache_dir="/data/faiss_cache",
)
# Searches automatically use FAISS when the cache is fresh; SQL path otherwise.
```

`EmbeddingReaderInterface` itself has no fallback for `faiss_cache_dir`; pass it explicitly, or read it off the resolved vector store yourself (`resolved.faiss_cache_dir`, see [Configuration Reference](configuration.md)). The `embeddings search` CLI command does exactly that, falling back to the configured value when `--faiss-cache-dir` is omitted.

---

## ConceptFilter

`ConceptFilter` (`omop_alchemy.cdm.query.ConceptFilter`) limits which concepts can appear in the results and selects concepts in CDM queries such as `count_concepts_without_embedding`. An exhaustive search evaluates every eligible concept, while a pgvector HNSW search applies the filter to the candidates retrieved from the index. To limit the number of results returned, pass `k` to `get_nearest_concepts` or `get_similar_concepts`.

```python
from omop_alchemy.cdm.query import ConceptFilter

concept_filter = ConceptFilter(
    domains=("Condition", "Observation"),  # restrict to specific OMOP domains
    vocabularies=("SNOMED", "ICD10CM"),  # restrict to specific vocabularies
    concept_ids=(313217, 4329847),  # restrict to specific concept IDs
    require_standard=True,  # standard_concept = 'S'
    include_classification=True,  # with require_standard, also admit standard_concept = 'C'
    require_active=True,  # invalid_reason NOT IN ('D', 'U')
)
```

`excluded_concept_ids`, `excluded_domains` and `excluded_vocabularies` leave concepts out and are applied before the top-k cut on every backend. A value cannot be both included and excluded.

All fields are optional and combinable. `require_standard`, `include_classification` and `require_active` are stored as columns in the embedding table and are resolved entirely inside the primary backend, with no CDM round-trip at query time. `include_classification` has no effect without `require_standard`.

---

## Concepts the CDM lacks

The embedding store and the CDM are separate databases, and either can hold concepts the other lacks. By default a search covers every stored concept. With `cdm_concepts_only=True` it returns only concepts that are in both, which needs a `cdm_session_factory` and raises without one. This is a filter evaluated before the top-k cut, like every `ConceptFilter` field, so rows stay full: asking for 10 returns 10 when 10 eligible concepts exist.

```python
reader.get_nearest_concepts(query, k=10)  # every stored concept
reader.get_nearest_concepts(query, k=10, cdm_concepts_only=True)  # CDM concepts only
```

`cdm_concepts_only` is accepted by `get_nearest_concepts`, `get_nearest_concepts_from_query_texts` and `get_similar_concepts`, and by `omop-emb search --cdm-concepts-only`.

On the first such search the interface looks the stored concept IDs up in the CDM, one stored vocabulary at a time, and keeps the result. The lookup takes seconds on a store of 1.8M concepts, its cost follows the number of stored concepts and not the size of the CDM, and it holds the IDs as `int64` arrays. It is repeated when the model's registry row changes, which every write through this package does. A change to the CDM itself is not noticed. `refresh_cdm_scope()` compares again at once, returns the result and logs a gap again, so call it after a change in a long-lived process.

A concept counts as held when the CDM has its concept ID. The vocabulary, domain, standardness and validity stored with an embedding are those at embedding time and are not compared, so a concept whose CDM values changed is still returned and still filtered by its stored values. `omop-emb add-embeddings` finds and updates those.

When the CDM has every stored concept, queries are unchanged. Otherwise the filter lists whichever of the present and the missing concepts is shorter, together with any stored vocabulary of which the CDM has none, and a warning is logged once with the counts. On DuckDB an HNSW index is not used for a filtered search, so a gap there turns every search into an exhaustive scan. For a store that serves one CDM and can be written to, `omop-emb maintenance prune-embeddings` removes the rows the CDM lacks, after which the comparison finds no gap.

## Model backends and providers

Model calling (construction, canonicalization, dimension discovery, batched embedding calls, role-prefix application) is entirely `omop_llm.ModelBackend`'s job. `omop-emb` never talks to a provider endpoint directly; `EmbeddingWriterInterface` builds one internally via `omop_llm.build_model_backend_from_resolved(resolved_model)` (see "Creating the interface" above). Any caller that needs to embed text without a full writer interface (e.g. on-the-fly query embedding, or a quick standalone script) can build a `ModelBackend` directly with plain keyword arguments instead:

```python
from omop_llm import Capabilities, build_model_backend

# Ollama: provider specified explicitly (works with any hostname or IP)
model_backend = build_model_backend(
    "ollama",
    "nomic-embed-text:v1.5",
    model_capabilities=Capabilities(embeddings=True),
    base_url="http://host.docker.internal:11434",
)

print(model_backend.model)  # "nomic-embed-text:v1.5"
print(model_backend.dimensions())  # auto-discovered via Ollama /api/show
```

```python
# OpenAI: hosted model, authenticated via API key
model_backend = build_model_backend(
    "openai",
    "text-embedding-3-large",
    model_capabilities=Capabilities(embeddings=True),
    base_url="https://api.openai.com/v1",
    api_key="sk-...",
)

print(model_backend.model)  # "text-embedding-3-large"
print(model_backend.dimensions())  # discovered via a live probe call (no discovery endpoint)
```

See `omop_llm.providers.supported_providers()` for the full list of provider keys, and `omop-llm`'s own `docs/providers.md` for the capability matrix per provider.

---

## Model name validation

### Valid names

**Ollama:**

- ✅ `nomic-embed-text:v1.5`
- ✅ `llama3:8b`
- Any name with an explicit, immutable tag

**OpenAI:**

- ✅ `text-embedding-3-large`
- Any name; no tag normalisation is required or applied

### Invalid names (raise `ValueError`)

**Ollama:**

- ❌ `llama3`: "must include an explicit tag"
- ❌ `llama3:latest`: "uses the mutable ':latest' tag"

!!! info
    **Why the strictness?** In long-term healthcare data storage, `:latest` is a moving target. Running `ollama pull llama3` silently changes which model version `:latest` points to, breaking consistency between stored embeddings and new query embeddings. OpenAI-hosted model identifiers do not have this problem: a given name (e.g. `text-embedding-3-large`) refers to a fixed model version, so no equivalent tag requirement applies.

---

## Utility functions

```python
models = store.get_registered_models(
    provider_type="ollama",  # optional filter
)
for m in models:
    print(m.model_name, m.provider_type, m.dimensions, m.index_type)
```

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                Your Application Code                │
└──────────────┬──────────────────────────────────────┘
               │
        ┌──────┴──────────────────┐
        │                         │
        ▼                         ▼
┌───────────────────┐   ┌──────────────────────┐
│ EmbeddingWriter   │   │  EmbeddingReader      │
│ Interface         │   │  Interface            │
│ (write + read)    │   │  (read only)          │
└───────┬───────────┘   └──────────┬───────────┘
        │                          │
        ▼                          │
┌───────────────────┐              │
│  omop_llm         │              │
│  ModelBackend     │              │
└───────────────────┘              │
        │                          │
        └──────────┬───────────────┘
                   │
          ┌────────┴────────┐
          │    Backend      │
          │ sqlite-vec      │
          │ pgvector        │
          └────────┬────────┘
                   │ (optional fast path)
          ┌────────┴────────┐
          │  FAISS sidecar  │
          │  (read-only)    │
          └─────────────────┘
```

`EmbeddingWriterInterface` inherits from `EmbeddingReaderInterface`; all reader methods are available on the writer too.

---

## Best practices

1. **Use the interfaces**, not backends directly: they enforce canonical naming.
2. **`EmbeddingWriterInterface` for write flows**, `EmbeddingReaderInterface` for query-only services.
3. **Use `writer.canonical_model_name`** when constructing a matching reader: it is guaranteed to be canonical.
4. **Always register with `FlatIndexConfig`** first. Run `rebuild_index` or `omop-emb maintenance rebuild-index` after ingestion to build HNSW.
5. **The CDM session factory is given once, on the constructor**: the methods that read concepts use it and raise without it. A reader that never needs `concept_name` can omit it to avoid the CDM round-trip.
6. **FAISS is a read-acceleration sidecar, never the source of truth**: build it directly from the backend with `omop-emb maintenance build-faiss-cache` and supply `faiss_cache_dir` to `EmbeddingReaderInterface` for faster approximate search.
