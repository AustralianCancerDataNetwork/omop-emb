"""Generic, backend-to-backend embedding export/import bundle.

A bundle is a single HDF5 file holding the raw (never normalized)
embeddings for one model, plus enough metadata to re-register and
re-import them into any :class:`EmbeddingBackend`. It carries no metric:
stored vectors are metric-independent, and an HNSW index's metric is part
of ``index_config``.

Bundles move raw embeddings between backends or systems (backup/restore,
migration) and are unrelated to FAISS.
:class:`~omop_emb.storage.faiss.faiss_cache.FAISSCache` builds directly
from a store via :func:`stream_embedding_batches`.

Disk layout (single ``.h5`` file)
----------------------------------
Datasets (chunked along axis 0 so export/import stream batch by batch
instead of materialising the full array in memory)::

    concept_ids      int64    (n,)
    embeddings       float32  (n, dimensions)   raw, never normalized
    domain_ids       str      (n,)
    vocabulary_ids   str      (n,)
    is_standard      bool     (n,)
    is_valid         bool     (n,)
    is_classification bool    (n,)

Root attributes::

    schema_version, omop_emb_version, model_name, dimensions,
    provider_type, index_config, row_count, exported_at

Schema versions 1 and 2 have no ``is_classification`` dataset. Reading one
treats every concept as not a classification concept.

Schema version 1 additionally stored ``metric_type``: the HNSW metric, or a
``cosine`` placeholder for FLAT. Reading a version 1 bundle checks it
against ``index_config`` and then discards it.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from importlib.metadata import version as _pkg_version
from itertools import batched
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from tqdm import tqdm

from omop_emb.backends.base_backend import EmbeddingBackend, EmbeddingStoreReader
from omop_emb.backends.embedding_table import ConceptEmbeddingRecord
from omop_emb.backends.index_config import HNSWIndexConfig, IndexConfig, index_config_from_dict
from omop_emb.config import MetricType, VectorPrecision

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 3
SUPPORTED_SCHEMA_VERSIONS = (1, 2, 3)
CLASSIFICATION_SCHEMA_VERSION = 3

CONCEPT_IDS = "concept_ids"
EMBEDDINGS = "embeddings"
DOMAIN_IDS = "domain_ids"
VOCABULARY_IDS = "vocabulary_ids"
IS_STANDARD = "is_standard"
IS_VALID = "is_valid"
IS_CLASSIFICATION = "is_classification"

REQUIRED_DATASETS = (
    CONCEPT_IDS,
    EMBEDDINGS,
    DOMAIN_IDS,
    VOCABULARY_IDS,
    IS_STANDARD,
    IS_VALID,
    IS_CLASSIFICATION,
)

ATTR_SCHEMA_VERSION = "schema_version"
ATTR_OMOP_EMB_VERSION = "omop_emb_version"
ATTR_MODEL_NAME = "model_name"
ATTR_DIMENSIONS = "dimensions"
ATTR_V1_METRIC_TYPE = "metric_type"
ATTR_PROVIDER_TYPE = "provider_type"
ATTR_INDEX_CONFIG = "index_config"
ATTR_STORAGE_PRECISION = "storage_precision"
ATTR_ROW_COUNT = "row_count"
ATTR_EXPORTED_AT = "exported_at"

REQUIRED_ATTRS = (
    ATTR_SCHEMA_VERSION,
    ATTR_OMOP_EMB_VERSION,
    ATTR_MODEL_NAME,
    ATTR_DIMENSIONS,
    ATTR_PROVIDER_TYPE,
    ATTR_INDEX_CONFIG,
    ATTR_ROW_COUNT,
    ATTR_EXPORTED_AT,
)


class BundleCorruptionError(ValueError):
    """Raised when a bundle file is missing required fields or has inconsistent shapes."""


class UnsupportedBundleVersionError(BundleCorruptionError):
    """Raised when a bundle's schema_version is not one this omop-emb reads."""


def get_required_attribute(attrs: h5py.AttributeManager, attr_name: str) -> str:
    if attr_name not in REQUIRED_ATTRS:
        raise ValueError(f"Internal error: attribute '{attr_name}' is not in REQUIRED_ATTRS.")
    if attr_name not in attrs:
        raise BundleCorruptionError(f"Bundle is missing required attribute '{attr_name}'.")
    return str(attrs[attr_name])


def required_datasets(version: int) -> tuple[str, ...]:
    """Datasets a bundle of schema *version* holds."""
    if version >= CLASSIFICATION_SCHEMA_VERSION:
        return REQUIRED_DATASETS
    return tuple(name for name in REQUIRED_DATASETS if name != IS_CLASSIFICATION)


def get_required_dataset(f: h5py.File, ds_name: str) -> h5py.Dataset:
    if ds_name not in REQUIRED_DATASETS:
        raise ValueError(f"Internal error: dataset '{ds_name}' is not in REQUIRED_DATASETS.")
    if ds_name not in f:
        raise BundleCorruptionError(f"Bundle is missing required dataset '{ds_name}'.")
    dataset = f[ds_name]
    if not isinstance(dataset, h5py.Dataset):
        raise BundleCorruptionError(f"Bundle item '{ds_name}' is not a dataset.")
    return dataset


@dataclass(frozen=True)
class BundleMetadata:
    """A bundle's root attributes.

    Attributes
    ----------
    model_name : str
    dimensions : int
    provider_type : str
    index_config : IndexConfig
        The source store's index, rebuilt by ``import_bundle(rebuild_index=True)``.
    storage_precision : VectorPrecision or None
        Precision of the source store's stored column. ``None`` for a bundle
        written before it was recorded.
    row_count : int
    exported_at : str
        ISO timestamp of the export.
    """

    model_name: str
    dimensions: int
    provider_type: str
    index_config: IndexConfig
    row_count: int
    exported_at: str
    storage_precision: VectorPrecision | None = None

    @classmethod
    def from_h5_attrs(cls, attrs: h5py.AttributeManager) -> BundleMetadata:
        """Read the attributes of a bundle of any supported schema version.

        Raises
        ------
        BundleCorruptionError
            If an attribute is missing, or a version 1 HNSW bundle's metric
            disagrees with its index_config.
        UnsupportedBundleVersionError
            If the schema version is not supported.
        """
        version = _schema_version(attrs)
        index_config_dict = json.loads(get_required_attribute(attrs, ATTR_INDEX_CONFIG))
        index_config = index_config_from_dict(
            index_config_dict.get("index_type"), index_config_dict
        )
        if version == 1:
            _check_v1_metric(attrs, index_config)
        return cls(
            model_name=get_required_attribute(attrs, ATTR_MODEL_NAME),
            dimensions=int(get_required_attribute(attrs, ATTR_DIMENSIONS)),
            provider_type=str(get_required_attribute(attrs, ATTR_PROVIDER_TYPE)),
            index_config=index_config,
            row_count=int(get_required_attribute(attrs, ATTR_ROW_COUNT)),
            exported_at=str(get_required_attribute(attrs, ATTR_EXPORTED_AT)),
            storage_precision=(
                VectorPrecision(str(attrs[ATTR_STORAGE_PRECISION]))
                if ATTR_STORAGE_PRECISION in attrs
                else None
            ),
        )


def _schema_version(attrs: h5py.AttributeManager) -> int:
    """Return the bundle's schema version, raising if it is missing or unsupported."""
    version = int(get_required_attribute(attrs, ATTR_SCHEMA_VERSION))
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise UnsupportedBundleVersionError(
            f"Bundle schema version {version} is not supported; this omop-emb reads "
            f"versions {list(SUPPORTED_SCHEMA_VERSIONS)}."
        )
    return version


def _check_v1_metric(attrs: h5py.AttributeManager, index_config: IndexConfig) -> None:
    """Check a version 1 bundle's metric_type against its index_config.

    Version 1 wrote the HNSW metric, or ``cosine`` as a placeholder for FLAT.
    """
    if ATTR_V1_METRIC_TYPE not in attrs:
        raise BundleCorruptionError(
            f"Version 1 bundle is missing required attribute '{ATTR_V1_METRIC_TYPE}'."
        )
    metric_type = MetricType(str(attrs[ATTR_V1_METRIC_TYPE]))
    if index_config.metric_type is not None and metric_type != index_config.metric_type:
        raise BundleCorruptionError(
            f"Version 1 bundle has metric_type '{metric_type.value}' but its index_config "
            f"is built for '{index_config.metric_type.value}'."
        )


def _now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


@dataclass(frozen=True)
class EmbeddingBatch:
    """One bounded-memory batch yielded by :func:`stream_embedding_batches`."""

    concept_ids: np.ndarray
    embeddings: np.ndarray
    domain_ids: list[str]
    vocabulary_ids: list[str]
    is_standard: list[bool]
    is_valid: list[bool]
    is_classification: list[bool]


def stream_embedding_batches(
    backend: EmbeddingStoreReader,
    model_name: str,
    concept_ids: Sequence[int],
    batch_size: int,
) -> Iterator[EmbeddingBatch]:
    """Stream every row for concept_ids out of backend in bounded-memory batches.

    Shared by :func:`export_bundle` and
    :meth:`~omop_emb.storage.faiss.faiss_cache.FAISSCache.build_from_backend`.
    """
    for id_batch in batched(concept_ids, batch_size):
        id_batch_list = list(id_batch)
        emb_map = backend.get_embeddings_by_concept_ids(
            model_name=model_name,
            concept_ids=id_batch_list,
        )
        records = backend.get_concept_filter_metadata(
            model_name=model_name,
            concept_ids=id_batch_list,
        )
        batch_records = [records[cid] for cid in id_batch_list if cid in emb_map]
        if not batch_records:
            continue

        yield EmbeddingBatch(
            concept_ids=np.asarray([r.concept_id for r in batch_records], dtype=np.int64),
            embeddings=np.asarray([emb_map[r.concept_id] for r in batch_records], dtype=np.float32),
            domain_ids=[r.domain_id for r in batch_records],
            vocabulary_ids=[r.vocabulary_id for r in batch_records],
            is_standard=[r.is_standard for r in batch_records],
            is_valid=[r.is_valid for r in batch_records],
            is_classification=[r.is_classification for r in batch_records],
        )


def validate_bundle(f: h5py.File) -> None:
    """Raise :class:`BundleCorruptionError` if *f* doesn't match the bundle schema."""
    datasets = required_datasets(_schema_version(f.attrs))
    missing_attrs = [a for a in REQUIRED_ATTRS if a not in f.attrs]
    missing_datasets = [d for d in datasets if d not in f]
    if missing_attrs or missing_datasets:
        raise BundleCorruptionError(
            f"Bundle '{f.filename}' does not match the expected schema. "
            f"Missing datasets: {missing_datasets or 'none'}. "
            f"Missing attributes: {missing_attrs or 'none'}."
        )

    row_count = int(get_required_attribute(f.attrs, ATTR_ROW_COUNT))
    for ds_name in datasets:
        dataset = get_required_dataset(f, ds_name)
        if dataset.shape[0] != row_count:
            raise BundleCorruptionError(
                f"Bundle '{f.filename}': dataset '{ds_name}' has "
                f"{dataset.shape[0]} rows but 'row_count' attribute says {row_count}."
            )

    dimensions = int(get_required_attribute(f.attrs, ATTR_DIMENSIONS))
    embeddings_dataset = get_required_dataset(f, EMBEDDINGS)
    if embeddings_dataset.shape[1] != dimensions:
        raise BundleCorruptionError(
            f"Bundle '{f.filename}': '{EMBEDDINGS}' dataset has dimensionality "
            f"{embeddings_dataset.shape[1]} but 'dimensions' attribute says {dimensions}."
        )


def export_bundle(
    backend: EmbeddingStoreReader,
    model_name: str,
    output_dir: Path | str,
    batch_size: int = 100_000,
) -> tuple[BundleMetadata, Path]:
    """Stream every embedding for *model_name* into one HDF5 bundle.

    Raw, never-normalized vectors are written directly into a chunked,
    disk-backed dataset batch by batch, so peak memory stays close to one
    batch's worth regardless of how many rows are exported.

    The output filename is derived from the model's
    :attr:`EmbeddingModelRecord.storage_identifier` (already unique per
    model) under *output_dir*: never a caller-supplied literal path.

    Returns
    -------
    tuple[BundleMetadata, Path]
        The written bundle's metadata and the path it was written to.

    Raises
    ------
    ValueError
        If the model is not registered, or has no stored embeddings.
    """
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    record = backend.get_registered_model(model_name=model_name)
    if record is None:
        raise ValueError(f"Model '{model_name}' is not registered in the backend.")

    h5_path = output_dir / f"{record.storage_identifier}.h5"

    all_ids = sorted(backend.get_stored_concept_ids(model_name=model_name))
    if not all_ids:
        raise ValueError(f"No embeddings found for '{model_name}'. Nothing to export.")

    n = len(all_ids)
    dimensions = record.dimensions

    with h5py.File(h5_path, "w") as f:
        chunk_rows = min(batch_size, n)
        emb_ds = f.create_dataset(
            EMBEDDINGS,
            shape=(n, dimensions),
            maxshape=(n, dimensions),
            dtype="float32",
            chunks=(chunk_rows, dimensions),
        )
        cid_ds = f.create_dataset(
            CONCEPT_IDS, shape=(n,), maxshape=(n,), dtype="int64", chunks=(chunk_rows,)
        )
        domain_ds = f.create_dataset(
            DOMAIN_IDS,
            shape=(n,),
            maxshape=(n,),
            dtype=h5py.string_dtype(),
            chunks=(chunk_rows,),
        )
        vocab_ds = f.create_dataset(
            VOCABULARY_IDS,
            shape=(n,),
            maxshape=(n,),
            dtype=h5py.string_dtype(),
            chunks=(chunk_rows,),
        )
        standard_ds = f.create_dataset(
            IS_STANDARD, shape=(n,), maxshape=(n,), dtype="bool", chunks=(chunk_rows,)
        )
        valid_ds = f.create_dataset(
            IS_VALID, shape=(n,), maxshape=(n,), dtype="bool", chunks=(chunk_rows,)
        )
        classification_ds = f.create_dataset(
            IS_CLASSIFICATION, shape=(n,), maxshape=(n,), dtype="bool", chunks=(chunk_rows,)
        )

        cursor = 0
        for batch in tqdm(
            stream_embedding_batches(backend, model_name, all_ids, batch_size),
            total=(n + batch_size - 1) // batch_size,
            desc="Streaming export to bundle",
        ):
            batch_n = len(batch.concept_ids)
            end = cursor + batch_n
            emb_ds[cursor:end] = batch.embeddings
            cid_ds[cursor:end] = batch.concept_ids
            domain_ds[cursor:end] = batch.domain_ids
            vocab_ds[cursor:end] = batch.vocabulary_ids
            standard_ds[cursor:end] = batch.is_standard
            valid_ds[cursor:end] = batch.is_valid
            classification_ds[cursor:end] = batch.is_classification
            cursor = end

        if cursor < n:
            logger.warning(
                "%d concept id(s) reported as stored had no embedding row; "
                "truncating bundle from %d to %d rows.",
                n - cursor,
                n,
                cursor,
            )
            for ds_name in REQUIRED_DATASETS:
                ds = get_required_dataset(f, ds_name)
                ds.resize((cursor,) + ds.shape[1:])
            n = cursor

        meta = BundleMetadata(
            model_name=model_name,
            dimensions=dimensions,
            provider_type=record.provider_type,
            index_config=record.index_config,
            row_count=n,
            exported_at=_now_iso(),
            storage_precision=record.storage_precision,
        )
        f.attrs[ATTR_SCHEMA_VERSION] = SCHEMA_VERSION
        f.attrs[ATTR_OMOP_EMB_VERSION] = _pkg_version("omop-emb")
        f.attrs[ATTR_MODEL_NAME] = meta.model_name
        f.attrs[ATTR_DIMENSIONS] = meta.dimensions
        f.attrs[ATTR_PROVIDER_TYPE] = meta.provider_type
        f.attrs[ATTR_INDEX_CONFIG] = json.dumps(meta.index_config.to_dict())
        if meta.storage_precision is not None:
            f.attrs[ATTR_STORAGE_PRECISION] = meta.storage_precision.value
        f.attrs[ATTR_ROW_COUNT] = meta.row_count
        f.attrs[ATTR_EXPORTED_AT] = meta.exported_at

    logger.info(
        "Bundle export complete: %d vectors, file='%s'.",
        meta.row_count,
        h5_path,
    )
    return meta, h5_path


def _importable_precision(
    backend: EmbeddingBackend, meta: BundleMetadata
) -> VectorPrecision | None:
    """Storage precision to register an imported model with.

    The bundle's own when the backend supports it, otherwise ``None`` so the
    backend picks its default. The vectors in a bundle are float32 either way.
    """
    precision = meta.storage_precision
    if precision is None or precision in backend.capabilities.storage.precisions:
        return precision
    logger.warning(
        "Backend '%s' does not support '%s' storage; importing '%s' with its default precision.",
        backend.backend_name,
        precision.value,
        meta.model_name,
    )
    return None


def _importable_index_config(
    backend: EmbeddingBackend, meta: BundleMetadata, storage_precision: VectorPrecision
) -> IndexConfig:
    """Index config to rebuild an imported model with.

    The bundle's own, without the options the backend cannot honour
    (``index_precision``, ``max_scan_tuples`` and the partial index settings),
    which are dropped with a warning. Anything else the backend cannot build
    is an error.

    Parameters
    ----------
    backend : EmbeddingBackend
        Backend the bundle is imported into.
    meta : BundleMetadata
        Metadata of the bundle.
    storage_precision : VectorPrecision
        Precision of the model's column on this backend.

    Raises
    ------
    UnsupportedIndexConfigError
        If the backend cannot build the resulting index.
    """
    config = meta.index_config
    index = backend.capabilities.index(config.index_type)
    dropped: dict[str, Any] = {}
    if config.index_precision is not None and config.index_precision not in index.precisions:
        dropped["index_precision"] = None
    if (
        isinstance(config, HNSWIndexConfig)
        and config.max_scan_tuples is not None
        and not index.max_scan_tuples
    ):
        dropped["max_scan_tuples"] = None
    if (
        isinstance(config, HNSWIndexConfig)
        and config.partial_domain_indexes
        and not index.partial_domain_indexes
    ):
        dropped["partial_domain_indexes"] = False
        dropped["partial_valid_only"] = False
    if dropped:
        logger.warning(
            "Backend '%s' does not support %s; rebuilding the index of '%s' without.",
            backend.backend_name,
            " or ".join(dropped),
            meta.model_name,
        )
        config = replace(config, **dropped)
    backend.capabilities.validate_index_config(
        config, dimensions=meta.dimensions, storage_precision=storage_precision
    )
    return config


def import_bundle(
    backend: EmbeddingBackend,
    h5_path: Path | str,
    force: bool = False,
    batch_size: int = 10_000,
    rebuild_index: bool = False,
    disable_progress: bool = False,
) -> int:
    """Stream every row of a bundle produced by :func:`export_bundle` into *backend*.

    Registers the model from the bundle's attributes if it isn't already
    registered. Vectors are read straight from the bundle's ``embeddings``
    dataset: never reconstructed from a FAISS index: so magnitudes are
    preserved exactly regardless of metric.

    A brand-new registration is backdated to the bundle's own ``exported_at``
    (the moment the *source* data was snapshotted) rather than "now", so a
    FAISS cache built after that point on the source machine still validates
    as fresh once shipped alongside this bundle and imported elsewhere.

    Pass ``rebuild_index=True`` to build the index recorded in the bundle's
    ``index_config`` right after the vectors land (registration itself only
    ever creates a FLAT index).

    Pass ``disable_progress=True`` to suppress the progress bar, e.g. in a
    non-interactive or logged context.

    Raises
    ------
    FileNotFoundError
        If *h5_path* does not exist.
    BundleCorruptionError
        If the file is missing required datasets/attributes or has
        inconsistent shapes.
    UnsupportedBundleVersionError
        If the bundle's schema version is not supported.
    RuntimeError
        If the backend already has embeddings for this model and
        ``force`` is ``False``.
    UnsupportedIndexConfigError
        If ``rebuild_index`` is ``True`` and the backend does not support the
        bundle's index type or metric.
    """
    h5_path = Path(h5_path).expanduser().resolve()
    if not h5_path.exists():
        raise FileNotFoundError(f"Bundle file not found at '{h5_path}'.")

    with h5py.File(h5_path, "r") as f:
        validate_bundle(f)
        meta = BundleMetadata.from_h5_attrs(f.attrs)

        registered = backend.get_registered_model(model_name=meta.model_name)
        was_already_registered = registered is not None
        if not force and was_already_registered:
            existing = backend.get_embedding_count(model_name=meta.model_name)
            if existing > 0:
                raise RuntimeError(
                    f"Backend already has {existing} embeddings for '{meta.model_name}'. "
                    "Pass force=True to overwrite."
                )

        precision = None if registered else _importable_precision(backend, meta)
        index_config = None
        if rebuild_index:
            index_config = _importable_index_config(
                backend,
                meta,
                backend.storage_precision_of(registered)
                if registered
                else precision or backend.default_storage_precision(meta.dimensions),
            )

        if not was_already_registered:
            backend.register_model(
                model_name=meta.model_name,
                provider_type=meta.provider_type,
                dimensions=meta.dimensions,
                storage_precision=precision,
                registered_at=datetime.fromisoformat(meta.exported_at),
            )

        emb_ds = get_required_dataset(f, EMBEDDINGS)
        cid_ds = get_required_dataset(f, CONCEPT_IDS)
        domain_ds = get_required_dataset(f, DOMAIN_IDS).asstr()
        vocab_ds = get_required_dataset(f, VOCABULARY_IDS).asstr()
        standard_ds = get_required_dataset(f, IS_STANDARD)
        valid_ds = get_required_dataset(f, IS_VALID)
        classification_ds = (
            get_required_dataset(f, IS_CLASSIFICATION)
            if IS_CLASSIFICATION in required_datasets(_schema_version(f.attrs))
            else None
        )
        n = meta.row_count

        def _batches():
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                cids = cid_ds[start:end]
                domains = domain_ds[start:end]
                vocabs = vocab_ds[start:end]
                standards = standard_ds[start:end]
                valids = valid_ds[start:end]
                classifications = (
                    classification_ds[start:end] if classification_ds is not None else None
                )
                records = [
                    ConceptEmbeddingRecord(
                        concept_id=int(cids[i]),
                        domain_id=str(domains[i]),
                        vocabulary_id=str(vocabs[i]),
                        is_standard=bool(standards[i]),
                        is_valid=bool(valids[i]),
                        is_classification=bool(classifications[i])
                        if classifications is not None
                        else False,
                    )
                    for i in range(end - start)
                ]
                yield records, np.asarray(emb_ds[start:end], dtype=np.float32)

        backend.bulk_upsert_embeddings(
            model_name=meta.model_name,
            batches=_batches(),
            total_n_batches=(n + batch_size - 1) // batch_size,
            disable_progress=disable_progress,
        )

        if was_already_registered:
            backend.refresh_model_updated_at_timestamp(model_name=meta.model_name)

    if index_config is not None:
        backend.rebuild_index(model_name=meta.model_name, index_config=index_config)
        logger.info(
            "Rebuilt index (%s) for '%s'.",
            index_config.index_type.value,
            meta.model_name,
        )

    logger.info(
        "Imported %d vectors for '%s' from bundle '%s'.",
        n,
        meta.model_name,
        h5_path,
    )
    return n
