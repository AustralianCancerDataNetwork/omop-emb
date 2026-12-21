"""Unit tests for embedding generation.

Covers ``EmbeddingReaderInterface.generate_embeddings()`` and
``EmbeddingWriterInterface``'s non-CDM-dependent behavior (construction,
``embedding_dim`` caching, ``embed_texts``). Model calling itself
(construction, canonicalization, dimension discovery, batching, and
role-prefix application) is ``omop_llm``'s own tested responsibility:
``ModelBackend`` is mocked here.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pytest
from oa_configurator.resolver import ResolvedModel, ResolvedProvider
from omop_alchemy.cdm.model.vocabulary import Concept
from omop_alchemy.cross_database import cdm_sessionmaker
from sqlalchemy import insert

from omop_emb.backends.db_utils import table_for
from omop_emb.backends.embedding_table import ConceptEmbeddingRecord
from omop_emb.config import BackendType, MetricType
from omop_emb.interface import (
    EmbeddingReaderInterface,
    EmbeddingRole,
    EmbeddingWriterInterface,
)

from .conftest import sqlite_cdm_database

OLLAMA_BASE = "http://localhost:11434"
OLLAMA_MODEL = "nomic-embed-text:v1.5"


def _make_resolved_model(
    *,
    provider: str = "ollama",
    model: str = OLLAMA_MODEL,
    base_url: str | None = OLLAMA_BASE,
    api_key: str | None = "ollama",
    embedding_dim: int | None = None,
    document_prefix: str | None = None,
    query_prefix: str | None = None,
    configuration: dict | None = None,
) -> ResolvedModel:
    return ResolvedModel(
        name="test-model",
        provider=ResolvedProvider(
            name="test-provider", provider=provider, base_url=base_url, api_key=api_key
        ),
        model=model,
        embedding_dim=embedding_dim,
        document_prefix=document_prefix,
        query_prefix=query_prefix,
        embeddings=True,
        tool_use=False,
        structured_output=False,
        extended_thinking=False,
        configuration=configuration or {},
    )


def _mock_model_backend(
    vectors: list[list[float]] | None = None,
    dim: int | None = None,
    model: str = OLLAMA_MODEL,
    provider: str = "ollama",
) -> Mock:
    backend = Mock()
    backend.model = model
    backend.provider = provider
    if vectors is not None:
        backend.embed_texts.return_value = vectors
    if dim is not None:
        backend.dimensions.return_value = dim
    return backend


def _mock_storage_backend() -> Mock:
    backend = Mock()
    backend.backend_name = BackendType.PGVECTOR.value
    backend.get_registered_model.return_value = None
    return backend


# ---------------------------------------------------------------------------
# EmbeddingReaderInterface.generate_embeddings(): shape validation, role/batch_size passthrough
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestGenerateEmbeddings:
    def test_single_string_returns_2d_array(self):
        backend = _mock_model_backend(vectors=[[0.1, 0.2, 0.3]])
        result = EmbeddingReaderInterface.generate_embeddings(
            backend, "hello", role=EmbeddingRole.DOCUMENT
        )
        assert result.shape == (1, 3)

    def test_list_input_returns_correct_shape(self):
        backend = _mock_model_backend(vectors=[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        result = EmbeddingReaderInterface.generate_embeddings(
            backend, ["a", "b", "c"], role=EmbeddingRole.DOCUMENT
        )
        assert result.shape == (3, 2)

    def test_values_preserved_in_output(self):
        backend = _mock_model_backend(vectors=[[1.0, 2.0]])
        result = EmbeddingReaderInterface.generate_embeddings(
            backend, "text", role=EmbeddingRole.DOCUMENT
        )
        np.testing.assert_array_almost_equal(result[0], [1.0, 2.0])

    def test_batch_size_forwarded_to_backend(self):
        backend = _mock_model_backend(vectors=[[1.0]])
        EmbeddingReaderInterface.generate_embeddings(
            backend, ["a"], role=EmbeddingRole.DOCUMENT, batch_size=8
        )
        backend.embed_texts.assert_called_once_with(
            ["a"], role=EmbeddingRole.DOCUMENT, batch_size=8
        )

    def test_role_forwarded_to_backend(self):
        backend = _mock_model_backend(vectors=[[0.1]])
        EmbeddingReaderInterface.generate_embeddings(backend, "diabetes", role=EmbeddingRole.QUERY)
        backend.embed_texts.assert_called_once_with(
            ["diabetes"], role=EmbeddingRole.QUERY, batch_size=None
        )

    def test_raises_on_non_2d_result(self):
        backend = _mock_model_backend(vectors=[0.1, 0.2, 0.3])  # ty: ignore[invalid-argument-type] - purposefully wrong shape
        with pytest.raises(RuntimeError, match="2-D"):
            EmbeddingReaderInterface.generate_embeddings(
                backend, "hello", role=EmbeddingRole.DOCUMENT
            )

    def test_raises_on_non_finite_result(self):
        backend = _mock_model_backend(vectors=[[0.1, float("nan")]])
        with pytest.raises(RuntimeError, match="NaN or infinite"):
            EmbeddingReaderInterface.generate_embeddings(
                backend, "hello", role=EmbeddingRole.DOCUMENT
            )

    def test_returns_float32(self):
        backend = _mock_model_backend(vectors=[[0.1, 0.2]])
        result = EmbeddingReaderInterface.generate_embeddings(
            backend, "hello", role=EmbeddingRole.DOCUMENT
        )
        assert result.dtype == np.float32

    def test_raises_on_row_count_mismatch(self):
        backend = _mock_model_backend(vectors=[[0.1, 0.2]])  # 1 row for 2 texts
        with pytest.raises(RuntimeError, match="Expected 2 embeddings"):
            EmbeddingReaderInterface.generate_embeddings(
                backend, ["a", "b"], role=EmbeddingRole.DOCUMENT
            )


# ---------------------------------------------------------------------------
# EmbeddingWriterInterface: construction builds the ModelBackend from a ResolvedModel
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestEmbeddingWriterInterfaceConstruction:
    def test_model_backend_built_from_resolved_model(self):
        resolved = _make_resolved_model(model="nomic-embed-text")
        with patch("omop_emb.interface.build_model_backend_from_resolved") as mock_build:
            mock_build.return_value = _mock_model_backend(dim=768)

            EmbeddingWriterInterface(
                backend=_mock_storage_backend(),
                metric_type=MetricType.COSINE,
                resolved_model=resolved,
            )

        mock_build.assert_called_once_with(resolved)

    def test_canonical_model_name_read_from_backend(self):
        resolved = _make_resolved_model()
        with patch("omop_emb.interface.build_model_backend_from_resolved") as mock_build:
            mock_build.return_value = _mock_model_backend(model="nomic-embed-text:v1.5")
            iface = EmbeddingWriterInterface(
                backend=_mock_storage_backend(),
                metric_type=MetricType.COSINE,
                resolved_model=resolved,
            )
        assert iface.canonical_model_name == "nomic-embed-text:v1.5"

    def test_provider_type_read_from_backend(self):
        resolved = _make_resolved_model(provider="anthropic")
        with patch("omop_emb.interface.build_model_backend_from_resolved") as mock_build:
            mock_build.return_value = _mock_model_backend(provider="anthropic")
            iface = EmbeddingWriterInterface(
                backend=_mock_storage_backend(),
                metric_type=MetricType.COSINE,
                resolved_model=resolved,
            )
        assert iface.provider_type == "anthropic"


# ---------------------------------------------------------------------------
# EmbeddingWriterInterface.embedding_dim: lazy resolution, cached
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestEmbeddingDimCaching:
    def test_dimensions_resolved_and_cached(self):
        resolved = _make_resolved_model()
        with patch("omop_emb.interface.build_model_backend_from_resolved") as mock_build:
            model_backend = _mock_model_backend(dim=768)
            mock_build.return_value = model_backend
            iface = EmbeddingWriterInterface(
                backend=_mock_storage_backend(),
                metric_type=MetricType.COSINE,
                resolved_model=resolved,
            )
        assert iface.embedding_dim == 768
        assert iface.embedding_dim == 768
        model_backend.dimensions.assert_called_once()


# ---------------------------------------------------------------------------
# EmbeddingWriterInterface.embed_texts(): default vs. per-call batch size
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestEmbeddingWriterInterfaceEmbedTexts:
    def _make_interface(self, model_backend: Mock) -> EmbeddingWriterInterface:
        resolved = _make_resolved_model()
        with patch("omop_emb.interface.build_model_backend_from_resolved") as mock_build:
            mock_build.return_value = model_backend
            return EmbeddingWriterInterface(
                backend=_mock_storage_backend(),
                metric_type=MetricType.COSINE,
                resolved_model=resolved,
                embedding_batch_size=16,
            )

    def test_uses_default_batch_size(self):
        model_backend = _mock_model_backend(vectors=[[1.0]])
        iface = self._make_interface(model_backend)
        iface.embed_texts(["a"], role=EmbeddingRole.DOCUMENT)
        model_backend.embed_texts.assert_called_once_with(
            ["a"], role=EmbeddingRole.DOCUMENT, batch_size=16
        )

    def test_batch_size_override(self):
        model_backend = _mock_model_backend(vectors=[[1.0]])
        iface = self._make_interface(model_backend)
        iface.embed_texts(["a"], role=EmbeddingRole.DOCUMENT, batch_size=4)
        model_backend.embed_texts.assert_called_once_with(
            ["a"], role=EmbeddingRole.DOCUMENT, batch_size=4
        )


def test_a_changed_concept_class_makes_a_stored_record_stale():
    record = ConceptEmbeddingRecord(
        1, "Condition", "SNOMED", True, True, concept_class_id="Clinical Finding"
    )
    values = {
        "domain_id": "Condition",
        "vocabulary_id": "SNOMED",
        "is_standard": True,
        "is_valid": True,
        "is_classification": False,
        "concept_class_id": "Clinical Finding",
    }
    assert record.matches_cdm_row(SimpleNamespace(**values))
    assert not record.matches_cdm_row(SimpleNamespace(**{**values, "concept_class_id": "Disorder"}))
    assert not replace(record, concept_class_id="").matches_cdm_row(SimpleNamespace(**values))


@pytest.mark.parametrize("write", [False, True])
def test_concept_embedding_preparation_preserves_metadata_and_single_batch_writes(write):
    storage = _mock_storage_backend()
    model = _mock_model_backend(vectors=[[0.25, 0.75]], dim=2)
    record = ConceptEmbeddingRecord(
        42, "Condition", "SNOMED", True, False, concept_class_id="Clinical Finding"
    )
    with patch("omop_emb.interface.build_model_backend_from_resolved", return_value=model):
        writer = EmbeddingWriterInterface(
            backend=storage, metric_type=MetricType.COSINE, resolved_model=_make_resolved_model()
        )
    kwargs: dict[str, Any] = {
        "concept_ids": [42],
        "concept_texts": ["A condition"],
        "concept_meta": {42: record},
        "batch_size": 4,
    }
    if write:
        embeddings = writer.embed_and_upsert_concepts(**kwargs)
        assert storage.upsert_embeddings.call_args.kwargs["records"] == [record]
        np.testing.assert_array_equal(
            storage.upsert_embeddings.call_args.kwargs["embeddings"], embeddings
        )
    else:
        records, embeddings = writer.embed_concepts(**kwargs)
        assert records == [record]
    np.testing.assert_array_equal(embeddings, [[0.25, 0.75]])
    model.embed_texts.assert_called_once_with(
        ["A condition"], role=EmbeddingRole.DOCUMENT, batch_size=4
    )
    assert storage.upsert_embeddings.call_count == int(write)
    assert storage.refresh_model_updated_at_timestamp.call_count == int(write)


def test_population_batches_include_missing_and_metadata_changed_concepts():
    resolved = sqlite_cdm_database()
    cdm_engine, vocab_engine = resolved.create_engines()
    table_for(Concept).create(vocab_engine)
    base = {
        "concept_name": "Concept",
        "domain_id": "Condition",
        "vocabulary_id": "SNOMED",
        "concept_class_id": "Clinical Finding",
        "standard_concept": "S",
        "concept_code": "code",
        "valid_start_date": date(2020, 1, 1),
        "valid_end_date": date(2099, 12, 31),
        "invalid_reason": None,
    }
    with vocab_engine.begin() as connection:
        connection.execute(
            insert(Concept),
            [dict(base, concept_id=concept_id) for concept_id in (1, 2, 3)],
        )

    storage = _mock_storage_backend()
    storage.get_concept_filter_metadata.side_effect = (
        {
            1: ConceptEmbeddingRecord(
                1, "Condition", "SNOMED", True, True, concept_class_id="Clinical Finding"
            ),
            2: ConceptEmbeddingRecord(
                2, "Measurement", "SNOMED", True, True, concept_class_id="Clinical Finding"
            ),
        },
        {},
    )
    with patch("omop_emb.interface.build_model_backend_from_resolved") as mock_build:
        mock_build.return_value = _mock_model_backend(dim=3)
        writer = EmbeddingWriterInterface(
            backend=storage,
            metric_type=MetricType.COSINE,
            resolved_model=_make_resolved_model(),
            cdm_session_factory=cdm_sessionmaker(resolved, primary=cdm_engine, vocab=vocab_engine),
        )

    batches = tuple(
        writer.get_concepts_requiring_embedding_batched(
            batch_size=2,
        )
    )

    assert tuple(tuple(batch) for batch in batches) == ((2, 3),)


@pytest.mark.unit
def test_delete_concept_embeddings_deletes_then_marks_the_model_updated():
    storage = _mock_storage_backend()
    storage.delete_embeddings.return_value = 2
    with patch("omop_emb.interface.build_model_backend_from_resolved") as mock_build:
        mock_build.return_value = _mock_model_backend(model="model:v1")
        writer = EmbeddingWriterInterface(
            backend=storage,
            metric_type=MetricType.COSINE,
            resolved_model=_make_resolved_model(),
        )

    assert writer.delete_concept_embeddings([1, 2]) == 2

    storage.delete_embeddings.assert_called_once_with(model_name="model:v1", concept_ids=[1, 2])
    storage.refresh_model_updated_at_timestamp.assert_called_once_with(model_name="model:v1")
