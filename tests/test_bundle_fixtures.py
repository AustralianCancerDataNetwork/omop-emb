"""Committed bundles of every schema version import, and a re-export reads back the same."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from omop_emb.backends.base_backend import ConceptEmbeddingRecord
from omop_emb.config import MetricType
from omop_emb.storage import embedding_bundle

from . import bundle_fixtures as data
from .conftest import make_svec_backend, populate

pytest.importorskip("h5py", reason="h5py not installed")

fixtures = pytest.mark.parametrize("fixture", data.FIXTURES, ids=lambda f: f.filename)


def _stored_records(backend) -> dict[int, ConceptEmbeddingRecord]:
    return backend.get_concept_filter_metadata(
        model_name=data.MODEL_NAME, concept_ids=data.CONCEPT_IDS
    )


def _assert_holds_the_fixture_content(backend) -> None:
    vectors = backend.get_embeddings_by_concept_ids(
        model_name=data.MODEL_NAME, concept_ids=data.CONCEPT_IDS
    )
    records = _stored_records(backend)
    for i, concept_id in enumerate(data.CONCEPT_IDS):
        np.testing.assert_allclose(vectors[concept_id], data.EMBEDDINGS[i], atol=1e-6)
        record = records[concept_id]
        assert record.domain_id == data.DOMAIN_IDS[i]
        assert record.vocabulary_id == data.VOCABULARY_IDS[i]
        assert record.is_standard == data.IS_STANDARD[i]
        assert record.is_valid == data.IS_VALID[i]
        assert record.is_classification == data.IS_CLASSIFICATION[i]
        assert record.concept_class_id == data.CONCEPT_CLASS_IDS[i]


@pytest.mark.unit
class TestCommittedBundles:
    @fixtures
    def test_bundle_matches_its_schema(self, fixture):
        with h5py.File(fixture.path) as f:
            embedding_bundle.validate_bundle(f)
            assert f.attrs["schema_version"] == fixture.version

    @fixtures
    def test_metadata_reads_the_recorded_index(self, fixture):
        with h5py.File(fixture.path) as f:
            meta = embedding_bundle.BundleMetadata.from_h5_attrs(f.attrs)
        assert meta.model_name == data.MODEL_NAME
        assert meta.dimensions == data.DIMENSIONS
        assert meta.index_config.index_type.value == fixture.index
        if fixture.index == "hnsw":
            assert meta.index_config.metric_type is MetricType.L2

    @fixtures
    def test_import_restores_vectors_and_concept_metadata(self, fixture):
        backend = make_svec_backend()
        imported = embedding_bundle.import_bundle(backend=backend, h5_path=fixture.path)

        assert imported == len(data.CONCEPT_IDS)
        record = backend.get_registered_model(model_name=data.MODEL_NAME)
        assert record is not None
        assert record.dimensions == data.DIMENSIONS
        assert record.provider_type == data.PROVIDER_TYPE
        _assert_holds_the_fixture_content(backend)

    @fixtures
    def test_reexport_is_current_and_imports_again(self, fixture, tmp_path):
        source = make_svec_backend()
        embedding_bundle.import_bundle(backend=source, h5_path=fixture.path)
        _, exported = embedding_bundle.export_bundle(
            backend=source, model_name=data.MODEL_NAME, output_dir=tmp_path
        )
        with h5py.File(exported) as f:
            assert f.attrs["schema_version"] == embedding_bundle.SCHEMA_VERSION

        target = make_svec_backend()
        embedding_bundle.import_bundle(backend=target, h5_path=exported)
        _assert_holds_the_fixture_content(target)

    def test_current_export_matches_the_current_fixture(self, tmp_path):
        fixture = next(f for f in data.FIXTURES if f.version == 4 and f.index == "flat")
        backend = make_svec_backend()
        records = [
            ConceptEmbeddingRecord(
                concept_id=data.CONCEPT_IDS[i],
                domain_id=data.DOMAIN_IDS[i],
                vocabulary_id=data.VOCABULARY_IDS[i],
                is_standard=data.IS_STANDARD[i],
                is_valid=data.IS_VALID[i],
                is_classification=data.IS_CLASSIFICATION[i],
                concept_class_id=data.CONCEPT_CLASS_IDS[i],
            )
            for i in range(len(data.CONCEPT_IDS))
        ]
        populate(backend, records, data.EMBEDDINGS, model_name=data.MODEL_NAME)
        _, exported = embedding_bundle.export_bundle(
            backend=backend, model_name=data.MODEL_NAME, output_dir=tmp_path
        )

        volatile = {"omop_emb_version", "exported_at"}
        with h5py.File(exported) as written, h5py.File(fixture.path) as committed:
            assert set(written) == set(committed)
            for name in committed:
                np.testing.assert_array_equal(written[name][()], committed[name][()])
            for name in set(committed.attrs) - volatile:
                assert written.attrs[name] == committed.attrs[name], name
            assert set(written.attrs) == set(committed.attrs)
