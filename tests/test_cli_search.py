from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
import typer
from oa_configurator import ConfigurationError
from omop_alchemy.cdm.query import ConceptFilter

from omop_emb.cli import cli_embeddings


@pytest.fixture
def search_args_without_cdm(monkeypatch) -> dict[str, Any]:
    """Run the ``search`` command with no CDM configured and capture what ``_search`` receives."""
    config = SimpleNamespace(vector_store_name="test-store")
    resolved_store = SimpleNamespace(faiss_cache_dir=None)
    search_args: dict[str, Any] = {}
    monkeypatch.setattr(cli_embeddings, "get_config", lambda: config)
    monkeypatch.setattr(cli_embeddings, "resolve_model", lambda _name, _config: "model")
    monkeypatch.setattr(
        cli_embeddings.Resolver,
        "from_active_config",
        classmethod(
            lambda _cls: SimpleNamespace(
                resolve_vector_store=lambda _name: resolved_store,
            )
        ),
    )
    monkeypatch.setattr(
        cli_embeddings, "open_vector_store_reader", lambda _store: nullcontext("store")
    )

    def unconfigured_cdm():
        raise ConfigurationError("cdm_db is not configured")

    monkeypatch.setattr(cli_embeddings, "open_cdm_sessions", unconfigured_cdm)
    monkeypatch.setattr(
        cli_embeddings,
        "_search",
        lambda _queries, **kwargs: search_args.update(kwargs),
    )
    return search_args


def test_search_skips_enrichment_when_cdm_is_unconfigured(search_args_without_cdm):
    cli_embeddings.search(queries=["query"])

    assert search_args_without_cdm["cdm_sessions"] is None
    assert search_args_without_cdm["distinct"] is False
    assert search_args_without_cdm["cdm_concepts_only"] is False


def test_cdm_concepts_only_needs_a_configured_cdm(search_args_without_cdm):
    with pytest.raises(typer.Exit) as exit_info:
        cli_embeddings.search(queries=["query"], cdm_concepts_only=True)

    assert exit_info.value.exit_code == 1
    assert search_args_without_cdm == {}


def test_include_classification_reaches_the_concept_filter(monkeypatch):
    captured = {}

    class FakeReader:
        def __init__(self, **_kwargs):
            pass

        def get_nearest_concepts_from_query_texts(self, **kwargs):
            captured.update(kwargs)
            return ((),)

    monkeypatch.setattr(cli_embeddings, "EmbeddingReaderInterface", FakeReader)
    monkeypatch.setattr(
        cli_embeddings,
        "build_model_backend_from_resolved",
        lambda _model: SimpleNamespace(model="model", provider="provider"),
    )

    options: dict[str, Any] = {
        "store": "store",
        "cdm_sessions": None,
        "resolved_model": "model",
        "metric_type": "metric",
        "faiss_cache_dir": None,
        "batch_size": 1,
        "k": 3,
        "standard_only": True,
        "include_classification": True,
        "domains": None,
        "vocabularies": None,
        "distinct": False,
    }

    cli_embeddings._search((query for query in ["query"]), **options)

    assert captured["concept_filter"] == ConceptFilter(
        require_standard=True, include_classification=True
    )


def test_cdm_concepts_only_reaches_the_search(monkeypatch):
    captured = {}

    class FakeReader:
        def __init__(self, **_kwargs):
            pass

        def get_nearest_concepts_from_query_texts(self, **kwargs):
            captured.update(kwargs)
            return ((),)

    monkeypatch.setattr(cli_embeddings, "EmbeddingReaderInterface", FakeReader)
    monkeypatch.setattr(
        cli_embeddings,
        "build_model_backend_from_resolved",
        lambda _model: SimpleNamespace(model="model", provider="provider"),
    )
    options: dict[str, Any] = {
        "store": "store",
        "cdm_sessions": None,
        "resolved_model": "model",
        "metric_type": "metric",
        "faiss_cache_dir": None,
        "batch_size": 1,
        "k": 3,
        "standard_only": False,
        "include_classification": False,
        "domains": None,
        "vocabularies": None,
        "distinct": False,
    }

    cli_embeddings._search((query for query in ["query"]), **options)
    assert captured["cdm_concepts_only"] is False

    cli_embeddings._search((query for query in ["query"]), **options, cdm_concepts_only=True)
    assert captured["cdm_concepts_only"] is True
