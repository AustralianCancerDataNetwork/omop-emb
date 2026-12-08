"""``maintenance init-store`` and ``maintenance register-model``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from omop_emb import interface
from omop_emb.backends import open_vector_store_reader, open_vector_store_writer
from omop_emb.cli import cli_maintenance
from omop_emb.config import VectorPrecision

from .conftest import (
    EMBEDDING_DIM,
    MODEL_NAME,
    PROVIDER_TYPE,
    sqlite_resolved_vector_store,
)

runner = CliRunner()


@pytest.fixture
def store(tmp_path, monkeypatch):
    resolved = sqlite_resolved_vector_store(str(tmp_path / "test.db"))
    config = SimpleNamespace(vector_store_name="default")
    monkeypatch.setattr(
        cli_maintenance.OmopEmbConfig, "get_config", classmethod(lambda _cls: config)
    )
    monkeypatch.setattr(cli_maintenance, "get_config", lambda: config)
    monkeypatch.setattr(cli_maintenance, "resolve_model", lambda _name, _cfg: None)
    monkeypatch.setattr(
        cli_maintenance.Resolver,
        "from_active_config",
        classmethod(lambda _cls: SimpleNamespace(resolve_vector_store=lambda _name: resolved)),
    )
    return resolved


def _serve_dimensions(monkeypatch, dimensions: int) -> None:
    model = SimpleNamespace(model=MODEL_NAME, provider=PROVIDER_TYPE, dimensions=lambda: dimensions)
    monkeypatch.setattr(interface, "build_model_backend_from_resolved", lambda _: model)


def _registered(store) -> list[str]:
    with open_vector_store_reader(store) as reader:
        return [record.model_name for record in reader.get_registered_models()]


def test_init_store_creates_the_registry_without_registering_a_model(store) -> None:
    result = runner.invoke(cli_maintenance.app, ["init-store"])

    assert result.exit_code == 0
    assert "0 registered models" in result.output
    assert _registered(store) == []


def test_init_store_is_safe_to_re_run_and_keeps_registrations(store) -> None:
    with open_vector_store_writer(store) as writer:
        writer.register_model(
            model_name=MODEL_NAME, provider_type=PROVIDER_TYPE, dimensions=EMBEDDING_DIM
        )

    for _ in range(2):
        result = runner.invoke(cli_maintenance.app, ["init-store"])
        assert result.exit_code == 0
        assert "1 registered model)" in result.output

    assert _registered(store) == [MODEL_NAME]


def test_register_model_registers_without_embedding(store, monkeypatch) -> None:
    _serve_dimensions(monkeypatch, EMBEDDING_DIM)

    result = runner.invoke(cli_maintenance.app, ["register-model"])

    assert result.exit_code == 0
    assert f"'{MODEL_NAME}' registered ({EMBEDDING_DIM} dimensions)" in result.output
    with open_vector_store_reader(store) as reader:
        assert not reader.has_any_embeddings(model_name=MODEL_NAME)


def test_register_model_is_safe_to_re_run(store, monkeypatch) -> None:
    _serve_dimensions(monkeypatch, EMBEDDING_DIM)
    runner.invoke(cli_maintenance.app, ["register-model"])

    result = runner.invoke(cli_maintenance.app, ["register-model"])

    assert result.exit_code == 0
    assert "already registered" in result.output
    assert _registered(store) == [MODEL_NAME]


def test_register_model_rejects_a_different_dimensionality(store, monkeypatch) -> None:
    _serve_dimensions(monkeypatch, EMBEDDING_DIM)
    runner.invoke(cli_maintenance.app, ["register-model"])
    _serve_dimensions(monkeypatch, EMBEDDING_DIM + 1)

    result = runner.invoke(cli_maintenance.app, ["register-model"])

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert MODEL_NAME in result.output


def test_register_model_rejects_a_precision_the_backend_lacks(store, monkeypatch) -> None:
    _serve_dimensions(monkeypatch, EMBEDDING_DIM)

    result = runner.invoke(
        cli_maintenance.app,
        ["register-model", "--storage-precision", VectorPrecision.FLOAT16.value],
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert VectorPrecision.FLOAT16.value in result.output
    assert _registered(store) == []
