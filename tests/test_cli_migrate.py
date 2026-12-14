"""``omop-emb migrate`` commands."""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from oa_configurator.migrations import head_revision, history
from typer.testing import CliRunner

from omop_emb import migrate
from omop_emb.backends import open_vector_store_reader, open_vector_store_writer
from omop_emb.cli import cli_app, cli_migrate
from omop_emb.utils.errors import LegacyRegistryError

from .conftest import MODEL_NAME

runner = CliRunner()


@pytest.fixture
def use_store(monkeypatch, cdm_extras):
    def use(resolved) -> None:
        monkeypatch.setattr(cli_migrate, "resolve_omop_vector_store", lambda: resolved)
        monkeypatch.setattr(
            cli_migrate, "open_cdm_sessions", cdm_extras[migrate.CDM_SESSIONS_EXTRA]
        )

    return use


def _run(*args: str):
    return runner.invoke(cli_migrate.app, list(args))


def test_history_lists_every_revision() -> None:
    result = _run("history")

    assert result.exit_code == 0
    assert all(revision.revision in result.output for revision in history(migrate.SPEC))


def test_status_reports_a_current_store(resolved_store, use_store) -> None:
    use_store(resolved_store)
    open_vector_store_writer(resolved_store).close()

    result = _run("status")

    assert result.exit_code == 0
    assert head_revision(migrate.SPEC) in result.output


def test_status_needs_no_upgrade_for_a_store_nothing_was_created_in(
    resolved_store, use_store
) -> None:
    use_store(resolved_store)

    result = _run("status")

    assert result.exit_code == 0
    assert "is new" in result.output


def test_status_exits_1_and_lists_the_pending_revisions_of_an_old_store(
    pre_version_store, use_store
) -> None:
    use_store(pre_version_store)

    result = _run("status")

    assert result.exit_code == 1
    assert "Recorded revision: none" in result.output
    assert "migrate upgrade" in result.output


def test_upgrade_dry_run_changes_nothing(pre_version_store, use_store) -> None:
    use_store(pre_version_store)

    result = _run("upgrade", "--dry-run")

    assert result.exit_code == 0
    assert "Would apply" in result.output
    assert _run("status").exit_code == 1


def test_upgrade_makes_the_store_openable(pre_version_store, use_store) -> None:
    use_store(pre_version_store)

    result = _run("upgrade")

    assert result.exit_code == 0
    assert _run("status").exit_code == 0
    with open_vector_store_reader(pre_version_store) as reader:
        assert reader.get_registered_model(model_name=MODEL_NAME) is not None
    assert "Nothing to upgrade" in _run("upgrade").output


def test_stamp_records_the_revision(pre_version_store, use_store) -> None:
    use_store(pre_version_store)

    result = _run("stamp", head_revision(migrate.SPEC), "--yes")

    assert result.exit_code == 0
    assert _run("status").exit_code == 0


def test_faiss_cache_lists_then_deletes_the_legacy_files(tmp_path) -> None:
    legacy = tmp_path / "model" / "metadata.npz"
    legacy.parent.mkdir()
    legacy.write_bytes(b"")
    kept = tmp_path / "model" / "flat_cosine.faiss"
    kept.write_bytes(b"")

    listed = _run("faiss-cache", "--cache-dir", str(tmp_path))
    assert legacy.exists()
    assert "--apply" in listed.output

    _run("faiss-cache", "--cache-dir", str(tmp_path), "--apply")
    assert not legacy.exists()
    assert kept.exists()
    assert "No legacy" in _run("faiss-cache", "--cache-dir", str(tmp_path)).output


def test_faiss_cache_without_legacy_files(tmp_path) -> None:
    result = _run("faiss-cache", "--cache-dir", str(tmp_path))

    assert result.exit_code == 0
    assert "No legacy" in result.output


@pytest.mark.parametrize("command", ["status", "upgrade"])
def test_a_registry_without_per_store_scoping_names_the_script_that_upgrades_it(
    command, tmp_path, resolved_store, use_store
) -> None:
    use_store(resolved_store)
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'store.db'}")
    with engine.begin() as connection:
        connection.execute(
            sa.text(
                "CREATE TABLE model_registry (model_name VARCHAR PRIMARY KEY, "
                "storage_identifier VARCHAR NOT NULL, dimensions INTEGER NOT NULL)"
            )
        )
    engine.dispose()

    result = runner.invoke(cli_app.app, ["migrate", command])

    assert result.exit_code == 1
    assert not isinstance(result.exception, LegacyRegistryError)
    assert "to_v2.py" in result.output
