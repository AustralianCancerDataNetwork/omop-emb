"""Commands that bring a store to the schema revision the installed omop-emb expects."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from oa_configurator.migrations import build_migration_app
from sqlalchemy import Engine

from omop_emb.backends.base_backend import _writer_engine
from omop_emb.config import open_cdm_sessions, resolve_omop_vector_store
from omop_emb.migrate import CDM_SESSIONS_EXTRA, MIGRATE_COMMAND, SPEC
from omop_emb.model_registry.model_registry_orm import store_is_new

_LEGACY_FAISS_METADATA = "metadata.npz"


def _open_engine() -> Engine:
    """Writable engine on the configured store that opens it at any schema revision."""
    store = resolve_omop_vector_store()
    return _writer_engine(store.backend_type, store.database)


app = build_migration_app(
    SPEC,
    open_engine=_open_engine,
    command=MIGRATE_COMMAND,
    is_new=store_is_new,
    extras=lambda: {CDM_SESSIONS_EXTRA: open_cdm_sessions},
    include_new=True,
)


@app.command(
    name="faiss-cache",
    help="Find the unused metadata.npz files that older FAISS caches left behind (dry run unless --apply).",
)
def clean_faiss_cache(
    cache_dir: Annotated[
        Path,
        typer.Option("--cache-dir", help="Root directory of the FAISS cache."),
    ],
    apply: Annotated[
        bool,
        typer.Option("--apply", help="Delete the files. Without it the command only lists them."),
    ] = False,
) -> None:
    """Remove the ``metadata.npz`` files an earlier omop-emb wrote into a FAISS cache.

    Concept filters are now evaluated against the store, so nothing reads these
    files and the cached indexes stay valid.
    """
    stale = sorted(cache_dir.rglob(_LEGACY_FAISS_METADATA))
    if not stale:
        typer.echo("No legacy cache files found.")
        return
    for path in stale:
        typer.echo(f"{'Deleting' if apply else 'Found'} {path}")
        if apply:
            path.unlink()
    if not apply:
        typer.echo(f"{len(stale)} files. Pass --apply to delete them.")
