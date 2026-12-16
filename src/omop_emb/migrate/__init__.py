"""Schema versions of an embedding store and the revisions that move it between them."""

from __future__ import annotations

from pathlib import Path

from oa_configurator import Bindable, Role
from oa_configurator.migrations import MigrationSpec, ensure_revision

from omop_emb.config import REGISTRY_SCHEMA_KEY
from omop_emb.model_registry.model_registry_orm import store_is_new
from omop_emb.utils.errors import StoreVersionError

MIGRATE_COMMAND = "omop-emb migrate"

SPEC = MigrationSpec(
    name="embedding store",
    versions=Path(__file__).parent / "versions",
    version_table="omop_emb_alembic_version",
    schema_tags=frozenset({REGISTRY_SCHEMA_KEY, Role.PRIMARY}),
)


def check_store_revision(bind: Bindable, *, writable: bool) -> None:
    """Refuse a store whose revision differs from the installed omop-emb's.

    A new store is stamped with the current revision when it is opened for writing.

    Raises
    ------
    StoreVersionError
        If the store is behind, ahead of, or records no revision although it holds data.
    """
    ensure_revision(
        SPEC,
        bind,
        is_new=store_is_new,
        hint=f"Run `{MIGRATE_COMMAND} upgrade`.",
        writable=writable,
        error=StoreVersionError,
    )
