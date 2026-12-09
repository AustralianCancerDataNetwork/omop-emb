"""Schema versions of an embedding store and the revisions that move it between them."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from oa_configurator import Bindable, database_config_name_of
from oa_configurator.migrations import (
    HEAD,
    MigrationSpec,
    SchemaRevisionError,
    check_revision,
    stamp,
)

from omop_emb.model_registry.model_registry_orm import (
    resolve_registry_physical_schema,
    store_is_new,
)
from omop_emb.utils.errors import StoreVersionError

MIGRATE_COMMAND = "omop-emb migrate"
VERSION_TABLE_PREFIX = "omop_emb_alembic_version"
_MAX_IDENTIFIER_LENGTH = 63


def version_table_name(database_config_name: str) -> str:
    """Name of the table that records the revision of one store.

    Parameters
    ----------
    database_config_name : str
        The ``[databases.*]`` entry the store belongs to.

    Returns
    -------
    str
        A readable name, shortened with a hash when it would exceed the
        identifier limit.
    """
    slug = re.sub(r"[^a-z0-9_]+", "_", database_config_name.lower()).strip("_")
    name = f"{VERSION_TABLE_PREFIX}_{slug}"
    if len(name) <= _MAX_IDENTIFIER_LENGTH:
        return name
    digest = hashlib.sha1(database_config_name.encode()).hexdigest()[:10]
    return f"{name[: _MAX_IDENTIFIER_LENGTH - len(digest) - 1]}_{digest}"


def _version_table(bind: Bindable) -> str:
    store = database_config_name_of(bind)
    assert store is not None, "the registry engine functions name the engine's store"
    return version_table_name(store)


SPEC = MigrationSpec(
    name="embedding store",
    versions=Path(__file__).parent / "versions",
    version_table=_version_table,
    version_table_schema=resolve_registry_physical_schema,
)


def check_store_revision(bind: Bindable, *, writable: bool) -> None:
    """Refuse a store whose revision differs from the installed omop-emb's.

    A new store is stamped with the current revision when it is opened for writing.

    Raises
    ------
    StoreVersionError
        If the store is behind, ahead of, or records no revision although it holds data.
    """
    try:
        is_new = check_revision(
            SPEC, bind, is_new=store_is_new, hint=f"Run `{MIGRATE_COMMAND} upgrade`."
        )
    except SchemaRevisionError as exc:
        raise StoreVersionError(str(exc), current=exc.current, expected=exc.expected) from exc
    if is_new and writable:
        stamp(SPEC, bind, HEAD)
