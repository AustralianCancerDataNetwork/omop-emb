from __future__ import annotations

from oa_configurator.migrations import SchemaRevisionError


class EmbeddingBackendError(RuntimeError):
    """Base class for embedding backend selection and initialization errors."""


class UnknownEmbeddingBackendError(EmbeddingBackendError, ValueError):
    """An unrecognized backend name."""


class UnsupportedIndexConfigError(EmbeddingBackendError, ValueError):
    """A backend was asked for an index type, or an index and metric pairing, it does not support."""


class EmbeddingBackendDependencyError(EmbeddingBackendError, ImportError):
    """A backend was requested without its optional dependencies installed."""


class EmbeddingBackendConfigurationError(EmbeddingBackendError):
    """A backend was selected for a database it cannot run on."""


class MisplacedRegistryError(EmbeddingBackendError):
    """A model registry table exists outside the registry schema, where it would be ignored."""


class LegacyRegistryError(EmbeddingBackendError):
    """A model registry predating per-store row scoping was found.

    Raised on both reader and writer paths instead of migrating in place:
    upgrading the layout is the standalone migration script's job, so no
    reader ever runs DDL and concurrent first-opens cannot race each other.
    """


class StoreVersionError(EmbeddingBackendError, SchemaRevisionError):
    """The store's schema revision does not match the installed omop-emb.

    Raised on reader and writer paths instead of migrating on open. Changing
    the schema is the explicit ``omop-emb migrate upgrade`` step, so no reader
    runs DDL and concurrent first opens cannot race each other.

    Parameters
    ----------
    message : str
    current : str or None
        Revision the store records. ``None`` for a store created before
        revisions were recorded.
    expected : str
        Revision the installed omop-emb expects.
    """

    def __init__(self, message: str, *, current: str | None, expected: str):
        SchemaRevisionError.__init__(self, message, current=current, expected=expected)


class ModelRegistrationConflictError(Exception):
    def __init__(self, message: str, conflict_field: str):
        super().__init__(message)
        self.conflict_field = conflict_field


class MissingStorageTableError(EmbeddingBackendError):
    """A model is registered but its physical storage table does not exist.

    Signals a divergence between the registry and the physical store that needs
    manual investigation. The store never silently recreates a table it did not
    just create itself via register_model.
    """


class ReadOnlyStoreError(EmbeddingBackendError):
    """A write was attempted on a store opened with open_vector_store_reader()."""
