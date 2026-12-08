"""Configuration lookups and index options shared by the CLI command groups."""

from __future__ import annotations

import typer
from oa_configurator import ResolvedModel, Resolver

from omop_emb.backends.index_config import IndexConfig, index_config_from_index_type
from omop_emb.config import IndexType, MetricType, OmopEmbConfig, VectorPrecision


def build_index_config(
    index_type: IndexType,
    *,
    current: IndexConfig | None = None,
    metric_type: MetricType,
    num_neighbors: int | None,
    ef_search: int | None,
    ef_construction: int | None,
    index_precision: VectorPrecision | None,
    partial_domain_indexes: bool | None,
    partial_valid_only: bool | None,
) -> IndexConfig:
    """Build the index configuration the command line options describe.

    Raises
    ------
    typer.BadParameter
        If an option value is invalid or a partial index option is given for an index
        type other than HNSW.
    """
    if index_type != IndexType.HNSW and (partial_domain_indexes or partial_valid_only):
        raise typer.BadParameter("Partial index options apply to HNSW indexes only.")
    try:
        return index_config_from_index_type(
            index_type,
            current=current,
            num_neighbors=num_neighbors,
            ef_search=ef_search,
            ef_construction=ef_construction,
            index_precision=index_precision,
            metric_type=metric_type,
            partial_domain_indexes=partial_domain_indexes,
            partial_valid_only=partial_valid_only,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def get_config() -> OmopEmbConfig:
    """Load the active omop-emb configuration.

    Raises
    ------
    RuntimeError
        If no configuration file exists, with the command that creates one.
    """
    try:
        return OmopEmbConfig.get_config()
    except FileNotFoundError:
        raise RuntimeError(
            "No omop-emb configuration file found. "
            "Run `omop-config configure omop-emb` to set it up."
        )


def resolve_model(model_name: str | None, cfg: OmopEmbConfig) -> ResolvedModel:
    """Resolve a ``[models.*]`` entry, defaulting to ``cfg.embedding_model_name``.

    Parameters
    ----------
    model_name : str, optional
        Name of the ``[models.*]`` entry.
    cfg : OmopEmbConfig
        Active configuration, which supplies the default name.

    Raises
    ------
    RuntimeError
        If the entry or its provider is not configured, with the commands that add them.
    """
    name = model_name or cfg.embedding_model_name
    try:
        return Resolver.from_active_config().resolve_model(name)
    except KeyError as exc:
        raise RuntimeError(
            f"{exc}. Run `omop-config models add {name}` "
            "(and `omop-config providers add <provider-name>` first, if needed) to set it up."
        )
