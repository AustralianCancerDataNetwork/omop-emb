from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import overload

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sqlalchemy import func
from sqlalchemy.sql.elements import ColumnElement

from omop_emb.config import (
    MetricType,
)

logger = logging.getLogger(__name__)


EmbeddingArray = NDArray[np.float32]
"""Float32 array of shape ``(N, D)``: one row per vector, ``D`` the embedding dimensionality."""


def as_embedding_array(embeddings: ArrayLike, dimensions: int | None = None) -> EmbeddingArray:
    """Return embeddings as a finite float32 array of shape ``(N, D)``.

    Parameters
    ----------
    embeddings : array-like
        One vector per row. Other dtypes are converted to float32.
    dimensions : int, optional
        Expected ``D``. Not checked when omitted.

    Returns
    -------
    EmbeddingArray
        The input itself when it already is a float32 array.

    Raises
    ------
    ValueError
        If the array is not 2-D, its column count differs from ``dimensions``,
        or it contains NaN or infinite values.
    """
    with np.errstate(over="ignore"):  # an overflowing value becomes infinity and is rejected below
        array = np.asarray(embeddings, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2-D array of shape (N, D), got shape {array.shape}.")
    if dimensions is not None and array.shape[1] != dimensions:
        raise ValueError(
            f"Embedding dimensionality ({array.shape[1]}) does not match "
            f"model configuration ({dimensions})."
        )
    if not np.isfinite(array).all():
        raise ValueError("Embeddings contain NaN or infinite values.")
    return array


@dataclass(frozen=True)
class NearestConceptMatch:
    """Single nearest-neighbour result as returned to callers.

    ``concept_id`` and ``similarity`` are always populated by the backend.
    ``domain_id``, ``vocabulary_id``, ``is_standard``, ``is_active`` and
    ``is_classification`` are
    also populated by the backend directly from the embedding table's filter
    columns (see :class:`~omop_emb.backends.embedding_table.ConceptEmbeddingMixin`),
    so they are available regardless of whether a CDM engine is configured.
    ``concept_name`` is the only field enriched by the interface layer from
    the OMOP CDM, and only when a ``cdm_session_factory`` is provided.

    Attributes
    ----------
    concept_id : int
        OMOP concept ID of the matched concept.
    similarity : float
        Similarity score in ``[0.0, 1.0]``. Higher is more similar.
    concept_name : str, optional
        Human-readable concept name. ``None`` when no CDM engine is provided.
    domain_id : str, optional
        OMOP domain (e.g. ``'Condition'``, ``'Drug'``), taken from the
        embedding table. ``None`` only if the backend could not resolve it.
    vocabulary_id : str, optional
        Source vocabulary (e.g. ``'SNOMED'``, ``'RxNorm'``), taken from the
        embedding table. ``None`` only if the backend could not resolve it.
    is_standard : bool, optional
        ``True`` if ``standard_concept`` is ``'S'``, taken from
        the embedding table. ``None`` only if the backend could not resolve
        it.
    is_active : bool, optional
        ``True`` if ``invalid_reason`` is not ``'D'`` or ``'U'``, taken from
        the embedding table. ``None`` only if the backend could not resolve
        it.
    is_classification : bool, optional
        ``True`` if ``standard_concept`` is ``'C'``, taken from the embedding
        table. ``None`` only if the backend could not resolve it.
    """

    concept_id: int
    similarity: float
    concept_name: str | None = None
    domain_id: str | None = None
    vocabulary_id: str | None = None
    is_standard: bool | None = None
    is_active: bool | None = None
    is_classification: bool | None = None

    def to_dict(self) -> dict:
        """Convert to a dictionary for serialization."""
        return asdict(self)


@overload
def get_similarity_from_distance(
    distance_col: float,
    metric: MetricType,
) -> float: ...


@overload
def get_similarity_from_distance(
    distance_col: ColumnElement,
    metric: MetricType,
) -> ColumnElement: ...


def get_similarity_from_distance(
    distance_col: float | ColumnElement,
    metric: MetricType,
) -> float | ColumnElement:
    """Convert a raw distance value to a similarity score in ``[0.0, 1.0]``.

    Parameters
    ----------
    distance_col : float | ColumnElement
        Raw distance value or SQLAlchemy column expression.
    metric : MetricType
        Distance metric that produced ``distance_col``.

    Returns
    -------
    float | ColumnElement
        Similarity in ``[0.0, 1.0]``. When ``distance_col`` is a
        ``ColumnElement`` the result is also a column expression with
        ``LEAST``/``GREATEST`` clamping applied.

    Notes
    -----
    Conversion formulas:

    * ``COSINE``: distance in ``[0, 2]``, so ``similarity = 1 - dist/2``.
    * ``L2``: ``similarity = 1 / (1 + dist)``.
    * ``L1``: ``similarity = 1 / (1 + dist)``.
    * ``JACCARD``: ``similarity = 1 - dist``.
    * ``HAMMING``: not implemented.
    """
    if metric == MetricType.COSINE:
        similarity = 1.0 - (distance_col / 2.0)
    elif metric == MetricType.L2 or metric == MetricType.L1:
        similarity = 1.0 / (1.0 + distance_col)
    elif metric == MetricType.HAMMING:
        raise ValueError(
            "HAMMING distance has no similarity conversion formula for 'vector' columns. "
            "It requires a 'bit' column type which is not currently supported."
        )
    elif metric == MetricType.JACCARD:
        similarity = 1.0 - distance_col
    else:
        raise ValueError(f"Unsupported metric type: {metric.value}")

    if isinstance(similarity, ColumnElement):
        return func.least(func.greatest(similarity, 0.0), 1.0)
    else:
        return min(1.0, max(0.0, similarity))
