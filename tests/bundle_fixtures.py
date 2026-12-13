"""Committed HDF5 export bundles, one per schema version and index kind, and what they hold.

Each file was written by ``export_bundle`` of the release that defines its schema version, run
against a stub backend serving the content below: version 1 by omop-emb 2.1.0, version 2 by
3.2.2 and version 3 by the current code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

BUNDLE_DIR = Path(__file__).parent / "data" / "bundles"

MODEL_NAME = "fixture-model:v1"
PROVIDER_TYPE = "ollama"
DIMENSIONS = 4

CONCEPT_IDS = [101, 102, 103, 104, 105]
DOMAIN_IDS = ["Condition", "Condition", "Drug", "Drug", "Condition"]
VOCABULARY_IDS = ["SNOMED", "SNOMED", "RxNorm", "RxNorm", "SNOMED"]
IS_STANDARD = [True, True, True, False, True]
IS_VALID = [True, True, True, True, False]
IS_CLASSIFICATION = [False, False, False, False, True]
EMBEDDINGS = np.array(
    [
        [3.0, 0.0, 0.0, 0.0],
        [0.0, 5.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [0.5, -2.0, 0.25, 4.0],
        [7.0, 7.0, 0.0, 0.0],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class BundleFixture:
    """One committed bundle.

    Parameters
    ----------
    version : int
        Schema version of the bundle.
    index : str
        ``flat`` or ``hnsw``.
    """

    version: int
    index: str

    @property
    def filename(self) -> str:
        return f"v{self.version}_{self.index}.h5"

    @property
    def path(self) -> Path:
        return BUNDLE_DIR / self.filename

    @property
    def classification_ids(self) -> list[int]:
        """Concept ids the bundle marks as classification concepts."""
        return [i for i, flag in zip(CONCEPT_IDS, IS_CLASSIFICATION) if flag and self.version >= 3]


FIXTURES = tuple(
    BundleFixture(version, index) for version in (1, 2, 3) for index in ("flat", "hnsw")
)
