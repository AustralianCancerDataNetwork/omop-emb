from __future__ import annotations

import numpy as np
import pytest

from omop_emb.backends.base_backend import search_distinct
from omop_emb.utils.embedding_utils import NearestConceptMatch

pytestmark = pytest.mark.unit


def match(
    concept_id: int,
    similarity: float,
    *,
    standard: bool = False,
    classification: bool = False,
) -> NearestConceptMatch:
    return NearestConceptMatch(
        concept_id=concept_id,
        similarity=similarity,
        is_standard=standard,
        is_classification=classification,
    )


def fixed_search(rows_by_query: list[list[NearestConceptMatch]], calls: list[tuple[int, int]]):
    """A search over fixed ranked rows that records (queries, limit) per call."""

    def search(batch, limit):
        calls.append((len(batch), limit))
        return [rows_by_query[int(vector[0])][:limit] for vector in batch]

    return search


def queries(count: int) -> np.ndarray:
    return np.arange(count, dtype=np.float32).reshape(count, 1)


def ids(rows) -> list[list[int]]:
    return [[m.concept_id for m in row] for row in rows]


def test_keeps_the_standard_match_of_a_group():
    rows = [[match(1, 1.0), match(2, 1.0, standard=True), match(3, 0.5)]]
    assert ids(search_distinct(fixed_search(rows, []), queries(1), 2)) == [[2, 3]]


def test_keeps_a_classification_match_over_a_non_standard_one():
    rows = [[match(1, 1.0), match(2, 1.0, classification=True)]]
    assert ids(search_distinct(fixed_search(rows, []), queries(1), 1)) == [[2]]


def test_keeps_the_lowest_concept_id_without_a_standard_match():
    rows = [[match(7, 1.0), match(4, 1.0), match(9, 1.0)]]
    assert ids(search_distinct(fixed_search(rows, []), queries(1), 1)) == [[4]]


def test_keeps_the_lowest_concept_id_among_standard_matches():
    rows = [[match(7, 1.0, standard=True), match(4, 1.0, standard=True), match(2, 1.0)]]
    assert ids(search_distinct(fixed_search(rows, []), queries(1), 1)) == [[4]]


def test_fetches_again_when_collapsing_leaves_fewer_than_k():
    rows = [[match(i, 1.0 - (i // 3) / 10) for i in range(30)]]
    calls: list[tuple[int, int]] = []
    result = search_distinct(fixed_search(rows, calls), queries(1), 3)
    assert ids(result) == [[0, 3, 6]]
    assert [limit for _, limit in calls] == [6, 12]


def test_fetches_again_only_for_queries_that_need_it():
    short = [match(i, 1.0 - (i // 3) / 10) for i in range(30)]
    full = [match(i, 1.0 - i / 100) for i in range(30)]
    calls: list[tuple[int, int]] = []
    result = search_distinct(fixed_search([short, full], calls), queries(2), 3)
    assert ids(result) == [[0, 3, 6], [0, 1, 2]]
    assert calls == [(2, 6), (1, 12)]


def test_drops_a_trailing_group_cut_by_the_fetch_limit():
    rows = [[match(1, 1.0), match(2, 0.9), match(3, 0.9, standard=True), match(4, 0.9)]]
    result = search_distinct(fixed_search(rows, []), queries(1), 2, overfetch=2)
    assert ids(result) == [[1, 3]]


def test_keeps_the_last_group_when_the_search_returned_everything():
    rows = [[match(1, 1.0), match(2, 0.9)]]
    assert ids(search_distinct(fixed_search(rows, []), queries(1), 5)) == [[1, 2]]


def test_stops_at_the_maximum_fetch_size():
    rows = [[match(i, 1.0) for i in range(100)]]
    calls: list[tuple[int, int]] = []
    result = search_distinct(fixed_search(rows, calls), queries(1), 3, max_fetch=8)
    assert ids(result) == [[0]]
    assert [limit for _, limit in calls] == [6, 8]
