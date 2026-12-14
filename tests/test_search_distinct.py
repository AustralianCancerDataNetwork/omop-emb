from __future__ import annotations

import numpy as np
import pytest

from omop_emb.backends.base_backend import search_distinct, search_nearest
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


def test_an_excluded_match_is_removed_before_collapsing():
    """Query 1 is the standard member of its group, so its name stays once through the twin."""
    rows = [[match(1, 1.0, standard=True), match(2, 1.0), match(3, 0.9), match(4, 0.8)]]

    assert ids(search_distinct(fixed_search(rows, []), queries(1), 3, exclude_ids=[1])) == [[2, 3, 4]]
    assert ids(search_distinct(fixed_search(rows, []), queries(1), 3)) == [[1, 3, 4]]


def test_exclusion_does_not_end_the_search_early():
    rows = [[match(1, 1.0)] + [match(i, 1.0 - i / 100) for i in range(2, 20)]]
    calls: list[tuple[int, int]] = []

    result = search_distinct(fixed_search(rows, calls), queries(1), 3, exclude_ids=[1])

    assert ids(result) == [[2, 3, 4]]


def test_nearest_without_distinct_fetches_one_extra_to_replace_the_excluded_match():
    rows = [[match(1, 1.0), match(2, 0.9), match(3, 0.8)]]
    calls: list[tuple[int, int]] = []

    result = search_nearest(fixed_search(rows, calls), queries(1), 2, exclude_ids=[1])

    assert ids(result) == [[2, 3]]
    assert calls == [(1, 3)]


def test_nearest_needs_one_excluded_id_per_query():
    with pytest.raises(ValueError, match="one concept ID per query"):
        search_nearest(fixed_search([[], []], []), queries(2), 1, exclude_ids=[1])
