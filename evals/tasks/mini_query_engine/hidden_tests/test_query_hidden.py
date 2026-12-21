from executor import execute_query
from parser import parse_query


ROWS = [
    {"id": 1, "score": 20, "rank": "b"},
    {"id": 2, "score": 10, "rank": "d"},
    {"id": 3, "score": 40, "rank": None},
    {"id": 4, "score": 30, "rank": "a"},
]


def test_limit_is_applied_after_order_by():
    result = execute_query(
        "SELECT id FROM rows ORDER BY score DESC LIMIT 2 OFFSET 1",
        ROWS,
    )
    assert result == [{"id": 4}, {"id": 1}]


def test_nulls_sort_last_ascending():
    result = execute_query(
        "SELECT id FROM rows ORDER BY rank ASC",
        ROWS,
    )
    assert [row["id"] for row in result] == [4, 1, 2, 3]


def test_nulls_sort_first_descending():
    result = execute_query(
        "SELECT id FROM rows ORDER BY rank DESC",
        ROWS,
    )
    assert [row["id"] for row in result] == [3, 2, 1, 4]


def test_offset_only_is_after_sort():
    result = execute_query(
        "SELECT id FROM rows ORDER BY score ASC OFFSET 2",
        ROWS,
    )
    assert result == [{"id": 4}, {"id": 3}]


def test_parser_preserves_limit_and_offset():
    plan = parse_query(
        "SELECT * FROM rows WHERE score = 20 ORDER BY rank DESC LIMIT 3 OFFSET 1"
    )
    assert plan.limit == 3
    assert plan.offset == 1
    assert plan.descending is True
