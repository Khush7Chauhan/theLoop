from executor import execute_query


ROWS = [
    {"name": "beta", "score": 20},
    {"name": "alpha", "score": 30},
    {"name": "gamma", "score": 10},
]


def test_filter_and_projection():
    assert execute_query(
        "SELECT name FROM rows WHERE score = 20",
        ROWS,
    ) == [{"name": "beta"}]


def test_order_limit():
    assert execute_query(
        "SELECT name FROM rows ORDER BY score DESC LIMIT 2",
        ROWS,
    ) == [{"name": "alpha"}, {"name": "beta"}]
