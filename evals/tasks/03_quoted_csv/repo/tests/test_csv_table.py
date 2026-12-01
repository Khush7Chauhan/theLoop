from csv_table import column, parse_csv


def test_simple_rows():
    assert parse_csv("a,b\n1,2\n") == [["a", "b"], ["1", "2"]]


def test_skips_blank_lines():
    assert parse_csv("a,b\n\n1,2\n") == [["a", "b"], ["1", "2"]]


def test_column():
    assert column("a,b\n1,2\n", 1) == ["b", "2"]


def test_single_column():
    assert parse_csv("a\nb\n") == [["a"], ["b"]]
