from csv_table import column, parse_csv


def test_quoted_field_with_comma():
    text = 'name,note\n"Doe, Jane",hello\n'
    assert parse_csv(text) == [["name", "note"], ["Doe, Jane", "hello"]]


def test_quoted_field_with_escaped_quote():
    text = 'quote\n"She said ""hi"""\n'
    assert parse_csv(text) == [["quote"], ['She said "hi"']]


def test_quoted_multiline_field():
    text = 'id,note\n1,"line one\nline two"\n'
    assert parse_csv(text) == [["id", "note"], ["1", "line one\nline two"]]


def test_column_with_quoted_comma():
    text = 'name,score\n"Doe, Jane",10\n'
    assert column(text, 1) == ["score", "10"]
    assert column(text, 0) == ["name", "Doe, Jane"]


def test_blank_lines_inside_quotes_preserved():
    text = 'id,note\n1,"a\n\nb"\n'
    assert parse_csv(text)[1] == ["1", "a\n\nb"]
