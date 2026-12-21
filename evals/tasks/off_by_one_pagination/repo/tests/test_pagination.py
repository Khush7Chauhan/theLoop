from pagination import paginate, total_pages


def test_first_page():
    assert paginate(["a", "b", "c", "d"], page=1, per_page=2) == ["a", "b"]


def test_second_page():
    assert paginate(["a", "b", "c", "d"], page=2, per_page=2) == ["c", "d"]


def test_exact_page_boundary():
    assert total_pages(4, 2) == 2


def test_empty_page():
    assert paginate([], page=1, per_page=10) == []


def test_invalid_page():
    try:
        paginate(["a"], page=0, per_page=2)
    except ValueError:
        pass
    else:
        raise AssertionError("page 0 should be rejected")
