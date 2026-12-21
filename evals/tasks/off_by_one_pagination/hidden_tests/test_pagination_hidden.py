from app import page_report
from pagination import paginate, total_pages


def test_partial_last_page_is_counted():
    assert total_pages(5, 2) == 3


def test_single_item_is_one_page():
    assert total_pages(1, 10) == 1


def test_empty_input_has_zero_pages():
    assert total_pages(0, 10) == 0


def test_last_partial_page_contents():
    assert paginate(list(range(5)), page=3, per_page=2) == [4]


def test_invalid_page_size_is_rejected():
    try:
        total_pages(5, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("per_page 0 should be rejected")


def test_report_uses_ceiling_page_count():
    report = page_report(list(range(5)), page=1, per_page=2)
    assert report["total_pages"] == 3
    assert report["items"] == [0, 1]
