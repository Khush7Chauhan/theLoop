def paginate(items, page, per_page):
    """Return one page of ``items`` using a 1-based page number."""
    if not isinstance(page, int) or isinstance(page, bool) or page < 1:
        raise ValueError("page must be an integer >= 1")
    if not isinstance(per_page, int) or isinstance(per_page, bool) or per_page < 1:
        raise ValueError("per_page must be an integer >= 1")

    start = (page - 1) * per_page
    end = start + per_page
    return list(items[start:end])


def total_pages(item_count, per_page):
    """Return how many pages are needed for ``item_count`` items."""
    if not isinstance(item_count, int) or isinstance(item_count, bool) or item_count < 0:
        raise ValueError("item_count must be an integer >= 0")
    if not isinstance(per_page, int) or isinstance(per_page, bool) or per_page < 1:
        raise ValueError("per_page must be an integer >= 1")

    if item_count == 0:
        return 0
    return (item_count + per_page - 1) // per_page
