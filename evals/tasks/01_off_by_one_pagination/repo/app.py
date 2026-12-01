from pagination import paginate, total_pages


def page_report(items, page, per_page):
    """Build a small report for one page of results."""
    items = list(items)
    return {
        "page": page,
        "items": paginate(items, page, per_page),
        "total_pages": total_pages(len(items), per_page),
    }
