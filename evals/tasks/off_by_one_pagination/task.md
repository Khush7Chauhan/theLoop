# Pagination report

This small project paginates a list of items and reports the number of pages
needed. The public tests cover the first two pages and an exact page boundary.

There is a bug in how the total number of pages is calculated. A report with
five items and two items per page should report three pages, not two, and a
single item with a page size of ten should report one page. Empty input should
report zero pages. Fix the pagination logic while keeping the public tests and
the existing API working.
