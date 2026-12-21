# Mini query engine

This project executes a small subset of SQL over a list of dictionaries.

The public tests cover filtering, projection, and ordinary sorting. Fix:

- `LIMIT` and `OFFSET` must be applied after `ORDER BY`, so the selected rows
  are the ordered top-K rows rather than rows taken before sorting.
- Sorting must never raise `TypeError` when a column contains `None`. In ascending
  order, `None` values sort after non-NULL values. In descending order, `None`
  values sort before non-NULL values. This matches SQL-style NULL placement.

Keep `parse_query`, `build_plan`, `execute_plan`, and `execute_query` available.
Queries use `SELECT ... FROM table [WHERE col = value] [ORDER BY col [ASC|DESC]]
[OFFSET n] [LIMIT n]`. Rows are dictionaries.
