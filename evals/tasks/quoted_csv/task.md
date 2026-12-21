# Quoted CSV parsing

`csv_table.py` parses small comma-separated tables into rows and can return a
single column. The public tests only use unquoted fields, so they pass even
though the parser splits every line on commas.

Real CSV allows quoted fields. A quoted field may contain commas, doubled
quotes (`""`) that represent one literal quote, and even line breaks. The
parser must handle those cases while still skipping truly blank lines outside
quoted fields.

Fix `parse_csv` (and keep `column` working) without changing the public API.
