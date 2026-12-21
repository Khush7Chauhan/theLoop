def parse_csv(text):
    """Parse CSV text into a list of rows, skipping blank lines."""
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        rows.append(line.split(","))
    return rows


def column(text, index):
    """Return one column from parsed CSV text."""
    return [row[index] for row in parse_csv(text)]
