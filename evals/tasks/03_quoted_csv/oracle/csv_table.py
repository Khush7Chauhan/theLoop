import csv
import io


def parse_csv(text):
    """Parse CSV text into a list of rows, skipping blank lines."""
    reader = csv.reader(io.StringIO(text))
    return [row for row in reader if row]


def column(text, index):
    """Return one column from parsed CSV text."""
    return [row[index] for row in parse_csv(text)]
