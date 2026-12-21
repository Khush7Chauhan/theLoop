import ast
from ast_nodes import Query


def _parse_value(text):
    if text.lower() == "null":
        return None
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    if text.startswith(("'", '"')):
        return text[1:-1]
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def parse_query(query):
    tokens = query.strip().split()
    upper = [token.upper() for token in tokens]
    if "SELECT" not in upper or "FROM" not in upper:
        raise ValueError("query must contain SELECT and FROM")

    select_index = upper.index("SELECT")
    from_index = upper.index("FROM", select_index)
    columns = [part.strip() for part in " ".join(tokens[select_index + 1:from_index]).split(",")]

    table = tokens[from_index + 1].rstrip(";")
    where = None
    order_by = None
    descending = False
    offset = 0
    limit = None

    index = from_index + 2
    while index < len(tokens):
        keyword = upper[index]
        if keyword == "WHERE":
            col = tokens[index + 1]
            operator = tokens[index + 2]
            if operator != "=":
                raise ValueError("only equality WHERE is supported")
            where = (col, _parse_value(tokens[index + 3].rstrip(";")))
            index += 4
        elif keyword == "ORDER":
            if upper[index + 1] != "BY":
                raise ValueError("ORDER must be followed by BY")
            order_by = tokens[index + 2].rstrip(";")
            descending = index + 3 < len(tokens) and upper[index + 3] == "DESC"
            index += 4
        elif keyword == "OFFSET":
            offset = int(tokens[index + 1].rstrip(";"))
            index += 2
        elif keyword == "LIMIT":
            limit = int(tokens[index + 1].rstrip(";"))
            index += 2
        else:
            index += 1

    return Query(columns, table, where, order_by, descending, offset, limit)
