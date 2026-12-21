from ast_nodes import Query


def build_plan(query):
    if isinstance(query, str):
        from parser import parse_query
        query = parse_query(query)
    if not isinstance(query, Query):
        raise TypeError("query must be a Query or SQL string")
    return query
