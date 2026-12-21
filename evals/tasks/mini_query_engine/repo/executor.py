from planner import build_plan


def execute_plan(plan, rows):
    result = list(rows)

    if plan.where is not None:
        column, value = plan.where
        result = [row for row in result if row.get(column) == value]

    if plan.order_by is not None:
        column = plan.order_by
        result.sort(key=lambda row: row.get(column), reverse=plan.descending)

    start = plan.offset
    if plan.limit is not None:
        result = result[start:start + plan.limit]
    else:
        result = result[start:]

    if plan.columns != ["*"]:
        result = [
            {column: row.get(column) for column in plan.columns}
            for row in result
        ]
    return result


def execute_query(query, rows):
    return execute_plan(build_plan(query), rows)
