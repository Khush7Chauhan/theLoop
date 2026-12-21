from functools import cmp_to_key
from planner import build_plan


def _compare_rows(left, right, column, descending):
    left_value = left.get(column)
    right_value = right.get(column)

    if left_value is None and right_value is None:
        return 0
    if left_value is None:
        return 1 if not descending else -1
    if right_value is None:
        return -1 if not descending else 1
    if left_value == right_value:
        return 0
    comparison = -1 if left_value < right_value else 1
    return -comparison if descending else comparison


def execute_plan(plan, rows):
    result = list(rows)

    if plan.where is not None:
        column, value = plan.where
        result = [row for row in result if row.get(column) == value]

    if plan.order_by is not None:
        column = plan.order_by
        result.sort(
            key=cmp_to_key(
                lambda left, right: _compare_rows(
                    left, right, column, plan.descending
                )
            )
        )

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
