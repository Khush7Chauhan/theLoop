from dataclasses import dataclass
from typing import Any


@dataclass
class Query:
    columns: list[str]
    table: str
    where: tuple[str, Any] | None = None
    order_by: str | None = None
    descending: bool = False
    offset: int = 0
    limit: int | None = None
