from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Listener:
    callback: Callable
    priority: int = 0
