from dataclasses import dataclass


@dataclass
class Task:
    name: str
    priority: int = 0
    run_at: float = 0.0
    attempts: int = 0
    max_attempts: int = 3
    status: str = "pending"
