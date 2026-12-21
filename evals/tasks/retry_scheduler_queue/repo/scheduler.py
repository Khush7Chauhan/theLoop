from backoff import backoff_delay
from models import Task
from queue import PriorityTaskQueue


class RetryScheduler:
    def __init__(self, clock, base=1.0, factor=2.0):
        self.clock = clock
        self.base = base
        self.factor = factor
        self.queue = PriorityTaskQueue()
        self.tasks = {}

    def schedule(self, task):
        self.tasks[task.name] = task
        self.queue.push(task)
        return task

    def run_next(self):
        task = self.queue.pop()
        if task is None:
            return None
        task.status = "running"
        return task

    def retry(self, task, failed=True):
        task.status = "failed"
        if task.attempts >= task.max_attempts:
            task.status = "exhausted"
            return task

        task.attempts += 1
        copy = Task(
            name=task.name,
            priority=task.priority,
            run_at=self.clock() + backoff_delay(
                task.attempts - 1,
                self.base,
                self.factor,
            ),
            attempts=task.attempts,
            max_attempts=task.max_attempts,
        )
        self.queue.push(copy)
        self.tasks[task.name] = copy
        return copy
