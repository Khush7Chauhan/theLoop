from models import Task
from queue import PriorityTaskQueue
from scheduler import RetryScheduler


def test_fifo_queue():
    queue = PriorityTaskQueue()
    queue.push(Task("first", priority=1, run_at=2))
    queue.push(Task("second", priority=1, run_at=2))
    assert queue.pop().name == "first"


def test_retry_increases_attempt():
    scheduler = RetryScheduler(lambda: 10)
    task = scheduler.schedule(Task("job"))
    task = scheduler.run_next()
    retried = scheduler.retry(task)
    assert retried.attempts == 1
    assert scheduler.tasks["job"].attempts == 1
