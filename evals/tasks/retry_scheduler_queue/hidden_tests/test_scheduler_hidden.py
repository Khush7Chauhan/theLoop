from models import Task
from queue import PriorityTaskQueue
from scheduler import RetryScheduler
from backoff import backoff_delay


def test_priority_and_run_at_ties_are_fifo_stable():
    queue = PriorityTaskQueue()
    names = ["first", "second", "third"]
    for name in names:
        queue.push(Task(name, priority=2, run_at=50))

    assert [queue.pop().name for _ in range(3)] == names


def test_priority_precedes_run_at():
    queue = PriorityTaskQueue()
    queue.push(Task("late-high", priority=1, run_at=100))
    queue.push(Task("early-low", priority=5, run_at=1))
    assert queue.pop().name == "late-high"


def test_retry_updates_original_and_max_attempts_do_not_drift():
    now = [10.0]
    scheduler = RetryScheduler(lambda: now[0])
    original = Task("job", attempts=0, max_attempts=2)
    scheduler.schedule(original)
    running = scheduler.run_next()
    retried = scheduler.retry(running)

    assert retried is original
    assert scheduler.tasks["job"] is original
    assert original.attempts == 1
    assert original.status == "pending"

    now[0] = retried.run_at
    retried = scheduler.run_next()
    retried = scheduler.retry(retried)
    assert retried is original
    assert original.attempts == 2

    now[0] = retried.run_at
    retried = scheduler.run_next()
    exhausted = scheduler.retry(retried)
    assert exhausted.status == "exhausted"
    assert scheduler.tasks["job"] is original


def test_backoff_is_deterministic():
    assert [backoff_delay(i, base=0.5, factor=3) for i in range(4)] == [
        0.5, 1.5, 4.5, 13.5
    ]
