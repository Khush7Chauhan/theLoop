# Retry scheduler queue

This project schedules tasks by priority and retry count.

The public tests cover basic scheduling and retry delays. Fix:

- Tasks that have the same priority and `run_at` timestamp must be dequeued in
  insertion (FIFO) order. Priority still takes precedence over `run_at`.
- A failed task retry must update the canonical task object and preserve its
  status, attempt count, and `max_attempts` across scheduling modules. Stale
  copies must not be re-enqueued.

Keep `Task`, `PriorityTaskQueue`, `RetryScheduler`, `backoff_delay`, and
`schedule` available. Lower priority numbers run first.
