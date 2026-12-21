import heapq
from itertools import count


class PriorityTaskQueue:
    def __init__(self):
        self._heap = []
        self._sequence = count()

    def push(self, task):
        heapq.heappush(
            self._heap,
            (task.priority, task.run_at, next(self._sequence), task),
        )

    def pop(self):
        if not self._heap:
            return None
        return heapq.heappop(self._heap)[3]

    def __len__(self):
        return len(self._heap)
