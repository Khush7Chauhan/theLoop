import heapq


class PriorityTaskQueue:
    def __init__(self):
        self._heap = []

    def push(self, task):
        heapq.heappush(
            self._heap,
            (task.priority, task.run_at, task),
        )

    def pop(self):
        if not self._heap:
            return None
        return heapq.heappop(self._heap)[2]

    def __len__(self):
        return len(self._heap)
