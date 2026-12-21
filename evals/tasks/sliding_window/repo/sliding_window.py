class SlidingWindow:
    """Count events that happened within the last ``window_s`` seconds.

    The window is closed at the start: an event at exactly
    ``now - window_s`` still counts. Events are stored oldest first.
    """

    def __init__(self, window_s):
        if not isinstance(window_s, (int, float)) or isinstance(window_s, bool):
            raise ValueError("window_s must be a positive number")
        if window_s <= 0:
            raise ValueError("window_s must be a positive number")
        self.window_s = window_s
        self._events = []

    def add(self, timestamp):
        self._events.append(timestamp)
        self._prune(timestamp)

    def count(self, now):
        self._prune(now)
        return len(self._events)

    def timestamps(self):
        """Return the timestamps still inside the window, oldest first."""
        return list(self._events)

    def _prune(self, now):
        cutoff = now - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.pop(0)
