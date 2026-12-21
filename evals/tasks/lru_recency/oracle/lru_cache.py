from collections import OrderedDict


class LRUCache:
    """A small least-recently-used cache.

    Keys are stored from least recently used (first) to most recently used
    (last). Reading a key refreshes its recency.
    """

    def __init__(self, capacity):
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 1:
            raise ValueError("capacity must be an integer >= 1")
        self.capacity = capacity
        self._data = OrderedDict()

    def get(self, key):
        if key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key, value):
        if key in self._data:
            self._data[key] = value
            self._data.move_to_end(key)
        else:
            self._data[key] = value

        if len(self._data) > self.capacity:
            self._data.popitem(last=False)

    def keys(self):
        """Return keys from least recently used to most recently used."""
        return list(self._data.keys())

    def __len__(self):
        return len(self._data)

    def __contains__(self, key):
        return key in self._data
