class BucketStore:
    def __init__(self, capacity, refill_rate, clock):
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.clock = clock
        self._shared = None

    def get(self, key, bucket_class):
        if self._shared is None:
            self._shared = bucket_class(
                self.capacity,
                self.refill_rate,
                self.clock,
            )
        return self._shared
