from copy import copy


class BucketStore:
    def __init__(self, capacity, refill_rate, clock):
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.clock = clock
        self._buckets = {}

    def get(self, key, bucket_class):
        if key not in self._buckets:
            config = {
                "capacity": copy(self.capacity),
                "refill_rate": copy(self.refill_rate),
                "clock": self.clock,
            }
            self._buckets[key] = bucket_class(
                config["capacity"],
                config["refill_rate"],
                config["clock"],
            )
        return self._buckets[key]
