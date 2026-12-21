from bucket import TokenBucket
from store import BucketStore


class Limiter:
    def __init__(self, capacity, refill_rate, clock):
        self.store = BucketStore(capacity, refill_rate, clock)

    def allow(self, key, cost=1):
        bucket = self.store.get(key, TokenBucket)
        return bucket.consume(cost)

    def remaining(self, key):
        bucket = self.store.get(key, TokenBucket)
        return bucket.remaining()
