from bucket import TokenBucket
from clock import FakeClock
from limiter import Limiter
from store import BucketStore


def test_fractional_refill_is_not_dropped():
    clock = FakeClock()
    bucket = TokenBucket(10, 2.5, clock)
    assert bucket.consume(10)
    clock.advance(0.2)
    assert bucket.remaining() == 0.5


def test_refill_never_exceeds_capacity():
    clock = FakeClock()
    bucket = TokenBucket(3, 10, clock)
    bucket.consume(1)
    clock.advance(100)
    assert bucket.remaining() == 3


def test_monotonic_clock_does_not_reverse_refill():
    clock = FakeClock(50)
    bucket = TokenBucket(5, 1, clock)
    bucket.consume(5)
    clock.advance(-10)
    assert bucket.remaining() == 0


def test_tenant_buckets_are_independent():
    clock = FakeClock()
    limiter = Limiter(2, 1, clock)
    assert limiter.allow("a")
    assert limiter.allow("a")
    assert not limiter.allow("a")
    assert limiter.allow("b")
    assert limiter.remaining("a") == 0
    assert limiter.remaining("b") == 1


def test_store_creates_no_shared_bucket_object():
    clock = FakeClock()
    store = BucketStore(2, 1, clock)

    class TestBucket:
        def __init__(self, capacity, refill_rate, clock):
            self.capacity = capacity
            self.refill_rate = refill_rate
            self.clock = clock

    first = store.get("x", TestBucket)
    second = store.get("y", TestBucket)
    assert first is not second
