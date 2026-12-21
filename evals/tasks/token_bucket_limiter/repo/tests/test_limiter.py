from clock import FakeClock
from limiter import Limiter


def test_allow_and_remaining():
    clock = FakeClock()
    limiter = Limiter(2, 1, clock)
    assert limiter.allow("a")
    assert limiter.allow("a")
    assert not limiter.allow("a")
    assert limiter.remaining("a") == 0


def test_refill():
    clock = FakeClock()
    limiter = Limiter(2, 1, clock)
    limiter.allow("a")
    clock.advance(1)
    assert limiter.allow("a")
