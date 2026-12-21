# Token bucket limiter

This project implements a deterministic per-tenant token bucket limiter.

The public tests cover consumption and simple refill. Fix:

- Refilling must use the full elapsed duration so fractional elapsed time at a
  configured fractional refill rate contributes tokens. The bucket's token
  count must never exceed its capacity.
- Per-tenant state must be independent. Creating or consuming for one key must
  not change the configuration or mutable state of another key.

Keep `FakeClock`, `MonotonicClock`, `TokenBucket`, `BucketStore`, and `Limiter`
available. `allow(key, cost=1)` returns a boolean and `remaining(key)` returns
the current token count. The store owns one bucket per key.
