class TokenBucket:
    def __init__(self, capacity, refill_rate, clock, initial_tokens=None):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if refill_rate < 0:
            raise ValueError("refill_rate must be non-negative")
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self.clock = clock
        self.tokens = (
            float(initial_tokens) if initial_tokens is not None
            else float(capacity)
        )
        self.last_refill = float(clock())

    def refill(self):
        now = float(self.clock())
        elapsed = max(0.0, now - self.last_refill)
        if elapsed > 0:
            self.tokens = min(
                self.capacity,
                self.tokens + elapsed * self.refill_rate,
            )
        if now > self.last_refill:
            self.last_refill = now

    def consume(self, cost=1):
        self.refill()
        cost = float(cost)
        if cost < 0:
            raise ValueError("cost must be non-negative")
        if self.tokens < cost:
            return False
        self.tokens -= cost
        return True

    def remaining(self):
        self.refill()
        return self.tokens
