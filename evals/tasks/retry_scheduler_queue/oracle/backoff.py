def backoff_delay(attempt, base=1.0, factor=2.0):
    if attempt < 0:
        raise ValueError("attempt must be non-negative")
    return base * (factor ** attempt)
