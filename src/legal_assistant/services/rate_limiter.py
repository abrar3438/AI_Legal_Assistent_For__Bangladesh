"""Simple token-bucket rate limiter for production robustness."""

import logging
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class _Bucket:
    tokens: float
    last_refill: float


class RateLimiter:
    """Per-client token-bucket rate limiter."""

    def __init__(self, rate: int = 10, per_seconds: float = 60.0):
        self.rate = rate
        self.per_seconds = per_seconds
        self._buckets: dict[str, _Bucket] = {}

    def allow(self, key: str, now: float | None = None) -> bool:
        now = now if now is not None else time.time()
        if key not in self._buckets:
            self._buckets[key] = _Bucket(tokens=self.rate, last_refill=now)
        bucket = self._buckets[key]
        elapsed = now - bucket.last_refill
        bucket.tokens = min(self.rate, bucket.tokens + elapsed * (self.rate / self.per_seconds))
        bucket.last_refill = now
        if bucket.tokens >= 1:
            bucket.tokens -= 1
            return True
        logger.warning(f"Rate limit exceeded for {key}")
        return False
