"""Small in-memory sliding-window limiter (the app runs as a single process)."""

import time
from collections import defaultdict, deque

from fastapi import HTTPException

_hits: dict[str, deque[float]] = defaultdict(deque)


def check_rate(key: str, limit: int, window_seconds: float = 60) -> None:
    """Record a hit for `key`, raising 429 when it exceeds `limit` per window."""
    now = time.monotonic()
    if len(_hits) > 10_000:  # bound memory: drop keys with nothing recent
        for stale in [k for k, v in _hits.items() if not v or now - v[-1] > window_seconds]:
            del _hits[stale]
    hits = _hits[key]
    while hits and now - hits[0] > window_seconds:
        hits.popleft()
    if len(hits) >= limit:
        raise HTTPException(429, "Too many requests, try again in a minute")
    hits.append(now)
