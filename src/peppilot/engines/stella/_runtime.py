"""Monotonic execution deadline guard for retrieval tools.

Keeps the fail-closed semantics of BioMA's runtime deadline: an active
deadline bounds retry loops instead of allowing unbounded waits.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import math
import time

DEFAULT_EXECUTION_SECONDS = 3600.0


class ExecutionTimeout(TimeoutError):
    pass


_limit = ContextVar("peppilot_deadline", default=None)


def remaining():
    limit = _limit.get()
    return None if limit is None else max(0.0, limit - time.monotonic())


def check():
    left = remaining()
    if left is not None and left <= 0:
        raise ExecutionTimeout("Task monotonic deadline exceeded")


@contextmanager
def deadline(seconds):
    if not math.isfinite(seconds):
        raise ValueError("deadline must be finite")
    old = _limit.get()
    limit = time.monotonic() + seconds
    token = _limit.set(min(old, limit) if old is not None else limit)
    try:
        yield
    finally:
        _limit.reset(token)
