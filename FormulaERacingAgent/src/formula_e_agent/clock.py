"""The one clock for frame ages, watchdogs and stall windows.

On Windows, ``time.monotonic_ns`` is a tick counter with roughly 15.6 ms steps, which hides small
latencies and lets a frame look no newer than the request that caused it. ``time.perf_counter_ns``
is monotonic and far finer, so every age comparison in this package uses it through ``now_ns``.
"""
from __future__ import annotations

import time


def now_ns() -> int:
    return time.perf_counter_ns()
