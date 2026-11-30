from __future__ import annotations

import math
import statistics
from collections.abc import Iterable


def describe(values: Iterable[float]) -> dict[str, float | int | None]:
    """Count, median, nearest-rank 95th percentile and maximum; the figures are None when empty."""
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "median": None, "p95": None, "max": None}
    return {
        "count": len(ordered),
        "median": statistics.median(ordered),
        "p95": ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)],
        "max": ordered[-1],
    }
