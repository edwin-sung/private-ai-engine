from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Real

from formula_e_agent.capture.frame_source import ScreencastObservation

MIN_CALIBRATION_SAMPLES = 30
MAX_CALIBRATED_LATENCY_MS = 50.0


def _is_ns(value: object) -> bool:
    return type(value) is int and value >= 0


def _is_ms(value: object) -> bool:
    return (
        isinstance(value, Real) and not isinstance(value, bool)
        and math.isfinite(value) and value >= 0
    )


def latency_sample_ms(changed_at_ns: int, observed_at_ns: int) -> float:
    """Latency from a known on-screen change to receipt of the first frame showing it."""
    if not _is_ns(changed_at_ns) or not _is_ns(observed_at_ns) or observed_at_ns <= changed_at_ns:
        raise ValueError("Latency samples need ordered, non-negative integer nanosecond times.")
    return (observed_at_ns - changed_at_ns) / 1_000_000


@dataclass(frozen=True)
class CaptureLatencyCalibration:
    """A worst-case capture latency measured for one window and stream, valid for a limited time.

    The limits are conservative engineering bounds, not figures from the specification.
    """

    scope: str
    calibrated_at_ns: int
    valid_for_ns: int
    sample_count: int
    max_latency_ms: float
    verified: bool

    @classmethod
    def from_samples(
        cls,
        samples_ms: Iterable[float],
        *,
        scope: str,
        calibrated_at_ns: int,
        valid_for_ns: int,
        min_samples: int = MIN_CALIBRATION_SAMPLES,
        max_latency_ms: float = MAX_CALIBRATED_LATENCY_MS,
    ) -> CaptureLatencyCalibration:
        samples = list(samples_ms)
        if not all(_is_ms(sample) for sample in samples):
            raise ValueError("Latency samples must be finite, non-negative numbers.")
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("A calibration scope is required.")
        if not _is_ns(calibrated_at_ns) or not _is_ns(valid_for_ns) or valid_for_ns == 0:
            raise ValueError("Calibration time and validity must be positive integer nanoseconds.")
        worst = float(max(samples)) if samples else math.inf
        return cls(
            scope=scope,
            calibrated_at_ns=calibrated_at_ns,
            valid_for_ns=valid_for_ns,
            sample_count=len(samples),
            max_latency_ms=worst,
            verified=len(samples) >= min_samples and worst <= max_latency_ms,
        )


@dataclass(frozen=True)
class FrameAge:
    age_ms: float | None
    verified: bool


def estimate_frame_age(
    observation: ScreencastObservation,
    *,
    now_ns: int,
    calibration: CaptureLatencyCalibration | None,
    scope: str,
) -> FrameAge:
    """Bound a frame's age as time since receipt plus calibrated capture latency.

    The CDP swap timestamp is deliberately ignored: it is not evidence of age.
    """
    received_at_ns = observation.received_at_ns
    if not _is_ns(now_ns) or not _is_ns(received_at_ns) or now_ns < received_at_ns:
        return FrameAge(None, False)
    if (
        calibration is None
        or not calibration.verified
        or calibration.scope != scope
        or not 0 <= now_ns - calibration.calibrated_at_ns <= calibration.valid_for_ns
    ):
        return FrameAge(None, False)
    return FrameAge((now_ns - received_at_ns) / 1_000_000 + calibration.max_latency_ms, True)
