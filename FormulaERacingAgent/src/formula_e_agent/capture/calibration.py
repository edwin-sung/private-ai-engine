from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from formula_e_agent.clock import now_ns
from formula_e_agent.capture.freshness import (
    MAX_CALIBRATED_LATENCY_MS,
    MIN_CALIBRATION_SAMPLES,
    CaptureLatencyCalibration,
    latency_sample_ms,
)
from formula_e_agent.capture.frame_source import ScreencastObservation
from formula_e_agent.reporting.distribution import describe

MARKER_BGR = (255, 0, 255)
_MARKER_TOLERANCE = 24
_PRESENT_SHARE = 0.95
_ABSENT_SHARE = 0.005

_SHOW_OVERLAY = (
    "(() => { let marker = document.getElementById('formula-e-agent-latency-marker');"
    " if (!marker) { marker = document.createElement('div');"
    " marker.id = 'formula-e-agent-latency-marker';"
    " marker.style.cssText = 'position:fixed;inset:0;z-index:2147483647;"
    "background:#ff00ff;pointer-events:none';"
    " document.documentElement.appendChild(marker); } })()"
)
_HIDE_OVERLAY = (
    "(() => { const marker = document.getElementById('formula-e-agent-latency-marker');"
    " if (marker) { marker.remove(); } })()"
)


class CalibrationError(RuntimeError):
    pass


class CalibrationStimulus(Protocol):
    def show(self, visible: bool) -> int:
        """Change the screen and return the monotonic time taken before asking for the change."""


FramePoll = Callable[[], ScreencastObservation | None]


class PageOverlayStimulus:
    """Toggle a full-page marker that ignores pointer input; it never reads page content."""

    def __init__(
        self, evaluate: Callable[[str], object], *, clock: Callable[[], int] = now_ns
    ) -> None:
        self._evaluate = evaluate
        self._clock = clock

    def show(self, visible: bool) -> int:
        requested_at_ns = self._clock()
        self._evaluate(_SHOW_OVERLAY if visible else _HIDE_OVERLAY)
        return requested_at_ns


def classify_marker(image: object) -> bool | None:
    """True when the marker fills the frame, False when it is absent, None when unclear."""
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.size == 0
    ):
        return None
    difference = np.abs(image.astype(np.int16) - np.array(MARKER_BGR, dtype=np.int16))
    share = float(np.mean(np.all(difference <= _MARKER_TOLERANCE, axis=2)))
    if share >= _PRESENT_SHARE:
        return True
    if share <= _ABSENT_SHARE:
        return False
    return None


@dataclass(frozen=True)
class LatencyMeasurement:
    samples_ms: tuple[float, ...]
    timeouts: int
    rounds: int  # rounds started; a run stops at its first timeout

    def summary(self) -> dict[str, object]:
        figures = describe(self.samples_ms)
        return {
            "rounds": self.rounds,
            "samples": figures["count"],
            "timeouts": self.timeouts,
            "median_ms": figures["median"],
            "p95_ms": figures["p95"],
            "max_ms": figures["max"],
        }


def _is_integer(value: object) -> bool:
    return type(value) is int


def measure_capture_latency(
    stimulus: CalibrationStimulus,
    poll: FramePoll,
    *,
    rounds: int,
    timeout_ns: int,
    clock: Callable[[], int] = now_ns,
    classify: Callable[[object], bool | None] = classify_marker,
    between_rounds: Callable[[], None] | None = None,
) -> LatencyMeasurement:
    """Time how long a known on-screen change takes to reach a received frame.

    Rounds alternate between showing and hiding the marker, so each target state differs from the
    state before it. A frame can only count if it was received after the change was requested and
    shows the target state. The request time is taken before the change, and the polling interval
    is part of the result, so the figure errs towards a longer latency. The run stops at the first
    round whose change is never seen, because the screen state is unknown after that.
    """
    if not _is_integer(rounds) or rounds < 2:
        raise ValueError("A latency measurement needs at least two rounds.")
    if not _is_integer(timeout_ns) or timeout_ns <= 0:
        raise ValueError("The round timeout must be a positive integer number of nanoseconds.")

    samples: list[float] = []
    timeouts = 0
    started = 0
    for index in range(rounds):
        started += 1
        target = index % 2 == 0
        changed_at_ns = stimulus.show(target)
        if not _is_integer(changed_at_ns) or changed_at_ns < 0:
            raise CalibrationError("The stimulus did not report a valid request time.")
        deadline_ns = changed_at_ns + timeout_ns
        observed_at_ns: int | None = None
        while True:
            observation = poll()
            if (
                observation is not None
                and observation.received_at_ns > changed_at_ns
                and classify(observation.image) is target
            ):
                observed_at_ns = observation.received_at_ns
                break
            if clock() >= deadline_ns:
                break
        if observed_at_ns is None:
            timeouts += 1
            break
        samples.append(latency_sample_ms(changed_at_ns, observed_at_ns))
        if between_rounds is not None:
            between_rounds()
    return LatencyMeasurement(samples_ms=tuple(samples), timeouts=timeouts, rounds=started)


def calibrate_from_measurement(
    measurement: LatencyMeasurement,
    *,
    scope: str,
    calibrated_at_ns: int,
    valid_for_ns: int,
    min_samples: int = MIN_CALIBRATION_SAMPLES,
    max_latency_ms: float = MAX_CALIBRATED_LATENCY_MS,
) -> CaptureLatencyCalibration:
    """Any round that never showed the change makes the calibration unverified."""
    calibration = CaptureLatencyCalibration.from_samples(
        measurement.samples_ms,
        scope=scope,
        calibrated_at_ns=calibrated_at_ns,
        valid_for_ns=valid_for_ns,
        min_samples=min_samples,
        max_latency_ms=max_latency_ms,
    )
    if measurement.timeouts:
        return replace(calibration, verified=False)
    return calibration
