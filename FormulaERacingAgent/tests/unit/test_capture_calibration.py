import numpy as np
import pytest

from formula_e_agent.capture.calibration import (
    MARKER_BGR,
    CalibrationError,
    PageOverlayStimulus,
    calibrate_from_measurement,
    classify_marker,
    measure_capture_latency,
)
from formula_e_agent.capture.frame_source import ScreencastObservation

MS = 1_000_000
START = 10_000_000_000


def frame(visible: bool, *, received_at_ns: int) -> ScreencastObservation:
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    if visible:
        image[:] = MARKER_BGR
    return ScreencastObservation(image=image, received_at_ns=received_at_ns, swap_timestamp=None)


class SimulatedCapture:
    """A deterministic display and screencast: a change shows up after a chosen latency."""

    def __init__(self, latencies_ms, *, poll_step_ns=MS):
        self.latencies_ms = list(latencies_ms)
        self.now = START
        self.poll_step_ns = poll_step_ns
        self.targets: list[bool] = []
        self._shown = False
        self._pending: tuple[bool, int] | None = None

    def clock(self) -> int:
        return self.now

    def show(self, visible: bool) -> int:
        requested_at = self.now
        self.targets.append(visible)
        self._pending = (visible, requested_at + round(self.latencies_ms.pop(0) * MS))
        return requested_at

    def poll(self):
        self.now += self.poll_step_ns
        if self._pending is not None and self.now >= self._pending[1]:
            self._shown = self._pending[0]
            self._pending = None
        return frame(self._shown, received_at_ns=self.now)


def measure(capture, *, rounds, timeout_ms=100, poll=None, **options):
    return measure_capture_latency(
        capture,
        poll or capture.poll,
        rounds=rounds,
        timeout_ns=timeout_ms * MS,
        clock=capture.clock,
        **options,
    )


def test_rounds_alternate_between_showing_and_hiding_and_record_each_latency():
    capture = SimulatedCapture([10, 20, 30, 40])

    measurement = measure(capture, rounds=4)

    assert capture.targets == [True, False, True, False]
    assert measurement.timeouts == 0
    for sample, expected in zip(measurement.samples_ms, [10, 20, 30, 40]):
        assert expected <= sample <= expected + 1


def test_frames_still_showing_the_old_state_do_not_end_a_round():
    capture = SimulatedCapture([60, 5])

    measurement = measure(capture, rounds=2)

    assert measurement.timeouts == 0
    assert measurement.samples_ms[0] >= 60


def test_a_frame_received_no_later_than_the_change_request_cannot_show_the_change():
    capture = SimulatedCapture([5, 5])
    steps = iter(["none", "stale", 30 * MS, 7 * MS])

    def poll():
        step = next(steps)
        if step == "none":
            return None
        if step == "stale":
            return frame(True, received_at_ns=START)
        capture.now += step
        return frame(capture.targets[-1], received_at_ns=capture.now)

    measurement = measure(capture, rounds=2, poll=poll)

    assert measurement.samples_ms == (30.0, 7.0)


def test_a_round_that_never_shows_the_change_is_a_timeout_and_ends_the_run():
    capture = SimulatedCapture([10, 500, 10])

    measurement = measure(capture, rounds=3, timeout_ms=100)

    assert measurement.timeouts == 1
    assert measurement.rounds == 2
    assert len(measurement.samples_ms) == 1


def test_a_late_frame_is_still_measured_as_a_slow_sample():
    capture = SimulatedCapture([5, 5])

    def poll():
        capture.now += 150 * MS
        return frame(len(capture.targets) % 2 == 1, received_at_ns=capture.now)

    measurement = measure(capture, rounds=2, timeout_ms=100, poll=poll)

    assert measurement.timeouts == 0
    assert measurement.samples_ms == (150.0, 150.0)


def test_frames_that_are_neither_marker_nor_background_are_ignored():
    capture = SimulatedCapture([5, 5])
    steps = iter([0.5, 1.0, 0.5, 0.0])

    def poll():
        capture.now += 5 * MS
        image = np.zeros((20, 30, 3), dtype=np.uint8)
        share = next(steps)
        image[:, : int(30 * share)] = MARKER_BGR
        return ScreencastObservation(image=image, received_at_ns=capture.now, swap_timestamp=None)

    measurement = measure(capture, rounds=2, poll=poll)

    assert measurement.samples_ms == (10.0, 10.0)


def test_between_rounds_hook_runs_after_every_round():
    capture = SimulatedCapture([5, 5, 5])
    calls = []

    measure(capture, rounds=3, between_rounds=lambda: calls.append(capture.now))

    assert len(calls) == 3


@pytest.mark.parametrize("rounds", [0, 1, -2, True, 2.0])
def test_measurement_needs_at_least_one_rise_and_one_fall(rounds):
    capture = SimulatedCapture([5, 5])

    with pytest.raises(ValueError):
        measure(capture, rounds=rounds)


@pytest.mark.parametrize("timeout_ms", [0, -1])
def test_measurement_needs_a_positive_timeout(timeout_ms):
    capture = SimulatedCapture([5, 5])

    with pytest.raises(ValueError):
        measure(capture, rounds=2, timeout_ms=timeout_ms)


@pytest.mark.parametrize("bad", [None, -1, 1.5, True])
def test_a_stimulus_must_report_an_integer_request_time(bad):
    capture = SimulatedCapture([5, 5])
    capture.show = lambda visible: bad

    with pytest.raises(CalibrationError):
        measure(capture, rounds=2)


def test_calibration_is_verified_when_enough_rounds_are_all_fast():
    capture = SimulatedCapture([20] * 30)
    measurement = measure(capture, rounds=30)

    calibration = calibrate_from_measurement(
        measurement, scope="game|1280x720", calibrated_at_ns=START, valid_for_ns=60_000_000_000
    )

    assert calibration.verified
    assert calibration.sample_count == 30
    assert calibration.scope == "game|1280x720"


def test_calibration_is_unverified_after_any_timeout_even_with_enough_fast_samples():
    capture = SimulatedCapture([20] * 30 + [900])
    measurement = measure(capture, rounds=31, timeout_ms=100)

    calibration = calibrate_from_measurement(
        measurement, scope="game", calibrated_at_ns=START, valid_for_ns=60_000_000_000
    )

    assert measurement.timeouts == 1
    assert measurement.samples_ms and len(measurement.samples_ms) >= 30
    assert not calibration.verified


def test_calibration_is_unverified_when_one_sample_is_too_slow():
    capture = SimulatedCapture([20] * 29 + [80])
    measurement = measure(capture, rounds=30, timeout_ms=200)

    calibration = calibrate_from_measurement(
        measurement, scope="game", calibrated_at_ns=START, valid_for_ns=60_000_000_000
    )

    assert measurement.timeouts == 0
    assert not calibration.verified
    assert calibration.max_latency_ms >= 80


def test_calibration_is_unverified_with_too_few_rounds():
    capture = SimulatedCapture([20] * 10)
    measurement = measure(capture, rounds=10)

    calibration = calibrate_from_measurement(
        measurement, scope="game", calibrated_at_ns=START, valid_for_ns=60_000_000_000
    )

    assert not calibration.verified


def test_summary_reports_the_distribution_and_the_timeouts():
    capture = SimulatedCapture([10, 20, 30, 40, 900])
    measurement = measure(capture, rounds=5, timeout_ms=100)

    summary = measurement.summary()

    assert summary["rounds"] == 5
    assert summary["timeouts"] == 1
    assert summary["samples"] == 4
    assert 20 <= summary["median_ms"] <= 31
    assert 40 <= summary["p95_ms"] <= 41
    assert 40 <= summary["max_ms"] <= 41


def test_summary_of_a_run_without_any_sample_has_no_figures():
    capture = SimulatedCapture([900, 900])
    summary = measure(capture, rounds=2, timeout_ms=100).summary()

    assert summary["samples"] == 0
    assert summary["median_ms"] is None
    assert summary["p95_ms"] is None
    assert summary["max_ms"] is None


def test_classifier_recognises_the_marker_the_background_and_anything_in_between():
    marker = np.zeros((20, 30, 3), dtype=np.uint8)
    marker[:] = MARKER_BGR
    background = np.full((20, 30, 3), 40, dtype=np.uint8)
    half = background.copy()
    half[:, :15] = MARKER_BGR

    assert classify_marker(marker) is True
    assert classify_marker(background) is False
    assert classify_marker(half) is None


@pytest.mark.parametrize("image", [
    np.zeros((0, 0, 3), dtype=np.uint8),
    np.zeros((10, 10), dtype=np.uint8),
    np.zeros((10, 10, 4), dtype=np.uint8),
    "not an image",
])
def test_classifier_does_not_guess_for_unusable_images(image):
    assert classify_marker(image) is None


def test_overlay_stimulus_reports_the_time_before_the_page_was_asked_to_change():
    events = []

    def clock():
        events.append("clock")
        return 123

    stimulus = PageOverlayStimulus(lambda script: events.append("evaluate"), clock=clock)

    assert stimulus.show(True) == 123
    assert events == ["clock", "evaluate"]


def test_overlay_does_not_intercept_pointer_input_and_hiding_removes_it():
    scripts = []
    stimulus = PageOverlayStimulus(scripts.append, clock=lambda: 1)

    stimulus.show(True)
    stimulus.show(False)

    assert "pointer-events:none" in scripts[0]
    assert "remove()" in scripts[1]
    assert "pointer-events" not in scripts[1]
