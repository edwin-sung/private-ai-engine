import numpy as np
import pytest

from formula_e_agent.capture.freshness import (
    CaptureLatencyCalibration,
    estimate_frame_age,
    latency_sample_ms,
)
from formula_e_agent.capture.frame_source import ScreencastObservation

MS = 1_000_000


def observation(received_at_ns, swap_timestamp=None):
    return ScreencastObservation(np.zeros((2, 2, 3), np.uint8), received_at_ns, swap_timestamp)


def calibration(samples=None, **overrides):
    values = dict(scope="window-1", calibrated_at_ns=1_000 * MS, valid_for_ns=60_000 * MS)
    values.update(overrides)
    return CaptureLatencyCalibration.from_samples(samples or [20.0] * 30, **values)


def test_latency_sample_is_the_time_from_the_known_change_to_its_receipt():
    assert latency_sample_ms(10 * MS, 35 * MS) == 25.0


@pytest.mark.parametrize("changed,observed", [(5, 5), (6, 5), (-1, 5), (1.5, 5), (True, 5)])
def test_latency_sample_rejects_unordered_or_invalid_times(changed, observed):
    with pytest.raises(ValueError):
        latency_sample_ms(changed, observed)


def test_calibration_uses_the_worst_sample_not_an_average():
    result = calibration([5.0] * 29 + [40.0])

    assert result.verified and result.max_latency_ms == 40.0 and result.sample_count == 30


@pytest.mark.parametrize(
    "samples",
    [[20.0] * 29, [20.0] * 29 + [50.1], [20.0] * 29 + [float("nan")]],
)
def test_too_few_slow_or_invalid_samples_never_verify(samples):
    try:
        result = calibration(samples)
    except ValueError:
        return
    assert not result.verified


@pytest.mark.parametrize("bad", [-1.0, float("inf"), True, "5", None])
def test_invalid_samples_are_rejected(bad):
    with pytest.raises(ValueError):
        calibration([20.0] * 29 + [bad])


def test_frame_age_adds_the_calibrated_latency_to_the_time_since_receipt():
    age = estimate_frame_age(observation(2_000 * MS), now_ns=2_010 * MS, calibration=calibration(),
                             scope="window-1")

    assert age.verified and age.age_ms == pytest.approx(30.0)


def test_swap_timestamp_is_not_used_as_evidence_of_age():
    fresh = estimate_frame_age(observation(2_000 * MS, 1.0), now_ns=2_010 * MS,
                               calibration=calibration(), scope="window-1")
    ahead = estimate_frame_age(observation(2_000 * MS, 9e12), now_ns=2_010 * MS,
                               calibration=calibration(), scope="window-1")

    assert fresh == ahead


@pytest.mark.parametrize(
    "now_ns,scope,cal",
    [
        (2_000 * MS, "other-window", None),
        (2_000 * MS, "window-1", "unverified"),
        (62_000 * MS, "window-1", None),
        (2_000 * MS, "window-1", "missing"),
    ],
)
def test_age_is_unverified_without_a_current_matching_verified_calibration(now_ns, scope, cal):
    if cal == "unverified":
        cal = calibration([20.0] * 5)
    elif cal == "missing":
        cal = None
    else:
        cal = calibration()

    age = estimate_frame_age(observation(1_990 * MS), now_ns=now_ns, calibration=cal, scope=scope)

    assert not age.verified


@pytest.mark.parametrize("now_ns", [1_000 * MS, -1, 5.0, True, None])
def test_unavailable_frame_age_when_the_clock_goes_backwards_or_is_invalid(now_ns):
    age = estimate_frame_age(observation(2_000 * MS), now_ns=now_ns, calibration=calibration(),
                             scope="window-1")

    assert age.age_ms is None and not age.verified
