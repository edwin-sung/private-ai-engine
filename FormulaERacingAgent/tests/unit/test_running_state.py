from dataclasses import replace

import pytest

from formula_e_agent.perception.game_state import GameScreen
from formula_e_agent.perception.hud import HudObservation
from formula_e_agent.perception.running_state import RunningStateTracker

MS = 1_000_000


def hud(run_time=1.0, **overrides):
    values = dict(charge_percent=80.0, power_kw=10.0, velocity_kmh=50.0, run_time_seconds=run_time,
                  distance_km=1.0)
    values.update(overrides)
    return HudObservation(**values)


def test_one_observation_cannot_establish_a_running_state():
    tracker = RunningStateTracker()

    assert tracker.observe(hud(1.0), observed_at_ns=0).screen is GameScreen.UNKNOWN


def test_running_requires_the_run_time_to_advance_between_observations():
    tracker = RunningStateTracker()
    tracker.observe(hud(1.0), observed_at_ns=0)

    assert tracker.observe(hud(1.1), observed_at_ns=100 * MS).screen is GameScreen.RUNNING


def test_running_persists_between_clock_ticks_but_expires_when_the_time_stalls():
    tracker = RunningStateTracker(stall_ns=500 * MS)
    tracker.observe(hud(1.0), observed_at_ns=0)
    tracker.observe(hud(1.1), observed_at_ns=100 * MS)

    assert tracker.observe(hud(1.1), observed_at_ns=300 * MS).screen is GameScreen.RUNNING
    assert tracker.observe(hud(1.1), observed_at_ns=601 * MS).screen is GameScreen.UNKNOWN
    assert tracker.observe(hud(1.1), observed_at_ns=700 * MS).screen is GameScreen.UNKNOWN


@pytest.mark.parametrize("screen", [GameScreen.PAUSED, GameScreen.RESULT, GameScreen.FINISH])
def test_a_visible_overlay_always_wins_and_clears_the_evidence(screen):
    tracker = RunningStateTracker()
    tracker.observe(hud(1.0), observed_at_ns=0)
    tracker.observe(hud(1.1), observed_at_ns=100 * MS)

    assert tracker.observe(hud(1.2, screen=screen), observed_at_ns=200 * MS).screen is screen
    assert tracker.observe(hud(1.3), observed_at_ns=300 * MS).screen is GameScreen.UNKNOWN


@pytest.mark.parametrize("missing", ["charge_percent", "velocity_kmh", "run_time_seconds"])
def test_a_partial_hud_is_not_running_and_clears_the_evidence(missing):
    tracker = RunningStateTracker()
    tracker.observe(hud(1.0), observed_at_ns=0)
    tracker.observe(hud(1.1), observed_at_ns=100 * MS)

    assert tracker.observe(replace(hud(1.2), **{missing: None}), observed_at_ns=200 * MS).screen is (
        GameScreen.UNKNOWN
    )
    assert tracker.observe(hud(1.3), observed_at_ns=300 * MS).screen is GameScreen.UNKNOWN


def test_run_time_or_distance_going_backwards_restarts_the_evidence():
    tracker = RunningStateTracker()
    tracker.observe(hud(5.0), observed_at_ns=0)
    tracker.observe(hud(5.1), observed_at_ns=100 * MS)

    assert tracker.observe(hud(0.2), observed_at_ns=200 * MS).screen is GameScreen.UNKNOWN
    assert tracker.observe(hud(0.3), observed_at_ns=300 * MS).screen is GameScreen.RUNNING
    assert tracker.observe(hud(0.4, distance_km=0.1), observed_at_ns=400 * MS).screen is (
        GameScreen.UNKNOWN
    )


@pytest.mark.parametrize("second", [0, -1, 1.5, True, None])
def test_non_monotonic_or_invalid_timestamps_fail_closed(second):
    tracker = RunningStateTracker()
    tracker.observe(hud(1.0), observed_at_ns=100 * MS)

    assert tracker.observe(hud(1.1), observed_at_ns=second).screen is GameScreen.UNKNOWN
    assert tracker.observe(hud(1.2), observed_at_ns=200 * MS).screen is GameScreen.UNKNOWN


def test_non_finite_run_time_is_not_progress():
    tracker = RunningStateTracker()
    tracker.observe(hud(1.0), observed_at_ns=0)

    assert tracker.observe(hud(float("nan")), observed_at_ns=100 * MS).screen is GameScreen.UNKNOWN


def test_other_hud_fields_pass_through_unchanged():
    tracker = RunningStateTracker()
    tracker.observe(hud(1.0), observed_at_ns=0)

    result = tracker.observe(hud(1.1, visible_indicators=("DRAFTING",)), observed_at_ns=100 * MS)

    assert result == replace(hud(1.1, visible_indicators=("DRAFTING",)), screen=GameScreen.RUNNING)
