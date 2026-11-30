import math

import pytest

from formula_e_agent.capture.freshness import FrameAge
from formula_e_agent.control.run_guard import assess_run_safety
from formula_e_agent.control.safety_context import build_safety_context
from formula_e_agent.perception.game_state import GameScreen
from formula_e_agent.perception.hud import HudObservation

RUNNING = HudObservation(
    charge_percent=80.0, velocity_kmh=120.0, run_time_seconds=3.0, screen=GameScreen.RUNNING
)
FRESH = FrameAge(40.0, True)
GATES = dict(
    owner_enabled=True, organiser_permission=True, visible=True,
    native_foreground_verified=True, run_consent_active=True, hits_taken=0,
)


def build(hud=RUNNING, age=FRESH, **overrides):
    return build_safety_context(hud, age, **{**GATES, **overrides})


def test_every_verified_fact_together_yields_an_allowing_context():
    context = build()

    assert (context.screen, context.frame_age_ms, context.capture_freshness_verified) == (
        GameScreen.RUNNING, 40.0, True
    )
    assert assess_run_safety(context).allowed


@pytest.mark.parametrize("gate", list(GATES))
def test_each_caller_supplied_gate_missing_denies(gate):
    value = None if gate == "hits_taken" else False

    assert not assess_run_safety(build(**{gate: value})).allowed


@pytest.mark.parametrize("value", [1, "yes", None, 0.0])
def test_gates_must_be_exactly_true(value):
    for gate in ("owner_enabled", "organiser_permission", "visible",
                 "native_foreground_verified", "run_consent_active"):
        assert not getattr(build(**{gate: value}), gate)


@pytest.mark.parametrize(
    "age",
    [
        FrameAge(None, False),
        FrameAge(10.0, False),
        FrameAge(None, True),
        FrameAge(-1.0, True),
        FrameAge(math.nan, True),
        FrameAge(math.inf, True),
        FrameAge(True, True),
        FrameAge("5", True),
        None,
    ],
)
def test_unverified_or_invalid_frame_age_denies_and_hides_the_age(age):
    context = build(age=age)

    assert not context.capture_freshness_verified
    assert context.frame_age_ms is None
    assert not assess_run_safety(context).allowed


def test_a_stale_verified_age_is_kept_but_denied_by_the_guard():
    context = build(age=FrameAge(150.0, True))

    assert context.frame_age_ms == 150.0
    assert not assess_run_safety(context).allowed


@pytest.mark.parametrize("screen", [GameScreen.UNKNOWN, GameScreen.RESULT, GameScreen.PAUSED])
def test_a_screen_that_is_not_running_denies(screen):
    assert not assess_run_safety(build(hud=HudObservation(screen=screen))).allowed


def test_a_missing_hud_denies_as_unknown():
    context = build(hud=None)

    assert context.screen is GameScreen.UNKNOWN
    assert not assess_run_safety(context).allowed


@pytest.mark.parametrize("hits", [None, True, 1, -1, 0.0, "0"])
def test_hit_count_must_be_an_observed_zero(hits):
    context = build(hits_taken=hits)

    assert not assess_run_safety(context).allowed
    assert context.hits_taken is None or context.hits_taken == hits
