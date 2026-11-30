import pytest
import math

from formula_e_agent.control.run_guard import (
    RunSafetyContext,
    assess_run_safety,
)
from formula_e_agent.perception.game_state import GameScreen


def safe_context(**overrides):
    values = {
        "owner_enabled": True,
        "organiser_permission": True,
        "visible": True,
        "screen": GameScreen.RUNNING,
        "frame_age_ms": 20,
        "hits_taken": 0,
    }
    values.update(overrides)
    return RunSafetyContext(**values)


def test_run_guard_allows_only_explicitly_enabled_safe_run():
    decision = assess_run_safety(
        safe_context(
            native_foreground_verified=True, run_consent_active=True,
            capture_freshness_verified=True,
        )
    )

    assert decision.allowed


@pytest.mark.parametrize(
    "overrides",
    [
        {"owner_enabled": False},
        {"organiser_permission": False},
        {"visible": False},
        {"screen": GameScreen.UNKNOWN},
        {"screen": GameScreen.PAUSED},
        {"screen": GameScreen.RESULT},
        {"screen": GameScreen.FINISH},
        {"frame_age_ms": 100},
        {"frame_age_ms": None},
        {"frame_age_ms": math.nan},
        {"frame_age_ms": "20"},
        {"hits_taken": 1},
        {"hits_taken": None},
    ],
)
def test_run_guard_fails_closed_for_unsafe_or_unknown_state(overrides):
    assert not assess_run_safety(safe_context(
        native_foreground_verified=True, run_consent_active=True,
        capture_freshness_verified=True, **overrides
    )).allowed


def test_run_guard_defaults_to_disabled():
    context = RunSafetyContext()

    assert not assess_run_safety(context).allowed


@pytest.mark.parametrize(("age", "reason"), [
    (10**400, "the latest frame is stale"),
    (-(10**400), "frame age is unavailable or invalid"),
])
def test_run_guard_rejects_extreme_integer_frame_ages(age, reason):
    decision = assess_run_safety(safe_context(
        frame_age_ms=age, native_foreground_verified=True, run_consent_active=True,
        capture_freshness_verified=True,
    ))

    assert not decision.allowed
    assert decision.reason == reason


def test_run_guard_requires_native_foreground_and_run_scoped_consent_by_default():
    decision = assess_run_safety(safe_context())

    assert not decision.allowed


@pytest.mark.parametrize(("foreground", "consent"), [
    (False, True), (True, False), (None, True), (True, None), (1, True), (True, 1),
])
def test_run_guard_fails_closed_when_foreground_or_consent_is_not_explicit(foreground, consent):
    context = safe_context(
        native_foreground_verified=foreground, run_consent_active=consent,
        capture_freshness_verified=True,
    )

    assert not assess_run_safety(context).allowed


def test_run_guard_allows_safe_state_only_with_both_new_gates():
    context = safe_context(
        native_foreground_verified=True, run_consent_active=True,
        capture_freshness_verified=True,
    )

    assert assess_run_safety(context).allowed


@pytest.mark.parametrize("freshness", [False, None, 1])
def test_run_guard_rejects_unverified_capture_freshness(freshness):
    context = safe_context(
        native_foreground_verified=True, run_consent_active=True,
        capture_freshness_verified=freshness,
    )

    assert not assess_run_safety(context).allowed
