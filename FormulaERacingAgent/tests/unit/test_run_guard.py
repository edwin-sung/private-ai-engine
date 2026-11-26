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
    decision = assess_run_safety(safe_context())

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
    assert not assess_run_safety(safe_context(**overrides)).allowed


def test_run_guard_defaults_to_disabled():
    context = RunSafetyContext()

    assert not assess_run_safety(context).allowed
