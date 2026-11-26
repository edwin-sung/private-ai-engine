import math
from dataclasses import replace

import pytest

from formula_e_agent.strategy.planner import (
    ApproachingHazard,
    LaneForecast,
    PlannerObservation,
    plan_avoidance,
)


def observation(**changes):
    base = PlannerObservation(
        current_lane=2,
        lanes=(
            LaneForecast(1, 4.0, entry_safe=True),
            LaneForecast(2, 0.8),
            LaneForecast(3, 3.0, entry_safe=True),
        ),
        hazard=ApproachingHazard(
            lane=2, seconds_to_collision=0.8, jumpable=True,
            jump_window_open=True, jump_path_clear=True, surge_strip_present=False,
        ),
    )
    return replace(base, **changes)


def plan(state, **changes):
    settings = dict(horizon_seconds=2.0, lane_change_seconds=0.3,
                    jump_response_seconds=0.2, safety_margin_seconds=0.1)
    settings.update(changes)
    return plan_avoidance(state, **settings)


def test_moves_to_adjacent_lane_with_most_confirmed_clear_time():
    decision = plan(observation())
    assert decision.action == "lane_up"
    assert "avoid" in decision.reason


def test_holds_current_lane_only_when_coverage_is_known_through_horizon():
    state = observation(lanes=(LaneForecast(1, 4), LaneForecast(2, 3), LaneForecast(3, 4)), hazard=None)
    assert plan(state).action == "hold"
    state = replace(state, lanes=(LaneForecast(1, 4), LaneForecast(2, None), LaneForecast(3, 4)))
    assert plan(state).action == "stop"


def test_unknown_or_unsafe_adjacent_lanes_are_not_chosen():
    state = observation(lanes=(LaneForecast(1, None), LaneForecast(2, 0.8), LaneForecast(3, 0.3)))
    assert plan(state).action == "jump"
    state = replace(state, hazard=replace(state.hazard, jumpable=False))
    assert plan(state).action == "stop"


@pytest.mark.parametrize("field", ["jumpable", "jump_window_open", "jump_path_clear"])
def test_jump_requires_all_explicit_safety_facts(field):
    state = observation(lanes=(LaneForecast(1, None), LaneForecast(2, 0.8), LaneForecast(3, None)))
    for unknown in (None, False):
        assert plan(replace(state, hazard=replace(state.hazard, **{field: unknown}))).action == "stop"


@pytest.mark.parametrize("strip", [True, None])
def test_never_jump_when_a_strip_is_present_or_its_presence_is_unknown(strip):
    state = observation(lanes=(LaneForecast(1, None), LaneForecast(2, 0.8), LaneForecast(3, None)))
    assert plan(replace(state, hazard=replace(state.hazard, surge_strip_present=strip))).action == "stop"


def test_collision_too_close_for_maneuver_stops_instead():
    state = observation(hazard=replace(observation().hazard, seconds_to_collision=0.3))
    assert plan(state).action == "stop"


def test_unknown_entry_path_is_never_chosen():
    state = observation(lanes=(LaneForecast(1, 4), LaneForecast(2, 0.8), LaneForecast(3, 3)))
    assert plan(replace(state, hazard=replace(state.hazard, jumpable=False))).action == "stop"


def test_target_lane_must_remain_clear_through_the_entire_lane_change():
    state = observation(
        lanes=(LaneForecast(1, 0.5, True), LaneForecast(2, 0.8), LaneForecast(3, None)),
        hazard=replace(observation().hazard, jumpable=False),
    )
    assert plan(state, horizon_seconds=0.4, lane_change_seconds=0.6).action == "hold"
    state = replace(state, lanes=(LaneForecast(1, 0.5, True), LaneForecast(2, 0.2), LaneForecast(3, None)),
                    hazard=replace(state.hazard, seconds_to_collision=0.8))
    assert plan(state, horizon_seconds=0.4, lane_change_seconds=0.6).action == "stop"


def test_conflicting_current_lane_and_hazard_forecasts_stop():
    state = observation(lanes=(LaneForecast(1, 4, True), LaneForecast(2, 3), LaneForecast(3, 4, True)))
    assert plan(state).action == "stop"


def test_unknown_hazard_timing_stops_even_when_lane_forecast_looks_clear():
    state = observation(
        lanes=(LaneForecast(1, 4, True), LaneForecast(2, 3), LaneForecast(3, 4, True)),
        hazard=replace(observation().hazard, seconds_to_collision=None),
    )
    assert plan(state).action == "stop"


def test_cannot_change_more_than_one_lane():
    state = observation(
        current_lane=1,
        lanes=(LaneForecast(1, 0.8), LaneForecast(2, None), LaneForecast(3, 4)),
        hazard=replace(observation().hazard, lane=1, jumpable=False),
    )
    assert plan(state).action == "stop"


@pytest.mark.parametrize("value", [0, -1, math.nan, math.inf, True])
def test_invalid_timing_configuration_is_rejected(value):
    with pytest.raises(ValueError):
        plan(observation(), lane_change_seconds=value)
