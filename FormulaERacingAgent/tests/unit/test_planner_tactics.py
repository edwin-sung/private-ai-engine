import math
from dataclasses import replace

import pytest

from formula_e_agent.persistence.repository import _DECISION_TACTICS
from formula_e_agent.strategy.planner import (
    ApproachingHazard,
    LaneForecast,
    PlannerDecision,
    PlannerObservation,
    plan_avoidance,
    plan_drive,
)
from formula_e_agent.strategy.tactics import (
    ScheduledKey,
    StripAhead,
    TacticDecision,
    TacticFacts,
    TacticSettings,
    TacticSwitches,
    TrailState,
    plan_tactic,
)

DURATIONS = dict(horizon_seconds=2.0, lane_change_seconds=0.21, jump_response_seconds=0.2, safety_margin_seconds=0.05)
ALL = TacticSwitches(True, True, True, True, True)
HOLD = PlannerDecision("hold", "current lane is forecast clear through the horizon")
JUMP_STYLE = dict(lane_change_styles={"Low drag": "jump"}, jump_air_seconds=0.55, jump_lane_key_delay_seconds=0.12)
CLEAR = PlannerObservation(2, tuple(LaneForecast(lane, 5.0, True) for lane in (1, 2, 3)), None)


def crowded(first, second, third, seconds):
    return PlannerObservation(2, (first, second, third), ApproachingHazard(2, seconds, True, True, True, False))


# Each kind of non-hold no-hit decision, with the lane of a strip the tactics would head for if they were asked instead.
AVOIDANCE = {
    "lane_up": (crowded(LaneForecast(1, 4.0, True), LaneForecast(2, 0.8), LaneForecast(3, 3.0, True), 0.8), 3),
    "lane_down": (crowded(LaneForecast(1, 3.0, True), LaneForecast(2, 0.8), LaneForecast(3, 4.0, True), 0.8), 1),
    "jump": (crowded(LaneForecast(1, None), LaneForecast(2, 0.8), LaneForecast(3, 1.0, True), 0.8), 3),
    "stop": (crowded(LaneForecast(1, 5.0, True), LaneForecast(2, 0.15), LaneForecast(3, 5.0, True), 0.15), 3),
}


def facts(strip_lane=3, centre=0.40, drafting=True, **changes):
    base = TacticFacts(
        strip=StripAhead(strip_lane, centre, 0.12), trail=TrailState(drafting, tow_seconds_left=3.0),
        speed_kmh=430.0, aerodynamics="Low drag",
    )
    return replace(base, **changes)


def tactics(**changes):
    base = TacticSettings(
        lane_change_seconds=0.21, decision_interval_seconds=0.1, safety_margin_seconds=0.05, switches=ALL,
    )
    return replace(base, **changes)


def drive(observation, **changes):
    return plan_drive(observation, **{**DURATIONS, **changes})


def situation(kind, current):
    clear = {"hold": 5.0, "move": 0.8, "jump": 0.8, "stop": 0.15}[kind]
    others = {"hold": 5.0, "move": 4.0, "jump": None, "stop": 5.0}[kind]
    forecasts = tuple(
        LaneForecast(lane, clear if lane == current else others, None if lane == current else True)
        for lane in (1, 2, 3)
    )
    hazard = None if kind == "hold" else ApproachingHazard(current, clear, True, True, True, False)
    return PlannerObservation(current, forecasts, hazard)


def sweep():
    """No-hit decisions of every kind, each with a strip in every lane, near and far, with and without a trail."""
    for current in (1, 2, 3):
        for kind in ("hold", "move", "jump", "stop"):
            for strip_lane in (1, 2, 3):
                for centre in (0.15, 0.40, 0.60, 1.20):
                    for drafting in (True, False):
                        yield situation(kind, current), facts(strip_lane, centre, drafting)


@pytest.mark.parametrize("name", ["lane_up", "lane_down", "jump", "stop"])
def test_an_avoidance_move_or_stop_is_never_overridden_by_a_tactic(name):
    observation, strip_lane = AVOIDANCE[name]
    plain = plan_avoidance(observation, **DURATIONS)
    assert plain.action == name
    consulted = plan_tactic(observation, HOLD, facts(strip_lane), tactics())
    assert consulted.action in ("lane_up", "lane_down") and consulted.action != name
    decision = drive(observation, tactic_facts=facts(strip_lane), tactic_settings=tactics())
    assert decision == TacticDecision("none" if name == "stop" else "avoid", name, plain.reason)


def test_tactic_inputs_cannot_hold_up_an_avoidance_move():
    observation, strip_lane = AVOIDANCE["lane_up"]
    decision = drive(
        observation, tactic_facts=facts(strip_lane, speed_kmh=-1.0), tactic_settings=tactics(lane_change_seconds=0.0)
    )
    assert (decision.tactic, decision.action) == ("avoid", "lane_up")


def test_a_hold_with_every_tactic_off_is_the_plain_no_hit_decision():
    assert plan_avoidance(CLEAR, **DURATIONS) == HOLD
    assert drive(CLEAR) == TacticDecision("none", "hold", HOLD.reason)
    # a context without switches, every tactic being off by default, can describe the hold but never acts on it
    off = TacticSettings(lane_change_seconds=0.21, decision_interval_seconds=0.1, safety_margin_seconds=0.05)
    for fact in (facts(), facts(1, 0.60), facts(drafting=False), facts(strip=None)):
        decision = drive(CLEAR, tactic_facts=fact, tactic_settings=off)
        assert (decision.tactic, decision.action, decision.then) == ("none", "hold", ())


@pytest.mark.parametrize(
    "setting_changes, fact_changes, expected",
    [
        (dict(switches=TacticSwitches(ride_trail=True)), dict(strip=None), ("ride_trail", "hold", ())),
        (dict(switches=TacticSwitches(late_lane_change=True)), {}, ("late_lane_change", "lane_down", ())),
        (
            dict(switches=TacticSwitches(wait_for_strip=True)), dict(centre=1.2, drafting=False),
            ("wait_for_strip", "lane_down", ()),
        ),
        (JUMP_STYLE, dict(centre=0.70), ("jump_lane_change", "jump", (ScheduledKey("lane_down", 0.12),))),
    ],
)
def test_a_hold_with_a_tactic_switched_on_returns_that_tactic_and_its_label(setting_changes, fact_changes, expected):
    fact, setting = facts(**fact_changes), tactics(**setting_changes)
    decision = drive(CLEAR, tactic_facts=fact, tactic_settings=setting)
    assert (decision.tactic, decision.action, decision.then) == expected
    assert decision == plan_tactic(CLEAR, plan_avoidance(CLEAR, **DURATIONS), fact, setting)
    assert decision.tactic in _DECISION_TACTICS


def test_planning_without_a_layout_prediction_uses_what_is_visible_only():
    fact, setting = facts(), tactics()
    omitted = drive(CLEAR, tactic_facts=fact, tactic_settings=setting)
    assert omitted == drive(CLEAR, tactic_facts=fact, tactic_settings=setting, layout_prediction=None)
    assert omitted == plan_tactic(CLEAR, plan_avoidance(CLEAR, **DURATIONS), fact, setting)


@pytest.mark.parametrize("observation", [CLEAR, AVOIDANCE["lane_up"][0]])
def test_a_layout_prediction_is_rejected_until_predictions_are_confirmed(observation):
    with pytest.raises(ValueError, match="[Ll]ayout"):
        drive(observation, layout_prediction=object())


@pytest.mark.parametrize(
    "call",
    [
        lambda: drive(CLEAR, lane_change_seconds=0.0),
        lambda: drive(CLEAR, horizon_seconds=math.nan),
        lambda: drive(CLEAR, jump_response_seconds=True),
        lambda: drive(CLEAR, safety_margin_seconds=-0.1),
        lambda: drive(replace(CLEAR, current_lane=4)),
        lambda: drive(CLEAR, tactic_facts=facts()),
        lambda: drive(CLEAR, tactic_settings=tactics()),
        lambda: drive(CLEAR, tactic_facts=facts(speed_kmh=-1.0), tactic_settings=tactics()),
        lambda: drive(CLEAR, tactic_facts=facts(), tactic_settings=tactics(lane_change_seconds=0.0)),
    ],
)
def test_invalid_inputs_are_rejected_like_the_existing_planners(call):
    with pytest.raises(ValueError):
        call()


def test_avoid_first_holds_in_every_situation_of_a_sweep():
    outcomes = set()
    for observation, fact in sweep():
        plain = plan_avoidance(observation, **DURATIONS)
        off = drive(observation)
        on = drive(observation, tactic_facts=fact, tactic_settings=tactics())
        assert (off.action, off.reason, off.then) == (plain.action, plain.reason, ())
        assert on.tactic in _DECISION_TACTICS
        if plain.action == "hold":
            assert on == plan_tactic(observation, plain, fact, tactics())
        else:
            assert on == off
        outcomes.add((plain.action, on.tactic))
    assert {action for action, _ in outcomes} == {"hold", "lane_up", "lane_down", "jump", "stop"}
    assert {"ride_trail", "wait_for_strip", "late_lane_change"} <= {tactic for _, tactic in outcomes}


def test_planning_is_deterministic_and_keeps_no_state_between_calls():
    def decide(pair):
        observation, fact = pair
        return drive(observation, tactic_facts=fact, tactic_settings=tactics())

    forward = [decide(pair) for pair in sweep()]
    backward = [decide(pair) for pair in reversed(list(sweep()))]
    assert forward == backward[::-1]
