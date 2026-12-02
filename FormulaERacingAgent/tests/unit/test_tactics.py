import math
from dataclasses import replace

import pytest

from formula_e_agent.persistence.repository import _DECISION_TACTICS
from formula_e_agent.strategy.planner import (
    ApproachingHazard,
    LaneForecast,
    PlannerDecision,
    PlannerObservation,
)
from formula_e_agent.strategy.tactics import (
    OwnerTiming,
    ScheduledKey,
    StripAhead,
    StyleResult,
    TacticFacts,
    TacticSettings,
    TacticSwitches,
    TrailState,
    owner_late_lead_seconds,
    plan_tactic,
    prefer_lane_change_style,
)

HOLD = PlannerDecision("hold", "current lane is forecast clear through the horizon")
ALL = TacticSwitches(True, True, True, True, True)
OWNER = (
    OwnerTiming(0, 350, 2, 0.53),
    OwnerTiming(350, 420, 2, 0.40),
    OwnerTiming(420, None, 11, 0.38),
)
JUMP_TIMINGS = dict(jump_air_seconds=0.55, jump_lane_key_delay_seconds=0.12)
JUMP_STYLE = dict(lane_change_styles={"Low drag": "jump"}, **JUMP_TIMINGS)


def observation(current_lane=2, clear=(5.0, 5.0, 5.0), safe=True, hazard=None):
    lanes = tuple(LaneForecast(i, c, entry_safe=safe) for i, c in enumerate(clear, start=1))
    return PlannerObservation(current_lane=current_lane, lanes=lanes, hazard=hazard)


def facts(strip_lane=3, centre=0.6, trail=True, tow_left=3.0, **changes):
    base = TacticFacts(
        strip=StripAhead(strip_lane, centre, 0.12),
        trail=TrailState(drafting=trail, tow_seconds_left=tow_left),
        speed_kmh=430.0,
        aerodynamics="Low drag",
    )
    return replace(base, **changes)


def settings(**changes):
    base = TacticSettings(
        lane_change_seconds=0.21, decision_interval_seconds=0.1, safety_margin_seconds=0.05, switches=ALL,
    )
    return replace(base, **changes)


def plan(obs=None, avoidance=HOLD, fact=None, setting=None):
    return plan_tactic(obs or observation(), avoidance, fact or facts(), setting or settings())


@pytest.mark.parametrize(
    "action, tactic", [("lane_up", "avoid"), ("lane_down", "avoid"), ("jump", "avoid"), ("stop", "none")]
)
def test_no_hit_rule_overrides_every_tactic(action, tactic):
    avoidance = PlannerDecision(action, "avoid the approaching hazard")
    decision = plan(avoidance=avoidance, fact=facts(centre=0.3))
    assert (decision.tactic, decision.action) == (tactic, action)
    assert "avoid the approaching hazard" in decision.reason
    assert decision.then == ()


def test_no_tactic_is_active_unless_switched_on():
    assert TacticSwitches() == TacticSwitches(False, False, False, False, False)
    decision = plan(setting=settings(switches=TacticSwitches()), fact=facts(centre=0.3))
    assert (decision.tactic, decision.action) == ("none", "hold")


def test_rides_a_confirmed_trail_and_only_a_confirmed_one():
    only_ride = settings(switches=TacticSwitches(ride_trail=True))
    decision = plan(fact=facts(strip=None), setting=only_ride)
    assert (decision.tactic, decision.action) == ("ride_trail", "hold")
    for trail in (False, None):
        decision = plan(fact=facts(strip=None, trail=trail), setting=only_ride)
        assert (decision.tactic, decision.action) == ("none", "hold")


def test_late_lane_change_leaves_the_trail_only_when_the_whole_strip_still_fits():
    # needed = 0.21 lane change + 0.06 half the strip + 0.05 margin = 0.32 s; acts one interval early
    waiting = plan(fact=facts(centre=0.60))
    assert (waiting.tactic, waiting.action) == ("ride_trail", "hold")
    due = plan(fact=facts(centre=0.40))
    assert (due.tactic, due.action) == ("late_lane_change", "lane_down")
    up = plan(obs=observation(current_lane=3), fact=facts(strip_lane=2, centre=0.40))
    assert up.action == "lane_up"


def test_too_late_to_reach_the_strip_lane_holds_instead_of_weaving():
    decision = plan(fact=facts(centre=0.15))
    assert decision.action == "hold"
    assert "too late" in decision.reason


@pytest.mark.parametrize(
    "clear, safe",
    [
        ((5.0, 5.0, 0.30), True),
        ((5.0, 5.0, 0.48), True),
        ((5.0, 5.0, None), True),
        ((5.0, 5.0, 5.0), None),
        ((5.0, 5.0, 5.0), False),
    ],
)
def test_lane_change_needs_the_strip_lane_confirmed_safe_through_the_strip(clear, safe):
    # through the strip = 0.40 centre + 0.06 half the strip + 0.05 margin = 0.51 s
    decision = plan(obs=observation(clear=clear, safe=safe), fact=facts(centre=0.40))
    assert decision.action == "hold"
    assert "not confirmed safe" in decision.reason
    assert plan(obs=observation(clear=(5.0, 5.0, 0.52)), fact=facts(centre=0.40)).action == "lane_down"


def test_two_lane_move_starts_earlier_and_steps_one_lane_at_a_time():
    # needed = 2 * 0.21 + 0.06 + 0.05 = 0.53 s
    assert plan(obs=observation(current_lane=1), fact=facts(strip_lane=3, centre=0.80)).action == "hold"
    step = plan(obs=observation(current_lane=1), fact=facts(strip_lane=3, centre=0.60))
    assert (step.tactic, step.action) == ("late_lane_change", "lane_down")
    # the first step needs lane 2 clear for 2 * 0.21 + 0.05 = 0.47 s and the strip lane clear through the strip
    first_step = facts(strip_lane=3, centre=0.60)
    assert plan(obs=observation(current_lane=1, clear=(5.0, 0.45, 5.0)), fact=first_step).action == "hold"
    assert plan(obs=observation(current_lane=1, clear=(5.0, 0.50, 5.0)), fact=first_step).action == "lane_down"
    assert plan(obs=observation(current_lane=1, clear=(5.0, 5.0, 0.30)), fact=first_step).action == "hold"


def test_owner_timing_sets_the_lead_only_with_enough_samples_and_never_later_than_needed():
    with_owner = settings(owner_timings=OWNER)
    assert plan(fact=facts(centre=0.45)).action == "hold"
    assert plan(fact=facts(centre=0.45), setting=with_owner).action == "lane_down"
    slow = facts(centre=0.45, speed_kmh=300.0)
    assert plan(fact=slow, setting=with_owner).action == "hold"
    assert plan(fact=slow, setting=replace(with_owner, min_owner_samples=2)).action == "lane_down"
    early_owner = settings(owner_timings=(OwnerTiming(0, None, 20, 0.10),))
    assert plan(fact=facts(centre=0.45), setting=early_owner).action == "hold"
    assert plan(fact=facts(centre=0.40), setting=early_owner).action == "lane_down"


def test_owner_late_lead_lookup():
    assert owner_late_lead_seconds(430.0, OWNER, min_samples=5) == 0.38
    assert owner_late_lead_seconds(420.0, OWNER, min_samples=5) == 0.38
    assert owner_late_lead_seconds(350.0, OWNER, min_samples=2) == 0.40
    assert owner_late_lead_seconds(300.0, OWNER, min_samples=5) is None
    assert owner_late_lead_seconds(None, OWNER, min_samples=1) is None
    assert owner_late_lead_seconds(430.0, (), min_samples=1) is None


def test_leaves_the_trail_before_the_tow_runs_out():
    decision = plan(fact=facts(centre=0.90, tow_left=0.25))
    assert (decision.tactic, decision.action) == ("late_lane_change", "lane_down")
    assert "tow" in decision.reason
    assert plan(fact=facts(centre=0.90, tow_left=2.0)).action == "hold"
    assert plan(fact=facts(centre=0.90, tow_left=None)).action == "hold"


def test_waits_in_the_strip_lane_when_there_is_no_trail_to_ride():
    only_wait = settings(switches=TacticSwitches(wait_for_strip=True))
    moved = plan(fact=facts(centre=1.2, trail=False), setting=only_wait)
    assert (moved.tactic, moved.action) == ("wait_for_strip", "lane_down")
    short = observation(clear=(5.0, 5.0, 1.0))
    assert plan(obs=short, fact=facts(centre=1.2, trail=False), setting=only_wait).action == "hold"
    unknown = observation(safe=None)
    assert plan(obs=unknown, fact=facts(centre=1.2, trail=False), setting=only_wait).action == "hold"


def test_riding_a_trail_comes_before_waiting_in_the_strip_lane():
    both = settings(switches=TacticSwitches(ride_trail=True, wait_for_strip=True))
    riding = plan(fact=facts(centre=1.2, tow_left=3.0), setting=both)
    assert (riding.tactic, riding.action) == ("ride_trail", "hold")
    leaving = plan(fact=facts(centre=1.2, tow_left=0.25), setting=both)
    assert (leaving.tactic, leaving.action) == ("wait_for_strip", "lane_down")


@pytest.mark.parametrize("style", [{}, {"Low drag": "jump"}, {"Low drag": "tow"}])
def test_a_strip_in_the_cars_lane_is_never_jumped_or_left(style):
    setting = settings(lane_change_styles=style, **JUMP_TIMINGS)
    for lane in (1, 2, 3):
        for drafting in (True, False):
            for centre in (1.0, 0.6, 0.3, 0.15, 0.08):
                decision = plan(
                    obs=observation(current_lane=lane), fact=facts(strip_lane=lane, centre=centre, trail=drafting),
                    setting=setting,
                )
                assert decision.action == "hold"
                assert decision.tactic == ("ride_trail" if drafting else "wait_for_strip")


def test_passed_or_unknown_strips_are_not_acted_on():
    passed = plan(fact=facts(centre=-0.2))
    assert (passed.tactic, passed.action) == ("ride_trail", "hold")
    for strip in (StripAhead(3, None, 0.12), StripAhead(3, 0.4, None)):
        decision = plan(fact=facts(strip=strip))
        assert (decision.tactic, decision.action) == ("none", "hold")
        assert "unknown" in decision.reason


def test_a_passed_strip_is_ignored_even_when_its_timing_is_otherwise_unusable():
    only_wait = settings(switches=TacticSwitches(wait_for_strip=True))
    for strip in (StripAhead(2, -0.2, 0.12), StripAhead(3, -0.2, None)):
        decision = plan(fact=facts(strip=strip, trail=False), setting=only_wait)
        assert (decision.tactic, decision.action, decision.reason) == ("none", "hold", "no tactic is due")


def test_jump_assisted_lane_change_when_the_measured_style_for_the_setup_is_jump():
    # jump lead = 0.55 air + 0.06 half the strip + 0.05 margin = 0.66 s, acted on one interval early
    setting = settings(**JUMP_STYLE)
    assert plan(fact=facts(centre=0.85), setting=setting).action == "hold"
    jump = plan(fact=facts(centre=0.70), setting=setting)
    assert (jump.tactic, jump.action) == ("jump_lane_change", "jump")
    assert jump.then == (ScheduledKey("lane_down", 0.12),)
    late = plan(fact=facts(centre=0.40), setting=setting)
    assert (late.tactic, late.action, late.then) == ("late_lane_change", "lane_down", ())


@pytest.mark.parametrize(
    "setting_changes, fact_changes",
    [
        (dict(switches=replace(ALL, jump_lane_change=False)), {}),
        (dict(jump_air_seconds=None), {}),
        (dict(jump_lane_key_delay_seconds=None), {}),
        ({}, dict(aerodynamics="Balanced")),
        ({}, dict(aerodynamics=None)),
        ({}, dict(trail=False)),
    ],
)
def test_no_jump_without_a_switched_on_measured_style_and_its_timings(setting_changes, fact_changes):
    decision = plan(fact=facts(centre=0.70, **fact_changes), setting=settings(**{**JUMP_STYLE, **setting_changes}))
    assert decision.action != "jump"
    assert decision.then == ()


def test_jump_assisted_change_needs_a_clear_landing_lane_and_nothing_approaching():
    setting = settings(**JUMP_STYLE)
    landing_short = observation(clear=(5.0, 5.0, 0.5))
    assert plan(obs=landing_short, fact=facts(centre=0.70), setting=setting).action == "hold"
    # the car stays in its own lane for the 0.12 s before the lane key, plus the 0.05 s margin
    assert plan(obs=observation(clear=(5.0, 0.15, 5.0)), fact=facts(centre=0.70), setting=setting).action == "hold"
    assert plan(obs=observation(clear=(5.0, 0.20, 5.0)), fact=facts(centre=0.70), setting=setting).action == "jump"
    approaching = ApproachingHazard(
        lane=2, seconds_to_collision=5.0, jumpable=True, jump_window_open=True,
        jump_path_clear=True, surge_strip_present=False,
    )
    assert plan(obs=observation(hazard=approaching), fact=facts(centre=0.70), setting=setting).action == "hold"
    two_lanes = plan(obs=observation(current_lane=1), fact=facts(strip_lane=3, centre=0.70), setting=setting)
    assert two_lanes.action != "jump"


def test_jump_lead_covers_the_lane_key_when_it_lands_later_than_the_jump_ends():
    # lane key at 0.20 s plus 0.21 s lane change = 0.41 s, longer than the 0.30 s jump: lead = 0.41 + 0.06 + 0.05
    setting = settings(lane_change_styles={"Low drag": "jump"}, jump_air_seconds=0.30, jump_lane_key_delay_seconds=0.20)
    assert plan(fact=facts(centre=0.45), setting=setting).action == "hold"
    jump = plan(fact=facts(centre=0.55), setting=setting)
    assert (jump.action, jump.then) == ("jump", (ScheduledKey("lane_down", 0.20),))
    assert plan(fact=facts(centre=0.70), setting=setting).action == "hold"


def test_tow_assisted_lane_change_when_the_measured_style_is_tow():
    setting = settings(lane_change_styles={"Low drag": "tow"})
    assert plan(fact=facts(centre=0.60), setting=setting).action == "hold"
    decision = plan(fact=facts(centre=0.40), setting=setting)
    assert (decision.tactic, decision.action) == ("tow_lane_change", "lane_down")
    only_tow = replace(setting, switches=TacticSwitches(tow_lane_change=True))
    assert plan(fact=facts(centre=0.40), setting=only_tow).tactic == "tow_lane_change"
    no_evidence = replace(only_tow, lane_change_styles={})
    assert plan(fact=facts(centre=0.40), setting=no_evidence).action == "hold"


def test_tow_style_needs_its_switch_and_takes_the_latest_feasible_moment_not_the_owners():
    tow_style = settings(lane_change_styles={"Low drag": "tow"}, owner_timings=OWNER)
    tow = plan(fact=facts(centre=0.45), setting=tow_style)
    assert (tow.tactic, tow.action) == ("ride_trail", "hold")
    assert plan(fact=facts(centre=0.40), setting=tow_style).tactic == "tow_lane_change"
    owner_led = replace(tow_style, switches=replace(ALL, tow_lane_change=False))
    late = plan(fact=facts(centre=0.45), setting=owner_led)
    assert (late.tactic, late.action) == ("late_lane_change", "lane_down")


def test_prefers_the_style_with_the_better_recorded_result_for_that_option_only():
    results = [
        StyleResult("Low drag", "jump", 6, 1420.0), StyleResult("Low drag", "tow", 6, 1390.0),
        StyleResult("Tow", "jump", 6, 1300.0), StyleResult("Tow", "tow", 6, 1350.0),
        StyleResult("Balanced", "jump", 6, 1300.0),
    ]
    assert prefer_lane_change_style(results, "Low drag", min_runs=5) == "jump"
    assert prefer_lane_change_style(results, "Tow", min_runs=5) == "tow"
    assert prefer_lane_change_style(results, "Balanced", min_runs=5) is None
    assert prefer_lane_change_style(results, "Unknown", min_runs=5) is None
    assert prefer_lane_change_style(results, "Low drag", min_runs=7) is None
    lopsided = [StyleResult("Low drag", "jump", 9, 1450.0), StyleResult("Low drag", "tow", 3, 1400.0)]
    assert prefer_lane_change_style(lopsided, "Low drag", min_runs=5) is None
    flipped = [StyleResult("Low drag", "jump", 3, 1450.0), StyleResult("Low drag", "tow", 9, 1400.0)]
    assert prefer_lane_change_style(flipped, "Low drag", min_runs=5) is None


def test_style_ranking_is_distance_first_then_time_and_ties_give_no_preference():
    full = 1480.0
    results = [
        StyleResult("Low drag", "jump", 5, full, mean_time_s=131.0),
        StyleResult("Low drag", "tow", 5, full, mean_time_s=133.0),
    ]
    assert prefer_lane_change_style(results, "Low drag", min_runs=5) == "jump"
    assert prefer_lane_change_style([replace(r, mean_time_s=None) for r in results], "Low drag", min_runs=5) is None
    tied = [replace(r, mean_time_s=131.0) for r in results]
    assert prefer_lane_change_style(tied, "Low drag", min_runs=5) is None


def test_unknown_player_lane_stops():
    decision = plan(obs=observation(current_lane=None))
    assert (decision.tactic, decision.action) == ("none", "stop")


def test_decisions_use_only_storable_tactic_labels():
    cases = [
        plan(fact=facts(centre=0.60)),
        plan(fact=facts(centre=0.40)),
        plan(fact=facts(centre=0.70), setting=settings(**JUMP_STYLE)),
        plan(fact=facts(centre=0.40), setting=settings(lane_change_styles={"Low drag": "tow"})),
        plan(fact=facts(centre=1.2, trail=False), setting=settings(switches=TacticSwitches(wait_for_strip=True))),
        plan(avoidance=PlannerDecision("jump", "x")),
        plan(avoidance=PlannerDecision("stop", "x")),
        plan(setting=settings(switches=TacticSwitches())),
    ]
    assert {case.tactic for case in cases} <= _DECISION_TACTICS


@pytest.mark.parametrize(
    "call",
    [
        lambda: plan(obs=observation(current_lane=4)),
        lambda: plan(obs=observation(current_lane=True)),
        lambda: plan(obs=PlannerObservation(2, (LaneForecast(1, 1.0), LaneForecast(2, 1.0)), None)),
        lambda: plan(obs=PlannerObservation(2, tuple(LaneForecast(1, 1.0) for _ in range(3)), None)),
        lambda: plan(obs=observation(clear=(5.0, -1.0, 5.0))),
        lambda: plan(avoidance="hold"),
        lambda: plan(avoidance=PlannerDecision("brake", "x")),
        lambda: plan(fact=facts(strip=StripAhead(0, 0.4, 0.12))),
        lambda: plan(fact=facts(strip=StripAhead(3, math.nan, 0.12))),
        lambda: plan(fact=facts(strip=StripAhead(3, 0.4, 0.0))),
        lambda: plan(fact=facts(speed_kmh=-1.0)),
        lambda: plan(fact=facts(trail="yes")),
        lambda: plan(fact=facts(tow_left=-0.1)),
        lambda: plan(fact=facts(aerodynamics="")),
        lambda: plan(setting=settings(lane_change_seconds=0.0)),
        lambda: plan(setting=settings(decision_interval_seconds=math.inf)),
        lambda: plan(setting=settings(safety_margin_seconds=-0.1)),
        lambda: plan(setting=settings(safety_margin_seconds=True)),
        lambda: plan(setting=settings(min_owner_samples=0)),
        lambda: plan(setting=settings(lane_change_styles={"Low drag": "glide"})),
        lambda: plan(setting=settings(jump_air_seconds=-1.0)),
        lambda: plan(setting=settings(owner_timings=(OwnerTiming(0, None, 3, 0.0),))),
        lambda: plan(setting=settings(owner_timings=(OwnerTiming(400, 300, 3, 0.4),))),
        lambda: plan(setting=settings(owner_timings=(OwnerTiming(0, 400, 3, 0.5), OwnerTiming(300, None, 3, 0.4)))),
    ],
)
def test_invalid_inputs_are_rejected(call):
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize(
    "call",
    [
        lambda: owner_late_lead_seconds(430.0, (OwnerTiming(0, None, 5, 0.5), OwnerTiming(300, None, 5, 0.4)), min_samples=1),
        lambda: owner_late_lead_seconds(430.0, [OwnerTiming(0, None, 5, 0.5)], min_samples=1),
        lambda: owner_late_lead_seconds(-1.0, OWNER, min_samples=1),
        lambda: owner_late_lead_seconds(430.0, OWNER, min_samples=0),
        lambda: prefer_lane_change_style([StyleResult("Low drag", "glide", 5, 1.0)], "Low drag", min_runs=1),
        lambda: prefer_lane_change_style([StyleResult("Low drag", "jump", -1, 1.0)], "Low drag", min_runs=1),
        lambda: prefer_lane_change_style([StyleResult("Low drag", "jump", 5, -1.0)], "Low drag", min_runs=1),
        lambda: prefer_lane_change_style([StyleResult("Low drag", "jump", 5, 1.0, 0.0)], "Low drag", min_runs=1),
        lambda: prefer_lane_change_style([StyleResult("Low drag", "jump", 5, 1.0)] * 2, "Low drag", min_runs=1),
        lambda: prefer_lane_change_style([], "", min_runs=1),
        lambda: prefer_lane_change_style([], "Low drag", min_runs=0),
    ],
)
def test_invalid_timing_and_style_inputs_are_rejected(call):
    with pytest.raises(ValueError):
        call()


def test_results_for_other_aerodynamics_options_may_repeat_a_style():
    results = [StyleResult("Low drag", "jump", 5, 1.0), StyleResult("Tow", "jump", 5, 1.0)]
    assert prefer_lane_change_style(results, "Low drag", min_runs=1) is None


def sweep():
    for current in (1, 2, 3):
        for strip_lane in (1, 2, 3):
            for drafting in (True, False):
                for step in range(-10, 61):
                    yield current, strip_lane, drafting, step * 0.05


def test_every_moment_in_a_sweep_respects_the_tactic_invariants():
    setting = settings(owner_timings=OWNER, **JUMP_STYLE)
    for current, strip_lane, drafting, centre in sweep():
        decision = plan(
            obs=observation(current_lane=current), fact=facts(strip_lane, centre, trail=drafting), setting=setting,
        )
        where = (current, strip_lane, drafting, round(centre, 2), decision)
        steps = abs(strip_lane - current)
        assert decision.tactic in _DECISION_TACTICS, where
        if decision.action == "jump":
            assert decision.tactic == "jump_lane_change" and steps == 1, where
            assert centre >= max(0.55, 0.12 + 0.21) + 0.06 + 0.05, where
            assert len(decision.then) == 1 and decision.then[0].action in ("lane_up", "lane_down"), where
            assert (decision.then[0].action == "lane_up") == (strip_lane < current), where
        elif decision.action in ("lane_up", "lane_down"):
            assert (decision.action == "lane_up") == (strip_lane < current) and steps > 0, where
            assert centre >= steps * 0.21 + 0.06 and decision.then == (), where
        else:
            assert decision.action == "hold" and decision.then == (), where
        if steps == 0 or centre < 0:
            assert decision.action == "hold", where


@pytest.mark.parametrize("style", ["jump", "tow"])
@pytest.mark.parametrize(
    "on",
    [(), ("ride_trail",), ("wait_for_strip",), ("late_lane_change",), ("jump_lane_change",), ("tow_lane_change",)],
)
def test_a_tactic_is_never_chosen_unless_its_switch_is_on(on, style):
    setting = settings(
        switches=TacticSwitches(**dict.fromkeys(on, True)), owner_timings=OWNER,
        lane_change_styles={"Low drag": style}, **JUMP_TIMINGS,
    )
    for current, strip_lane, drafting, centre in sweep():
        decision = plan(
            obs=observation(current_lane=current), fact=facts(strip_lane, centre, trail=drafting), setting=setting,
        )
        where = (current, strip_lane, drafting, round(centre, 2), decision)
        assert decision.tactic in {"none", *on}, where
        if not on:
            assert decision.action == "hold", where


@pytest.mark.parametrize(
    "unsafe",
    [dict(safe=None), dict(safe=False), dict(clear=(None, None, None)), dict(clear=(0.0, 0.0, 0.0))],
)
def test_a_lane_that_is_not_confirmed_clear_and_safe_is_never_entered(unsafe):
    setting = settings(owner_timings=OWNER, **JUMP_STYLE)
    for current, strip_lane, drafting, centre in sweep():
        decision = plan(
            obs=observation(current_lane=current, **unsafe), fact=facts(strip_lane, centre, trail=drafting),
            setting=setting,
        )
        assert decision.action == "hold", (current, strip_lane, drafting, round(centre, 2), decision)
