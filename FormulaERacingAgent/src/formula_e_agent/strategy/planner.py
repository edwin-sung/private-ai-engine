from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from formula_e_agent.strategy.tactics import TacticDecision, TacticFacts, TacticSettings


@dataclass(frozen=True)
class LaneForecast:
    lane: int
    clear_for_seconds: float | None
    entry_safe: bool | None = None


@dataclass(frozen=True)
class ApproachingHazard:
    lane: int
    seconds_to_collision: float | None
    jumpable: bool | None
    jump_window_open: bool | None
    jump_path_clear: bool | None
    surge_strip_present: bool | None


@dataclass(frozen=True)
class PlannerObservation:
    current_lane: int | None
    lanes: tuple[LaneForecast, ...]
    hazard: ApproachingHazard | None


@dataclass(frozen=True)
class PlannerDecision:
    action: Literal["hold", "lane_up", "lane_down", "jump", "stop"]
    reason: str


def _finite_duration(value: object, *, allow_zero: bool = False) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and (value >= 0 if allow_zero else value > 0)
    )


def plan_avoidance(
    observation: PlannerObservation,
    *,
    horizon_seconds: float,
    lane_change_seconds: float,
    jump_response_seconds: float,
    safety_margin_seconds: float,
) -> PlannerDecision:
    """Plan against supplied forecasts; this does not establish that inputs are safe."""
    for value in (horizon_seconds, lane_change_seconds, jump_response_seconds):
        if not _finite_duration(value):
            raise ValueError("Planning durations must be positive finite numbers.")
    if not _finite_duration(safety_margin_seconds, allow_zero=True):
        raise ValueError("The safety margin must be a non-negative finite number.")
    if observation.current_lane is None:
        return PlannerDecision("stop", "player lane is unknown")
    if type(observation.current_lane) is not int or observation.current_lane not in (1, 2, 3):
        raise ValueError("Player lane is invalid.")
    if len(observation.lanes) != 3 or any(
        not isinstance(item, LaneForecast)
        or type(item.lane) is not int
        or item.lane not in (1, 2, 3)
        or (item.clear_for_seconds is not None and not _finite_duration(item.clear_for_seconds, allow_zero=True))
        or (item.entry_safe is not None and type(item.entry_safe) is not bool)
        for item in observation.lanes
    ):
        raise ValueError("Lane forecasts are invalid.")
    lanes = {lane.lane: lane for lane in observation.lanes}
    if len(lanes) != 3:
        raise ValueError("Lane forecasts must include each lane exactly once.")
    hazard = observation.hazard
    if hazard is not None:
        if (
            not isinstance(hazard, ApproachingHazard)
            or type(hazard.lane) is not int
            or hazard.lane != observation.current_lane
            or (hazard.seconds_to_collision is not None and not _finite_duration(
                hazard.seconds_to_collision, allow_zero=True
            ))
            or any(value is not None and type(value) is not bool for value in (
                hazard.jumpable, hazard.jump_window_open, hazard.jump_path_clear, hazard.surge_strip_present
            ))
        ):
            raise ValueError("Approaching hazard facts are invalid.")
    current_clear = lanes[observation.current_lane].clear_for_seconds
    if current_clear is None:
        return PlannerDecision("stop", "current lane forecast is unknown")
    if hazard is not None and hazard.seconds_to_collision is None:
        return PlannerDecision("stop", "collision timing is unknown")
    if hazard is not None and hazard.seconds_to_collision is not None and hazard.seconds_to_collision < current_clear:
        return PlannerDecision("stop", "current lane and hazard forecasts conflict")
    if current_clear >= horizon_seconds:
        return PlannerDecision("hold", "current lane is forecast clear through the horizon")
    if hazard is None or hazard.seconds_to_collision is None:
        return PlannerDecision("stop", "collision timing is unknown")

    needed = lane_change_seconds + safety_margin_seconds
    if hazard.seconds_to_collision > needed:
        adjacent = [
            lanes[lane]
            for lane in (observation.current_lane - 1, observation.current_lane + 1)
            if lane in lanes
            and lanes[lane].entry_safe is True
            and lanes[lane].clear_for_seconds is not None
            and lanes[lane].clear_for_seconds >= max(horizon_seconds, needed)
        ]
        if adjacent:
            chosen = max(adjacent, key=lambda lane: (lane.clear_for_seconds or 0, -lane.lane))
            action = "lane_up" if chosen.lane < observation.current_lane else "lane_down"
            return PlannerDecision(action, "avoid the approaching hazard via a forecast-clear adjacent lane")
    if (
        hazard.seconds_to_collision > jump_response_seconds + safety_margin_seconds
        and hazard.jumpable is True
        and hazard.jump_window_open is True
        and hazard.jump_path_clear is True
        and hazard.surge_strip_present is False
    ):
        return PlannerDecision("jump", "avoid the approaching hazard with a confirmed clear jump")
    return PlannerDecision("stop", "no confirmed safe avoidance maneuver")


def plan_drive(
    observation: PlannerObservation,
    *,
    horizon_seconds: float,
    lane_change_seconds: float,
    jump_response_seconds: float,
    safety_margin_seconds: float,
    tactic_facts: TacticFacts | None = None,
    tactic_settings: TacticSettings | None = None,
    layout_prediction: object | None = None,
) -> TacticDecision:
    """Plan the no-hit decision first; only on a hold may caller-supplied tactics choose the move.

    An avoidance move or stop is returned as it is, labelled "avoid" or "none", and the values in the tactic
    context are not examined then, so they can never delay or change one. Without a context a hold is returned as
    it is. With one, plan_tactic decides and its label is kept so the effect can be measured; a tactic acts only
    when its switch is on, and a label does not show that the tactic helps (FR-011). layout_prediction is reserved
    for confirmed layout predictions (T051), which do not exist yet: only None is accepted, so planning uses the
    visible facts alone.
    """
    # tactics imports this module, so it is imported only when called
    from formula_e_agent.strategy import tactics

    if layout_prediction is not None:
        raise ValueError("Layout predictions are not available until route-layout repeatability is confirmed.")
    if (tactic_facts is None) != (tactic_settings is None):
        raise ValueError("Tactic facts and tactic settings must be supplied together.")
    avoidance = plan_avoidance(
        observation,
        horizon_seconds=horizon_seconds,
        lane_change_seconds=lane_change_seconds,
        jump_response_seconds=jump_response_seconds,
        safety_margin_seconds=safety_margin_seconds,
    )
    if avoidance.action == "hold" and tactic_facts is not None and tactic_settings is not None:
        return tactics.plan_tactic(observation, avoidance, tactic_facts, tactic_settings)
    label = "avoid" if avoidance.action in ("lane_up", "lane_down", "jump") else "none"
    return tactics.TacticDecision(label, avoidance.action, avoidance.reason)
