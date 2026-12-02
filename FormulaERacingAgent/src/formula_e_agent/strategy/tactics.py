"""Owner-guided driving tactics, evaluated only when the no-hit rule has nothing to do.

Every tactic is off until switched on, acts only on confirmed facts and labels its decision so the effect can be
measured from recorded runs (FR-011). Nothing here claims that a tactic helps.

Not modelled: the owner's "vault" (a jump beside a rival car with a quick move into its lane and back, never over a
car from behind). His runs show when the popup appears, not what triggers it, so no decision is based on it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import astuple, dataclass, field
from typing import Literal

from formula_e_agent.strategy.planner import (
    ApproachingHazard,
    LaneForecast,
    PlannerDecision,
    PlannerObservation,
)

Tactic = Literal[
    "avoid", "ride_trail", "wait_for_strip", "late_lane_change",
    "jump_lane_change", "tow_lane_change", "none",
]
LaneChangeStyle = Literal["jump", "tow"]

_LANES = (1, 2, 3)
_STYLES = ("jump", "tow")
_ACTIONS = ("hold", "lane_up", "lane_down", "jump", "stop")


@dataclass(frozen=True)
class TacticSwitches:
    ride_trail: bool = False
    wait_for_strip: bool = False
    late_lane_change: bool = False
    jump_lane_change: bool = False
    tow_lane_change: bool = False


@dataclass(frozen=True)
class StripAhead:
    """The next uncollected green strip. A negative centre time means the strip has already passed."""

    lane: int
    seconds_to_centre: float | None
    length_seconds: float | None


@dataclass(frozen=True)
class TrailState:
    """drafting is None when the tow indicator could not be read."""

    drafting: bool | None
    tow_seconds_left: float | None = None


@dataclass(frozen=True)
class TacticFacts:
    strip: StripAhead | None
    trail: TrailState
    speed_kmh: float | None
    aerodynamics: str | None


@dataclass(frozen=True)
class OwnerTiming:
    """How long before the strip centre the owner pressed the lane key, for speeds in [min_kmh, max_kmh)."""

    min_kmh: float
    max_kmh: float | None
    samples: int
    lead_seconds: float


@dataclass(frozen=True)
class TacticSettings:
    lane_change_seconds: float
    decision_interval_seconds: float
    safety_margin_seconds: float
    switches: TacticSwitches = field(default_factory=TacticSwitches)
    owner_timings: tuple[OwnerTiming, ...] = ()
    min_owner_samples: int = 5
    lane_change_styles: Mapping[str, str] = field(default_factory=dict)
    jump_air_seconds: float | None = None
    jump_lane_key_delay_seconds: float | None = None


@dataclass(frozen=True)
class ScheduledKey:
    action: Literal["lane_up", "lane_down", "jump"]
    delay_seconds: float


@dataclass(frozen=True)
class TacticDecision:
    tactic: Tactic
    action: Literal["hold", "lane_up", "lane_down", "jump", "stop"]
    reason: str
    then: tuple[ScheduledKey, ...] = ()


@dataclass(frozen=True)
class StyleResult:
    """Recorded outcome of one lane-change style under one aerodynamics option; supply clean verified runs only."""

    aerodynamics: str
    style: LaneChangeStyle
    runs: int
    mean_distance_km: float
    mean_time_s: float | None = None


def _number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _positive(value: object) -> bool:
    return _number(value) and value > 0


def _non_negative(value: object) -> bool:
    return _number(value) and value >= 0


def _count(value: object, *, minimum: int) -> bool:
    return type(value) is int and value >= minimum


def _check_owner_timings(timings: object, min_samples: object) -> None:
    if not _count(min_samples, minimum=1):
        raise ValueError("The minimum owner sample count must be a positive integer.")
    if not isinstance(timings, tuple) or any(
        not isinstance(band, OwnerTiming)
        or not _non_negative(band.min_kmh)
        or (band.max_kmh is not None and (not _number(band.max_kmh) or band.max_kmh <= band.min_kmh))
        or not _count(band.samples, minimum=0)
        or not _positive(band.lead_seconds)
        for band in timings
    ):
        raise ValueError("Owner timing bands are invalid.")
    ordered = sorted(timings, key=lambda band: band.min_kmh)
    if any(lower.max_kmh is None or lower.max_kmh > upper.min_kmh for lower, upper in zip(ordered, ordered[1:])):
        raise ValueError("Owner timing bands must not overlap.")


def owner_late_lead_seconds(
    speed_kmh: float | None, timings: tuple[OwnerTiming, ...], *, min_samples: int
) -> float | None:
    """The owner's measured lane-key lead for this speed, or None when unknown or measured too few times."""
    _check_owner_timings(timings, min_samples)
    if speed_kmh is None:
        return None
    if not _non_negative(speed_kmh):
        raise ValueError("Speed must be a non-negative finite number.")
    for band in timings:
        if band.min_kmh <= speed_kmh and (band.max_kmh is None or speed_kmh < band.max_kmh):
            return band.lead_seconds if band.samples >= min_samples else None
    return None


def prefer_lane_change_style(
    results: Sequence[StyleResult], aerodynamics: str, *, min_runs: int
) -> LaneChangeStyle | None:
    """The style with the better recorded result for one aerodynamics option, or None when there is no evidence.

    Both styles need at least min_runs recorded runs. Further distance wins, then shorter time; a tie or a missing
    time gives None. This ranks recorded means and is not a significance test.
    """
    if not _count(min_runs, minimum=1) or not isinstance(aerodynamics, str) or not aerodynamics:
        raise ValueError("A style preference needs an aerodynamics option and a positive minimum run count.")
    chosen: dict[str, StyleResult] = {}
    for item in results:
        if (
            not isinstance(item, StyleResult)
            or not isinstance(item.aerodynamics, str)
            or item.style not in _STYLES
            or not _count(item.runs, minimum=0)
            or not _non_negative(item.mean_distance_km)
            or (item.mean_time_s is not None and not _positive(item.mean_time_s))
        ):
            raise ValueError("Style results are invalid.")
        if item.aerodynamics != aerodynamics:
            continue
        if item.style in chosen:
            raise ValueError("Style results must not repeat a style for one aerodynamics option.")
        chosen[item.style] = item
    jump, tow = chosen.get("jump"), chosen.get("tow")
    if jump is None or tow is None or jump.runs < min_runs or tow.runs < min_runs:
        return None
    if jump.mean_distance_km != tow.mean_distance_km:
        return "jump" if jump.mean_distance_km > tow.mean_distance_km else "tow"
    if jump.mean_time_s is None or tow.mean_time_s is None or jump.mean_time_s == tow.mean_time_s:
        return None
    return "jump" if jump.mean_time_s < tow.mean_time_s else "tow"


def _check_settings(settings: TacticSettings) -> None:
    if not isinstance(settings, TacticSettings):
        raise ValueError("Tactic settings are invalid.")
    if not _positive(settings.lane_change_seconds) or not _positive(settings.decision_interval_seconds):
        raise ValueError("Tactic durations must be positive finite numbers.")
    if not _non_negative(settings.safety_margin_seconds):
        raise ValueError("The safety margin must be a non-negative finite number.")
    if not isinstance(settings.switches, TacticSwitches) or any(
        type(value) is not bool for value in astuple(settings.switches)
    ):
        raise ValueError("Tactic switches must be booleans.")
    if any(
        value is not None and not _positive(value)
        for value in (settings.jump_air_seconds, settings.jump_lane_key_delay_seconds)
    ):
        raise ValueError("Jump timings must be positive finite numbers when supplied.")
    styles = settings.lane_change_styles
    if not isinstance(styles, Mapping) or any(
        not isinstance(option, str) or not option or style not in _STYLES for option, style in styles.items()
    ):
        raise ValueError("Lane-change styles must map an aerodynamics option to 'jump' or 'tow'.")
    _check_owner_timings(settings.owner_timings, settings.min_owner_samples)


def _check_observation(observation: PlannerObservation) -> tuple[int | None, dict[int, LaneForecast]]:
    if not isinstance(observation, PlannerObservation):
        raise ValueError("The planner observation is invalid.")
    current = observation.current_lane
    if current is not None and (type(current) is not int or current not in _LANES):
        raise ValueError("Player lane is invalid.")
    if observation.hazard is not None and not isinstance(observation.hazard, ApproachingHazard):
        raise ValueError("Approaching hazard facts are invalid.")
    forecasts = observation.lanes
    if not isinstance(forecasts, tuple) or len(forecasts) != 3 or any(
        not isinstance(item, LaneForecast)
        or type(item.lane) is not int
        or item.lane not in _LANES
        or (item.clear_for_seconds is not None and not _non_negative(item.clear_for_seconds))
        or (item.entry_safe is not None and type(item.entry_safe) is not bool)
        for item in forecasts
    ):
        raise ValueError("Lane forecasts are invalid.")
    lanes = {item.lane: item for item in forecasts}
    if len(lanes) != 3:
        raise ValueError("Lane forecasts must include each lane exactly once.")
    return current, lanes


def _check_facts(facts: TacticFacts) -> None:
    if not isinstance(facts, TacticFacts):
        raise ValueError("Tactic facts are invalid.")
    strip, trail = facts.strip, facts.trail
    if strip is not None and (
        not isinstance(strip, StripAhead)
        or type(strip.lane) is not int
        or strip.lane not in _LANES
        or (strip.seconds_to_centre is not None and not _number(strip.seconds_to_centre))
        or (strip.length_seconds is not None and not _positive(strip.length_seconds))
    ):
        raise ValueError("Strip facts are invalid.")
    if (
        not isinstance(trail, TrailState)
        or (trail.drafting is not None and type(trail.drafting) is not bool)
        or (trail.tow_seconds_left is not None and not _non_negative(trail.tow_seconds_left))
    ):
        raise ValueError("Trail facts are invalid.")
    if facts.speed_kmh is not None and not _non_negative(facts.speed_kmh):
        raise ValueError("Speed must be a non-negative finite number.")
    if facts.aerodynamics is not None and (not isinstance(facts.aerodynamics, str) or not facts.aerodynamics):
        raise ValueError("The aerodynamics option must be a non-empty name.")


@dataclass(frozen=True)
class _Approach:
    current: int
    lanes: dict[int, LaneForecast]
    hazard: ApproachingHazard | None
    strip_lane: int
    centre: float
    half: float
    hold_tactic: Tactic
    settings: TacticSettings

    @property
    def steps(self) -> int:
        return abs(self.strip_lane - self.current)

    @property
    def through_strip(self) -> float:
        return self.centre + self.half + self.settings.safety_margin_seconds

    def hold(self, reason: str) -> TacticDecision:
        return TacticDecision(self.hold_tactic, "hold", reason)

    def clear_for(self, lane: int, seconds: float) -> bool:
        clear = self.lanes[lane].clear_for_seconds
        return clear is not None and clear >= seconds

    def lane_change(self, tactic: Tactic, reason: str) -> TacticDecision:
        step = 1 if self.strip_lane > self.current else -1
        target = self.current + step
        settings = self.settings
        occupied = (
            self.through_strip if target == self.strip_lane
            else self.steps * settings.lane_change_seconds + settings.safety_margin_seconds
        )
        if (
            self.lanes[target].entry_safe is not True
            or not self.clear_for(target, occupied)
            or not self.clear_for(self.strip_lane, self.through_strip)
        ):
            return self.hold("the lane change is not confirmed safe through the strip")
        return TacticDecision(tactic, "lane_down" if step > 0 else "lane_up", reason)


def _jump_assisted(approach: _Approach) -> TacticDecision | None:
    """Jump, then change lane in the air, so the car is back on the ground before the strip starts."""
    settings = approach.settings
    air, delay = settings.jump_air_seconds, settings.jump_lane_key_delay_seconds
    if approach.steps != 1 or air is None or delay is None:
        return None
    margin = settings.safety_margin_seconds
    lead = max(air, delay + settings.lane_change_seconds) + approach.half + margin
    if approach.centre < lead:
        return None
    if approach.centre - settings.decision_interval_seconds >= lead:
        return approach.hold("waiting for the jump-assisted lane-change moment")
    if (
        approach.hazard is not None
        or approach.lanes[approach.strip_lane].entry_safe is not True
        or not approach.clear_for(approach.strip_lane, approach.through_strip)
        or not approach.clear_for(approach.current, delay + margin)
    ):
        return approach.hold("the jump-assisted lane change is not confirmed safe")
    key = "lane_down" if approach.strip_lane > approach.current else "lane_up"
    return TacticDecision(
        "jump_lane_change", "jump", "jump, then change lane in the air to land before the strip",
        (ScheduledKey(key, delay),),
    )


def plan_tactic(
    observation: PlannerObservation,
    avoidance: PlannerDecision,
    facts: TacticFacts,
    settings: TacticSettings,
) -> TacticDecision:
    """Choose a tactic for a moment the no-hit planner has already assessed.

    A non-hold avoidance decision is returned as it is, so tactic facts can never delay avoiding a hit. Otherwise the
    tactics apply in the owner's priority order: ride a confirmed trail, wait in the next strip's lane, then leave the
    trail late enough to take the whole strip. A jump is only ever proposed as a measured, setup-specific lane-change
    style, and never with the strip in the car's lane or one the jump would not land before.
    """
    _check_settings(settings)
    if not isinstance(avoidance, PlannerDecision) or avoidance.action not in _ACTIONS:
        raise ValueError("The avoidance decision is invalid.")
    if avoidance.action != "hold":
        tactic = "avoid" if avoidance.action in ("lane_up", "lane_down", "jump") else "none"
        return TacticDecision(tactic, avoidance.action, avoidance.reason)
    current, lanes = _check_observation(observation)
    if current is None:
        return TacticDecision("none", "stop", "player lane is unknown")
    _check_facts(facts)

    switches = settings.switches
    drafting = facts.trail.drafting is True
    riding = drafting and switches.ride_trail
    hold_tactic: Tactic = "ride_trail" if riding else "none"
    waiting = "riding the trail" if riding else "no tactic is due"

    strip = facts.strip
    if strip is not None and strip.seconds_to_centre is not None and strip.seconds_to_centre < 0:
        strip = None
    if strip is None:
        return TacticDecision(hold_tactic, "hold", waiting)
    if strip.lane == current:
        tactic: Tactic = hold_tactic if riding else ("wait_for_strip" if switches.wait_for_strip else "none")
        return TacticDecision(tactic, "hold", "the strip is in the car's lane: keep the lane and do not jump")
    if strip.seconds_to_centre is None or strip.length_seconds is None:
        return TacticDecision("none", "hold", "strip timing is unknown")

    approach = _Approach(
        current, lanes, observation.hazard, strip.lane, strip.seconds_to_centre,
        strip.length_seconds / 2, hold_tactic, settings,
    )
    if approach.centre < approach.steps * settings.lane_change_seconds + approach.half:
        return approach.hold("too late to reach the strip lane before the strip starts")
    if not drafting:
        if not switches.wait_for_strip:
            return approach.hold(waiting)
        return approach.lane_change("wait_for_strip", "move into the next strip's lane before it arrives")

    style = settings.lane_change_styles.get(facts.aerodynamics)
    physical = (
        approach.steps * settings.lane_change_seconds + approach.half + settings.safety_margin_seconds
    )
    leave: Tactic | None
    if style == "tow" and switches.tow_lane_change:
        leave, lead = "tow_lane_change", physical
    elif switches.late_lane_change:
        owner = owner_late_lead_seconds(
            facts.speed_kmh, settings.owner_timings, min_samples=settings.min_owner_samples
        )
        leave, lead = "late_lane_change", max(physical, owner or 0.0)
    elif switches.wait_for_strip:
        leave, lead = "wait_for_strip", physical
    else:
        leave, lead = None, physical

    interval = settings.decision_interval_seconds
    tow_left = facts.trail.tow_seconds_left
    if leave is not None and tow_left is not None and tow_left - interval < settings.lane_change_seconds:
        return approach.lane_change(leave, "leave the trail as the tow is about to end")
    if style == "jump" and switches.jump_lane_change:
        decision = _jump_assisted(approach)
        if decision is not None:
            return decision
    if leave is not None and approach.centre - interval < lead:
        return approach.lane_change(leave, "leave the trail as late as the strip allows")
    return approach.hold(waiting)
