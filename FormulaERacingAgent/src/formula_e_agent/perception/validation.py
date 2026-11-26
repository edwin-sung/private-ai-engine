from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeGuard


@dataclass(frozen=True)
class MomentObservation:
    player_lane: int | None
    obstacle_lanes: tuple[int, ...] | None
    indicators: tuple[str, ...] | None


@dataclass(frozen=True)
class AnnotatedMoment:
    moment_id: str
    expected_player_lane: int
    expected_obstacle_lanes: tuple[int, ...]
    expected_indicators: tuple[str, ...]
    observed: MomentObservation


@dataclass(frozen=True)
class MomentAccuracy:
    sample_size: int
    correct_moments: int
    incorrect_moments: int
    unknown_moments: int
    accuracy: float
    sample_meets_95_percent: bool
    incorrect_ids: tuple[str, ...]
    unknown_ids: tuple[str, ...]
    obstacle_lane_known_moments: int
    obstacle_lane_misses: int
    obstacle_lane_false_positives: int
    indicator_known_moments: int
    indicator_misses: int
    indicator_false_positives: int


def _lane(value: object) -> TypeGuard[int]:
    return type(value) is int and value in (1, 2, 3)


def _lane_set(value: object) -> TypeGuard[tuple[int, ...]]:
    return (
        isinstance(value, tuple)
        and all(_lane(lane) for lane in value)
        and len(set(value)) == len(value)
    )


def _indicator_set(value: object) -> TypeGuard[tuple[str, ...]]:
    return (
        isinstance(value, tuple)
        and all(isinstance(item, str) and item and item == item.strip() for item in value)
        and len(set(value)) == len(value)
    )


def parse_annotated_moments(data: object) -> tuple[AnnotatedMoment, ...]:
    """Parse the offline JSON format; all expected values must be known."""
    if not isinstance(data, list):
        raise ValueError("The sample must be a JSON array.")
    moments: list[AnnotatedMoment] = []
    fields = {"player_lane", "obstacle_lanes", "indicators"}
    for entry in data:
        if not isinstance(entry, dict) or set(entry) != {"id", "expected", "observed"}:
            raise ValueError("Each moment requires id, expected and observed fields.")
        if not isinstance(entry["id"], str):
            raise ValueError("Moment IDs must be strings.")
        expected, observed = entry["expected"], entry["observed"]
        if (
            not isinstance(expected, dict) or set(expected) != fields
            or not isinstance(observed, dict) or set(observed) != fields
        ):
            raise ValueError("Expected and observed states require player_lane, obstacle_lanes and indicators.")

        def lanes(value: object, *, optional: bool) -> tuple[int, ...] | None:
            if value is None and optional:
                return None
            if not isinstance(value, list):
                raise ValueError("Obstacle lanes must be an array or, for observations, null.")
            result = tuple(value)
            if not _lane_set(result):
                raise ValueError("Obstacle lanes must be unique lane numbers from 1 to 3.")
            return result

        def indicators(value: object, *, optional: bool) -> tuple[str, ...] | None:
            if value is None and optional:
                return None
            if not isinstance(value, list):
                raise ValueError("Indicators must be an array or, for observations, null.")
            result = tuple(value)
            if not _indicator_set(result):
                raise ValueError("Indicators must be unique, nonempty, trimmed strings.")
            return result

        expected_lane = expected["player_lane"]
        observed_lane = observed["player_lane"]
        expected_obstacles = lanes(expected["obstacle_lanes"], optional=False)
        expected_indicators = indicators(expected["indicators"], optional=False)
        if not _lane(expected_lane) or (observed_lane is not None and not _lane(observed_lane)):
            raise ValueError("Player lanes must be 1, 2 or 3, or null for unknown observations.")
        if expected_obstacles is None or expected_indicators is None:
            raise ValueError("Expected obstacle lanes and indicators cannot be unknown.")
        moments.append(AnnotatedMoment(
            moment_id=entry["id"],
            expected_player_lane=expected_lane,
            expected_obstacle_lanes=expected_obstacles,
            expected_indicators=expected_indicators,
            observed=MomentObservation(
                player_lane=observed_lane,
                obstacle_lanes=lanes(observed["obstacle_lanes"], optional=True),
                indicators=indicators(observed["indicators"], optional=True),
            ),
        ))
    return tuple(moments)


def evaluate_moment_accuracy(moments: Sequence[AnnotatedMoment]) -> MomentAccuracy:
    """Score supplied annotations and observations; this does not validate their provenance."""
    if not isinstance(moments, Sequence) or isinstance(moments, (str, bytes)) or not moments:
        raise ValueError("A nonempty sequence of annotated moments is required.")
    seen: set[str] = set()
    correct = 0
    incorrect: list[str] = []
    unknown: list[str] = []
    obstacle_known = obstacle_misses = obstacle_false_positives = 0
    indicator_known = indicator_misses = indicator_false_positives = 0
    for item in moments:
        if (
            not isinstance(item, AnnotatedMoment)
            or not isinstance(item.moment_id, str)
            or not item.moment_id
            or item.moment_id != item.moment_id.strip()
            or item.moment_id in seen
            or not _lane(item.expected_player_lane)
            or not _lane_set(item.expected_obstacle_lanes)
            or not _indicator_set(item.expected_indicators)
            or not isinstance(item.observed, MomentObservation)
        ):
            raise ValueError("A moment annotation is invalid or duplicated.")
        observed = item.observed
        if (
            (observed.player_lane is not None and not _lane(observed.player_lane))
            or (observed.obstacle_lanes is not None and not _lane_set(observed.obstacle_lanes))
            or (observed.indicators is not None and not _indicator_set(observed.indicators))
        ):
            raise ValueError("A moment observation is invalid.")
        seen.add(item.moment_id)
        if observed.obstacle_lanes is not None:
            obstacle_known += 1
            obstacle_misses += len(set(item.expected_obstacle_lanes) - set(observed.obstacle_lanes))
            obstacle_false_positives += len(set(observed.obstacle_lanes) - set(item.expected_obstacle_lanes))
        if observed.indicators is not None:
            indicator_known += 1
            indicator_misses += len(set(item.expected_indicators) - set(observed.indicators))
            indicator_false_positives += len(set(observed.indicators) - set(item.expected_indicators))
        if observed.player_lane is None or observed.obstacle_lanes is None or observed.indicators is None:
            unknown.append(item.moment_id)
        elif (
            observed.player_lane == item.expected_player_lane
            and set(observed.obstacle_lanes) == set(item.expected_obstacle_lanes)
            and set(observed.indicators) == set(item.expected_indicators)
        ):
            correct += 1
        else:
            incorrect.append(item.moment_id)
    total = len(moments)
    return MomentAccuracy(
        sample_size=total,
        correct_moments=correct,
        incorrect_moments=len(incorrect),
        unknown_moments=len(unknown),
        accuracy=correct / total,
        sample_meets_95_percent=correct * 20 >= total * 19,
        incorrect_ids=tuple(incorrect),
        unknown_ids=tuple(unknown),
        obstacle_lane_known_moments=obstacle_known,
        obstacle_lane_misses=obstacle_misses,
        obstacle_lane_false_positives=obstacle_false_positives,
        indicator_known_moments=indicator_known,
        indicator_misses=indicator_misses,
        indicator_false_positives=indicator_false_positives,
    )
