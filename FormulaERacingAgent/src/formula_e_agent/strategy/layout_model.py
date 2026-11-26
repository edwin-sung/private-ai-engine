from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass

from formula_e_agent.persistence.repository import (
    RoadFeatureObservation,
    load_road_feature_observations,
)


@dataclass(frozen=True)
class ObservationPair:
    first: RoadFeatureObservation
    second: RoadFeatureObservation


@dataclass(frozen=True)
class LayoutComparison:
    matches: tuple[ObservationPair, ...]
    unmatched_first: tuple[RoadFeatureObservation, ...]
    unmatched_second: tuple[RoadFeatureObservation, ...]
    ambiguous_first: tuple[RoadFeatureObservation, ...]
    ambiguous_second: tuple[RoadFeatureObservation, ...]
    unusable_first: tuple[RoadFeatureObservation, ...]
    unusable_second: tuple[RoadFeatureObservation, ...]


def compare_recorded_layouts(
    connection: sqlite3.Connection,
    first_race_id: str,
    second_race_id: str,
    *,
    tolerance_km: float,
) -> LayoutComparison:
    """Compare stored observations; matches do not establish repeatability or lane safety."""
    if any(not isinstance(value, str) or not value.strip() for value in (first_race_id, second_race_id)):
        raise ValueError("Race identifiers must be nonempty.")
    if first_race_id == second_race_id:
        raise ValueError("Layout comparison requires distinct races.")
    if (
        isinstance(tolerance_km, bool) or not isinstance(tolerance_km, (int, float))
        or not math.isfinite(tolerance_km) or tolerance_km <= 0
    ):
        raise ValueError("Distance tolerance must be positive and finite.")
    connection.execute("SAVEPOINT compare_recorded_layouts")
    try:
        targets = []
        for race_id in (first_race_id, second_race_id):
            row = connection.execute(
                "SELECT target_distance FROM races WHERE race_id = ?", (race_id,)
            ).fetchone()
            if row is None:
                raise LookupError(f"Race not found: {race_id}")
            target = row["target_distance"]
            if not isinstance(target, (int, float)) or not math.isfinite(target) or target <= 0:
                raise ValueError("Race target distance must be positive and finite.")
            targets.append(target)
        if targets[0] != targets[1]:
            raise ValueError("Race target distances must match.")
        first = load_road_feature_observations(connection, first_race_id)
        second = load_road_feature_observations(connection, second_race_id)
        if any(
            not isinstance(item.route_distance, (int, float))
            or not math.isfinite(item.route_distance)
            or item.route_distance < 0
            or (item.lane is not None and (type(item.lane) is not int or item.lane not in (1, 2, 3)))
            for item in (*first, *second)
        ):
            raise ValueError("A stored road-feature observation has an invalid distance or lane.")
    except BaseException:
        connection.execute("ROLLBACK TO SAVEPOINT compare_recorded_layouts")
        connection.execute("RELEASE SAVEPOINT compare_recorded_layouts")
        raise
    connection.execute("RELEASE SAVEPOINT compare_recorded_layouts")

    eligible_first = tuple(item for item in first if item.lane is not None)
    eligible_second = tuple(item for item in second if item.lane is not None)
    candidates = [
        [
            index for index, other in enumerate(eligible_second)
            if item.kind == other.kind and item.lane == other.lane
            and abs(item.route_distance - other.route_distance) <= tolerance_km
        ]
        for item in eligible_first
    ]
    reverse = [[] for _ in eligible_second]
    for index, matches in enumerate(candidates):
        for other_index in matches:
            reverse[other_index].append(index)
    matches = tuple(
        ObservationPair(item, eligible_second[indices[0]])
        for item, indices in zip(eligible_first, candidates)
        if len(indices) == 1 and len(reverse[indices[0]]) == 1
    )
    return LayoutComparison(
        matches=matches,
        unmatched_first=tuple(item for item, indices in zip(eligible_first, candidates) if not indices),
        unmatched_second=tuple(item for item, indices in zip(eligible_second, reverse) if not indices),
        ambiguous_first=tuple(
            item for item, indices in zip(eligible_first, candidates)
            if indices and (len(indices) != 1 or len(reverse[indices[0]]) != 1)
        ),
        ambiguous_second=tuple(
            item for item, indices in zip(eligible_second, reverse)
            if indices and (len(indices) != 1 or len(candidates[indices[0]]) != 1)
        ),
        unusable_first=tuple(item for item in first if item.lane is None),
        unusable_second=tuple(item for item in second if item.lane is None),
    )
