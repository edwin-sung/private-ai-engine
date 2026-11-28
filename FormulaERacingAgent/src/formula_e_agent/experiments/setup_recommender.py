from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from formula_e_agent.experiments.runner import (
    ACCELERATION_TEST,
    CHARGE_USE_TEST,
    CONTROLLED_TESTS,
    TOP_SPEED_TEST,
)
from formula_e_agent.persistence.repository import CarConfiguration, SetupEvaluation, SetupMeasurement


_DEVELOPMENT_CATEGORIES = ("Pace", "Range", "Regen", "Slipstream", "Resilience")


@dataclass(frozen=True)
class SetupCandidate:
    configuration_id: str
    acceleration_seconds: float
    top_speed_km_h: float
    charge_j_per_m: float


@dataclass(frozen=True)
class ExcludedSetup:
    configuration_id: str
    reason: str


@dataclass(frozen=True)
class IgnoredMeasurement:
    measurement_id: str
    reason: str


@dataclass(frozen=True)
class SetupComparison:
    evaluation_id: str
    frontier: tuple[SetupCandidate, ...]
    dominated: tuple[SetupCandidate, ...]
    excluded: tuple[ExcludedSetup, ...]
    ignored: tuple[IgnoredMeasurement, ...]
    explanation: str


def _dominates(left: SetupCandidate, right: SetupCandidate) -> bool:
    no_worse = (
        left.acceleration_seconds <= right.acceleration_seconds
        and left.top_speed_km_h >= right.top_speed_km_h
        and left.charge_j_per_m <= right.charge_j_per_m
    )
    strictly_better = (
        left.acceleration_seconds < right.acceleration_seconds
        or left.top_speed_km_h > right.top_speed_km_h
        or left.charge_j_per_m < right.charge_j_per_m
    )
    return no_worse and strictly_better


def _development_levels(configuration: CarConfiguration) -> tuple[int, ...] | None:
    levels = configuration.component_settings.get("development_levels")
    if not isinstance(levels, dict) or set(levels) != set(_DEVELOPMENT_CATEGORIES):
        return None
    values = tuple(levels[name] for name in _DEVELOPMENT_CATEGORIES)
    if any(type(value) is not int or value < 0 for value in values):
        return None
    return values


def compare_setups(
    measurements: Sequence[SetupMeasurement],
    *,
    evaluation: SetupEvaluation,
    original_configuration: CarConfiguration,
    configurations: Sequence[CarConfiguration],
) -> SetupComparison:
    """Compare supplied fitted-development tests without predicting race outcomes."""
    if not measurements:
        raise ValueError("At least one setup measurement is required.")
    evaluation_id = evaluation.evaluation_id
    if any(item.evaluation_id != evaluation_id for item in measurements):
        raise ValueError("Measurements must belong to one setup evaluation.")
    records: dict[str, SetupMeasurement] = {}
    for measurement in measurements:
        previous = records.get(measurement.measurement_id)
        if previous is not None and previous != measurement:
            raise ValueError("Conflicting records for a setup measurement.")
        records[measurement.measurement_id] = measurement
    if original_configuration.configuration_id != evaluation.original_configuration_id:
        raise ValueError("Original configuration does not match the setup evaluation.")
    configs: dict[str, CarConfiguration] = {}
    for configuration in configurations:
        previous = configs.get(configuration.configuration_id)
        if previous is not None and previous != configuration:
            raise ValueError("Conflicting records for a setup configuration.")
        if (
            configuration.configuration_id == original_configuration.configuration_id
            and configuration != original_configuration
        ):
            raise ValueError("Conflicting records for the original configuration.")
        configs[configuration.configuration_id] = configuration
    original_levels = _development_levels(original_configuration)

    grouped: dict[str, dict[str, set[float]]] = {}
    ignored: list[IgnoredMeasurement] = []
    for measurement in measurements:
        tests = grouped.setdefault(measurement.configuration_id, {})
        test = CONTROLLED_TESTS.get(measurement.test_name)
        if measurement.development_preview is None:
            reason = "development preview status unknown"
        elif measurement.development_preview is not False:
            reason = "unfitted development preview"
        elif test is None:
            reason = "unsupported controlled test"
        elif (measurement.category, measurement.unit) != test:
            reason = "unit or category mismatch"
        elif measurement.setup_role not in ("fitted", "candidate"):
            reason = "unknown setup role"
        elif (
            isinstance(measurement.value, bool)
            or not isinstance(measurement.value, (int, float))
            or not math.isfinite(measurement.value)
            or measurement.value < 0
        ):
            reason = "invalid measurement value"
        else:
            tests.setdefault(measurement.test_name, set()).add(measurement.value)
            continue
        ignored.append(IgnoredMeasurement(measurement.measurement_id, reason))

    candidates: list[SetupCandidate] = []
    excluded: list[ExcludedSetup] = []
    for configuration_id, tests in sorted(grouped.items()):
        configuration = configs.get(configuration_id)
        if original_levels is None:
            excluded.append(ExcludedSetup(configuration_id, "original development levels unknown"))
            continue
        if configuration is None:
            excluded.append(ExcludedSetup(configuration_id, "configuration evidence missing"))
            continue
        levels = _development_levels(configuration)
        if levels is None:
            excluded.append(ExcludedSetup(configuration_id, "development levels unknown"))
            continue
        if levels != original_levels:
            excluded.append(ExcludedSetup(configuration_id, "development levels differ from original"))
            continue
        missing = [name for name in CONTROLLED_TESTS if not tests.get(name)]
        conflicting = [name for name in CONTROLLED_TESTS if len(tests.get(name, set())) > 1]
        if missing or conflicting:
            reasons = []
            if missing:
                reasons.append("missing: " + ", ".join(missing))
            if conflicting:
                reasons.append("conflicting: " + ", ".join(conflicting))
            excluded.append(ExcludedSetup(configuration_id, "; ".join(reasons)))
            continue
        candidates.append(SetupCandidate(
            configuration_id=configuration_id,
            acceleration_seconds=next(iter(tests[ACCELERATION_TEST])),
            top_speed_km_h=next(iter(tests[TOP_SPEED_TEST])),
            charge_j_per_m=next(iter(tests[CHARGE_USE_TEST])),
        ))

    frontier = tuple(
        candidate for candidate in candidates
        if not any(_dominates(other, candidate) for other in candidates)
    )
    dominated = tuple(candidate for candidate in candidates if candidate not in frontier)
    return SetupComparison(
        evaluation_id=evaluation_id,
        frontier=frontier,
        dominated=dominated,
        excluded=tuple(excluded),
        ignored=tuple(ignored),
        explanation=(
            "Provisional Pareto comparison: lower acceleration time and clear-air charge use "
            "and higher steady top speed are preferred. Incomparable setups remain on the frontier. "
            "Only supplied configurations with the original fitted development levels are compared. "
            "Tow, strip, impact and lane-change effects are not compared. Controlled tests are not "
            "predictions of race distance or verified race outcomes."
        ),
    )
