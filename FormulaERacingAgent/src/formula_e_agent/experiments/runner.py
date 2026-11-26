from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal
from itertools import product
import json
import math
import re
import sqlite3
from typing import Literal, Protocol
from uuid import uuid4

from formula_e_agent.persistence.repository import (
    PolicyEvaluationSnapshot,
    SetupMeasurement,
    insert_policy_evaluation_snapshot,
    load_car_configuration,
    load_setup_evaluation,
    save_setup_measurements,
)


ACCELERATION_TEST = "0-180 km/h"
TOP_SPEED_TEST = "Steady top speed"
CHARGE_USE_TEST = "Clear-air charge use"
CONTROLLED_TESTS = {
    ACCELERATION_TEST: ("acceleration", "s"),
    TOP_SPEED_TEST: ("cruise", "km/h"),
    CHARGE_USE_TEST: ("cruise", "J/m"),
}
_MEASUREMENT_VALUE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s+(\S+)")


@dataclass(frozen=True)
class SetupOptions:
    power_delivery: Sequence[str]
    aerodynamics: Sequence[str]
    tyres_and_chassis: Sequence[str]


@dataclass(frozen=True)
class SetupCombination:
    power_delivery: str
    aerodynamics: str
    tyres_and_chassis: str


@dataclass(frozen=True)
class SetupCombinationCoverage:
    observed: tuple[SetupCombination, ...]
    unobserved: tuple[SetupCombination, ...]


@dataclass(frozen=True)
class ExperimentProposal:
    combination: SetupCombination
    changed_dimension: str
    original_value: str
    candidate_value: str
    retest_reason: str | None


@dataclass(frozen=True)
class ExperimentSelection:
    proposed: tuple[ExperimentProposal, ...]
    skipped: tuple[SetupCombination, ...]


@dataclass(frozen=True)
class ControlledMeasurement:
    test_name: str
    raw_text: str | None
    role: Literal["fitted", "candidate"]
    development_preview: bool | None
    category: str | None
    value: Decimal | None
    unit: str | None
    issue: str | None


@dataclass(frozen=True)
class MeasurementRecordResult:
    recorded_count: int
    unrecorded: tuple[ControlledMeasurement, ...]


@dataclass(frozen=True)
class CandidateObservation:
    combination: SetupCombination
    measurements: tuple[ControlledMeasurement, ...]


@dataclass(frozen=True)
class SetupEvaluationResult:
    original: SetupCombination
    observations: tuple[CandidateObservation, ...]
    restoration_verified: bool


class SetupRestorationError(RuntimeError):
    pass


@dataclass(frozen=True)
class RankedRace:
    race_id: str
    configuration_id: str
    policy_version_id: str | None
    distance_completed: float
    duration_seconds: float
    target_distance: float
    end_reason: str


@dataclass(frozen=True)
class ExcludedRace:
    race_id: str
    reason: str


@dataclass(frozen=True)
class RaceRanking:
    ranked: tuple[RankedRace, ...]
    excluded: tuple[ExcludedRace, ...]
    fastest_full_route: RankedRace | None


@dataclass(frozen=True)
class PolicyEvaluation:
    policy_version_id: str
    configuration_id: str
    attempt_ids: tuple[str, ...]
    started_attempts: int
    unknown_start_attempts: int
    clean_runs: int
    clean_run_rate: float | None
    ranking: RaceRanking


_RACE_FIELDS = """race_id, configuration_id, policy_version_id, status, end_reason,
                  started_at, ended_at, game_verified, hits_taken, distance_completed,
                  duration_seconds, target_distance"""


def _race_timestamp(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def rank_recorded_races(
    connection: sqlite3.Connection,
    *,
    configuration_id: str | None = None,
    policy_version_id: str | None = None,
) -> RaceRanking:
    """Rank recorded clean verified results, without mixing route targets."""
    for identifier in (configuration_id, policy_version_id):
        if identifier is not None and (not isinstance(identifier, str) or not identifier.strip()):
            raise ValueError("Ranking filters must be nonempty identifiers.")
    rows = connection.execute(
        f"""SELECT {_RACE_FIELDS} FROM races
           WHERE (? IS NULL OR configuration_id = ?)
             AND (? IS NULL OR policy_version_id = ?)""",
        (configuration_id, configuration_id, policy_version_id, policy_version_id),
    ).fetchall()
    return _rank_race_rows(rows)


def _rank_race_rows(rows: Sequence[sqlite3.Row]) -> RaceRanking:
    ranked: list[RankedRace] = []
    excluded: list[ExcludedRace] = []
    for row in rows:
        started = _race_timestamp(row["started_at"])
        ended = _race_timestamp(row["ended_at"])
        if row["status"] != "ended" or row["end_reason"] not in ("charge_empty", "reached_cambridge"):
            reason = "not a qualifying ended race"
        elif (
            started is None or ended is None
            or (started.utcoffset() is None) != (ended.utcoffset() is None)
            or ended < started
        ):
            reason = "race start or end time unavailable or invalid"
        elif row["game_verified"] != 1:
            reason = "game verification missing"
        elif row["hits_taken"] != 0:
            reason = "hits recorded or unknown"
        elif any(
            not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
            for value in (row["distance_completed"], row["duration_seconds"], row["target_distance"])
        ) or row["duration_seconds"] == 0 or row["target_distance"] == 0:
            reason = "distance, time or target unavailable or invalid"
        elif row["end_reason"] == "reached_cambridge" and row["distance_completed"] < row["target_distance"]:
            reason = "full-route distance below target"
        else:
            ranked.append(RankedRace(
                row["race_id"], row["configuration_id"], row["policy_version_id"],
                row["distance_completed"], row["duration_seconds"], row["target_distance"],
                row["end_reason"],
            ))
            continue
        excluded.append(ExcludedRace(row["race_id"], reason))
    if len({race.target_distance for race in ranked}) > 1:
        raise ValueError("Cannot compare races with different target distances.")
    ranked.sort(key=lambda race: (-race.distance_completed, race.duration_seconds, race.race_id))
    excluded.sort(key=lambda race: race.race_id)
    finishes = (race for race in ranked if race.end_reason == "reached_cambridge")
    fastest = min(finishes, key=lambda race: (race.duration_seconds, race.race_id), default=None)
    return RaceRanking(tuple(ranked), tuple(excluded), fastest)


def evaluate_policy_attempts(
    connection: sqlite3.Connection,
    policy_version_id: str,
    configuration_id: str,
    attempt_ids: Sequence[str],
) -> PolicyEvaluation:
    """Evaluate an explicitly selected set, counting every known started attempt."""
    for identifier in (policy_version_id, configuration_id):
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("Policy and configuration identifiers are required.")
    if isinstance(attempt_ids, (str, bytes)) or any(
        not isinstance(identifier, str) or not identifier.strip() for identifier in attempt_ids
    ):
        raise ValueError("Attempt identifiers must be a sequence of nonempty strings.")
    if len(set(attempt_ids)) != len(attempt_ids):
        raise ValueError("Attempt identifiers must be unique.")
    if connection.execute(
        "SELECT 1 FROM policy_versions WHERE policy_version_id = ?", (policy_version_id,)
    ).fetchone() is None:
        raise LookupError(f"Policy version not found: {policy_version_id}")
    if connection.execute(
        "SELECT 1 FROM car_configurations WHERE configuration_id = ?", (configuration_id,)
    ).fetchone() is None:
        raise LookupError(f"Configuration not found: {configuration_id}")
    rows = connection.execute(
        f"""SELECT {_RACE_FIELDS} FROM races
            WHERE policy_version_id = ? AND configuration_id = ?""",
        (policy_version_id, configuration_id),
    ).fetchall()
    by_id = {row["race_id"]: row for row in rows}
    if not set(attempt_ids).issubset(by_id):
        raise ValueError("An attempt is missing or belongs to a different policy or configuration.")
    selected_ids = tuple(sorted(attempt_ids))
    selected = [by_id[identifier] for identifier in selected_ids]
    targets = [row["target_distance"] for row in selected]
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0 for value in targets):
        raise ValueError("An attempt has an invalid target distance.")
    if len(set(targets)) > 1:
        raise ValueError("Cannot evaluate attempts with different target distances.")
    ranking = _rank_race_rows(selected)
    started = sum(_race_timestamp(row["started_at"]) is not None for row in selected)
    unknown = len(selected) - started
    clean = len(ranking.ranked)
    rate = clean / started if started and not unknown else None
    return PolicyEvaluation(
        policy_version_id, configuration_id, selected_ids, started, unknown, clean, rate, ranking
    )


def record_policy_evaluation(
    connection: sqlite3.Connection,
    policy_version_id: str,
    configuration_id: str,
    attempt_ids: Sequence[str],
    *,
    snapshot_id: str,
    created_at: str,
) -> PolicyEvaluationSnapshot:
    """Persist the selected evidence and evaluation as a point-in-time snapshot."""
    if not isinstance(snapshot_id, str) or not snapshot_id.strip():
        raise ValueError("Snapshot identifier must be nonempty.")
    try:
        timestamp = datetime.fromisoformat(created_at)
    except (TypeError, ValueError) as error:
        raise ValueError("Snapshot creation time must be an ISO timestamp with timezone.") from error
    if timestamp.utcoffset() is None:
        raise ValueError("Snapshot creation time must include a timezone.")
    timestamp = timestamp.astimezone(timezone.utc)
    connection.execute("SAVEPOINT policy_snapshot")
    try:
        evaluation = evaluate_policy_attempts(
            connection, policy_version_id, configuration_id, attempt_ids
        )
        rows = connection.execute(
            f"""SELECT {_RACE_FIELDS} FROM races
                WHERE policy_version_id = ? AND configuration_id = ?""",
            (policy_version_id, configuration_id),
        ).fetchall()
        by_id = {row["race_id"]: dict(row) for row in rows}
        evaluation_data = asdict(evaluation)
        evaluation_data = json.loads(json.dumps(evaluation_data, allow_nan=False))
        snapshot = PolicyEvaluationSnapshot(
            snapshot_id=snapshot_id,
            policy_version_id=policy_version_id,
            configuration_id=configuration_id,
            created_at=timestamp.isoformat(timespec="microseconds"),
            method_version="clean-verified-v1",
            evaluation=evaluation_data,
            attempt_evidence=tuple(by_id[identifier] for identifier in evaluation.attempt_ids),
        )
        insert_policy_evaluation_snapshot(connection, snapshot)
    except BaseException:
        connection.execute("ROLLBACK TO SAVEPOINT policy_snapshot")
        connection.execute("RELEASE SAVEPOINT policy_snapshot")
        raise
    connection.execute("RELEASE SAVEPOINT policy_snapshot")
    return snapshot


class _VisibleLocator(Protocol):
    def count(self) -> int: ...

    def nth(self, index: int) -> _VisibleLocator: ...

    def is_visible(self) -> bool: ...

    def inner_text(self, *, timeout: float | None = None) -> str: ...

    def locator(self, selector: str) -> _VisibleLocator: ...


class _SetupPage(Protocol):
    def get_by_role(self, role: Literal["table"]) -> _VisibleLocator: ...


def parse_controlled_measurement(
    test_name: str,
    raw_text: str | None,
    *,
    role: Literal["fitted", "candidate"],
    development_preview: bool | None,
) -> ControlledMeasurement:
    """Parse an observed cell without guessing missing values or provenance."""
    if not isinstance(test_name, str) or not test_name.strip():
        raise ValueError("A visible controlled-test label is required.")
    if role not in ("fitted", "candidate"):
        raise ValueError("Measurement role must be fitted or candidate.")
    if development_preview is not None and type(development_preview) is not bool:
        raise ValueError("Development preview must be true, false or unknown.")
    if raw_text is not None and not isinstance(raw_text, str):
        raise ValueError("Measurement text must be a string or unavailable.")

    test = CONTROLLED_TESTS.get(test_name.strip())
    category = test[0] if test is not None else None
    value = None
    unit = None
    issue = None
    if test is None:
        issue = "unsupported_test"
    elif raw_text is None or raw_text.strip().casefold() in ("", "n/a", "\u2014"):
        issue = "unavailable"
    else:
        match = _MEASUREMENT_VALUE.fullmatch(raw_text.strip())
        if match is None:
            issue = "unsupported_format"
        elif match.group(2) != test[1]:
            issue = "unit_mismatch"
        else:
            value = Decimal(match.group(1))
            unit = match.group(2)
    return ControlledMeasurement(
        test_name=test_name,
        raw_text=raw_text,
        role=role,
        development_preview=development_preview,
        category=category,
        value=value,
        unit=unit,
        issue=issue,
    )


def read_visible_controlled_tests(
    page: _SetupPage,
    *,
    fitted_development_preview: bool | None,
    candidate_development_preview: bool | None,
) -> tuple[ControlledMeasurement, ...]:
    """Read an already-visible comparison table without changing the page."""
    for preview in (fitted_development_preview, candidate_development_preview):
        if preview is not None and type(preview) is not bool:
            raise ValueError("Development preview must be true, false or unknown.")
    tables = page.get_by_role("table")
    matching_tables: list[_VisibleLocator] = []
    for index in range(tables.count()):
        table = tables.nth(index)
        if not table.is_visible():
            continue
        rows = table.locator("tr")
        if rows.count() == 0:
            continue
        header = rows.nth(0)
        if not header.is_visible():
            continue
        cells = header.locator("th, td")
        if cells.count() != 3 or not all(cells.nth(i).is_visible() for i in range(3)):
            continue
        if tuple(cells.nth(i).inner_text().strip() for i in range(3)) == (
            "Controlled measurement", "Fitted", "Candidate"
        ):
            matching_tables.append(table)
    if not matching_tables:
        raise LookupError("No visible controlled measurement table was found.")
    if len(matching_tables) > 1:
        raise ValueError("Found multiple visible controlled measurement tables.")

    rows = matching_tables[0].locator("tr")
    measurements: list[ControlledMeasurement] = []
    for index in range(1, rows.count()):
        row = rows.nth(index)
        if not row.is_visible():
            continue
        cells = row.locator("th, td")
        if cells.count() != 3:
            raise ValueError("A controlled measurement row does not have three cells.")
        if not cells.nth(0).is_visible():
            raise ValueError("A controlled measurement label is not visible.")
        label = cells.nth(0).inner_text().strip()
        columns: tuple[tuple[int, Literal["fitted", "candidate"], bool | None], ...] = (
            (1, "fitted", fitted_development_preview),
            (2, "candidate", candidate_development_preview),
        )
        for column, role, preview in columns:
            cell = cells.nth(column)
            text = cell.inner_text() if cell.is_visible() else None
            measurements.append(parse_controlled_measurement(
                label, text, role=role, development_preview=preview
            ))
    if not measurements:
        raise LookupError("No visible controlled measurement rows were found.")
    return tuple(measurements)


def record_controlled_tests(
    connection: sqlite3.Connection,
    *,
    evaluation_id: str,
    fitted_configuration_id: str,
    candidate_configuration_id: str,
    observed_at: str,
    measurements: Sequence[ControlledMeasurement],
) -> MeasurementRecordResult:
    """Persist recognized cells atomically and return unavailable observations."""
    if not isinstance(observed_at, str) or not observed_at.strip():
        raise ValueError("A measurement observation time is required.")
    load_setup_evaluation(connection, evaluation_id)
    load_car_configuration(connection, fitted_configuration_id)
    load_car_configuration(connection, candidate_configuration_id)
    records: list[SetupMeasurement] = []
    unrecorded: list[ControlledMeasurement] = []
    for measurement in measurements:
        parsed = parse_controlled_measurement(
            measurement.test_name, measurement.raw_text,
            role=measurement.role, development_preview=measurement.development_preview,
        )
        if parsed != measurement:
            raise ValueError("Controlled measurement does not match its visible text.")
        if measurement.issue is not None:
            unrecorded.append(measurement)
            continue
        if measurement.value is None or measurement.unit is None or measurement.category is None:
            raise ValueError("Controlled measurement is missing a parsed value, unit or category.")
        value = float(measurement.value)
        if not math.isfinite(value) or Decimal(str(value)) != measurement.value:
            raise ValueError("Controlled measurement cannot be stored without changing its value.")
        configuration_id = (
            fitted_configuration_id if measurement.role == "fitted" else candidate_configuration_id
        )
        records.append(SetupMeasurement(
            measurement_id=str(uuid4()),
            evaluation_id=evaluation_id,
            configuration_id=configuration_id,
            observed_at=observed_at,
            test_name=measurement.test_name,
            value=value,
            unit=measurement.unit,
            category=measurement.category,
            setup_role=measurement.role,
            raw_text=measurement.raw_text,
            development_preview=measurement.development_preview,
        ))
    save_setup_measurements(connection, records)
    return MeasurementRecordResult(len(records), tuple(unrecorded))


def _validated_options(name: str, values: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, Sequence) or not values:
        raise ValueError(f"{name} must contain observed option labels.")
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{name} contains a missing or invalid option label.")
    labels = tuple(value.strip() for value in values)
    if len({label.casefold() for label in labels}) != len(labels):
        raise ValueError(f"{name} contains duplicate option labels.")
    return labels


def enumerate_setup_combinations(options: SetupOptions) -> tuple[SetupCombination, ...]:
    """Enumerate supplied free setup options without inferring unseen choices."""
    power = _validated_options("power_delivery", options.power_delivery)
    aero = _validated_options("aerodynamics", options.aerodynamics)
    tyres = _validated_options("tyres_and_chassis", options.tyres_and_chassis)
    return tuple(SetupCombination(*choice) for choice in product(power, aero, tyres))


def setup_combination_coverage(
    options: SetupOptions, observed: Sequence[SetupCombination]
) -> SetupCombinationCoverage:
    """Report configurations seen, not whether their measurements are complete."""
    matrix = enumerate_setup_combinations(options)
    allowed = set(matrix)
    seen: set[SetupCombination] = set()
    for combination in observed:
        if not isinstance(combination, SetupCombination) or any(
            not isinstance(value, str)
            for value in (
                combination.power_delivery,
                combination.aerodynamics,
                combination.tyres_and_chassis,
            )
        ):
            raise ValueError("An observed setup combination is invalid.")
        if combination not in allowed:
            raise ValueError("An observed setup combination is outside the supplied option matrix.")
        seen.add(combination)
    return SetupCombinationCoverage(
        observed=tuple(combination for combination in matrix if combination in seen),
        unobserved=tuple(combination for combination in matrix if combination not in seen),
    )


def select_single_variable_experiments(
    options: SetupOptions,
    original: SetupCombination,
    *,
    poor_combinations: Sequence[SetupCombination] = (),
    retest_reasons: Mapping[SetupCombination, str] | None = None,
) -> ExperimentSelection:
    """Propose single-dimension changes; poor classifications are caller-supplied."""
    matrix = enumerate_setup_combinations(options)
    if original not in matrix:
        raise ValueError("The original fitted setup is outside the supplied option matrix.")
    dimensions = ("power_delivery", "aerodynamics", "tyres_and_chassis")
    candidates: list[ExperimentProposal] = []
    for combination in matrix:
        changed = [
            field for field in dimensions
            if getattr(combination, field) != getattr(original, field)
        ]
        if len(changed) == 1:
            field = changed[0]
            candidates.append(ExperimentProposal(
                combination, field, getattr(original, field), getattr(combination, field), None
            ))
    allowed = {candidate.combination for candidate in candidates}
    if any(not isinstance(item, SetupCombination) or item not in allowed for item in poor_combinations):
        raise ValueError("Poor setups must be single-variable candidates in the supplied matrix.")
    poor = set(poor_combinations)
    reasons = {} if retest_reasons is None else retest_reasons
    if any(item not in poor for item in reasons):
        raise ValueError("Retest reasons must refer to a poor single-variable setup.")
    if any(not isinstance(reason, str) or not reason.strip() for reason in reasons.values()):
        raise ValueError("Each retest reason must be nonempty.")
    proposed = tuple(
        ExperimentProposal(
            item.combination, item.changed_dimension, item.original_value,
            item.candidate_value, reasons.get(item.combination),
        )
        for item in candidates
        if item.combination not in poor or item.combination in reasons
    )
    skipped = tuple(item.combination for item in candidates if item.combination in poor and item.combination not in reasons)
    return ExperimentSelection(proposed, skipped)


class SetupEvaluationAdapter(Protocol):
    def read_fitted(self) -> SetupCombination: ...

    def preview(self, combination: SetupCombination) -> None: ...

    def read_candidate(self) -> SetupCombination: ...

    def apply_free_setup(self, combination: SetupCombination) -> None: ...

    def read_measurements(self) -> tuple[ControlledMeasurement, ...]: ...


def evaluate_setup_candidates(
    adapter: SetupEvaluationAdapter,
    options: SetupOptions,
    candidates: Sequence[SetupCombination],
    *,
    mode: Literal["verified_preview", "temporary_saved"],
    approve: Callable[[SetupCombination, tuple[SetupCombination, ...]], bool | None] | None = None,
) -> SetupEvaluationResult:
    """Evaluate through an injected adapter; no live game adapter is provided."""
    if mode not in ("verified_preview", "temporary_saved"):
        raise ValueError("Setup evaluation mode is invalid.")
    if not candidates:
        raise ValueError("At least one candidate setup is required.")
    matrix = enumerate_setup_combinations(options)
    setup_combination_coverage(options, candidates)
    if len(set(candidates)) != len(candidates):
        raise ValueError("Candidate setups must be unique.")
    original = adapter.read_fitted()
    if original not in matrix:
        raise ValueError("The original fitted setup is unavailable or outside the observed matrix.")
    selected = tuple(candidates)
    if mode == "temporary_saved" and (approve is None or approve(original, selected) is not True):
        raise PermissionError("Temporary saved setup changes require explicit owner approval.")
    if adapter.read_fitted() != original:
        raise SetupRestorationError("The fitted setup changed before evaluation; owner intervention is required.")

    observations: list[CandidateObservation] = []
    expected_fitted = original
    restoration_allowed = True
    applying = False
    try:
        for candidate in selected:
            if adapter.read_fitted() != expected_fitted:
                restoration_allowed = False
                raise SetupRestorationError("The fitted setup changed unexpectedly; owner intervention is required.")
            if mode == "verified_preview":
                adapter.preview(candidate)
                if adapter.read_fitted() != original:
                    raise SetupRestorationError("Preview changed the fitted setup; owner intervention is required.")
                if adapter.read_candidate() != candidate:
                    raise ValueError("The visible candidate does not match the requested setup.")
            else:
                applying = True
                adapter.apply_free_setup(candidate)
                if adapter.read_fitted() != candidate:
                    raise ValueError("The fitted setup does not match the requested candidate.")
                expected_fitted = candidate
                applying = False
            measurements = adapter.read_measurements()
            if not isinstance(measurements, tuple) or not all(
                isinstance(item, ControlledMeasurement) for item in measurements
            ):
                raise ValueError("The setup measurements are unavailable or invalid.")
            if adapter.read_fitted() != expected_fitted:
                restoration_allowed = False
                raise SetupRestorationError("The fitted setup changed unexpectedly; owner intervention is required.")
            if mode == "verified_preview" and adapter.read_candidate() != candidate:
                raise ValueError("The visible candidate changed during measurement.")
            observations.append(CandidateObservation(candidate, measurements))
    finally:
        if mode == "temporary_saved" and restoration_allowed:
            if not applying and adapter.read_fitted() != expected_fitted:
                raise SetupRestorationError("The fitted setup changed unexpectedly; owner intervention is required.")
            adapter.apply_free_setup(original)
            if adapter.read_fitted() != original:
                raise SetupRestorationError("Original fitted setup restoration could not be verified.")
        elif mode == "verified_preview" and adapter.read_fitted() != original:
            raise SetupRestorationError("Preview changed the fitted setup; owner intervention is required.")
    return SetupEvaluationResult(original, tuple(observations), True)
