from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from formula_e_agent.perception.game_state import GameCatalogue
from formula_e_agent.persistence.database import parse_consent_timestamp


@dataclass(frozen=True)
class CarConfiguration:
    configuration_id: str
    created_at: str
    component_settings: dict[str, Any]
    energy_settings: dict[str, Any]
    source: str
    notes: str | None = None


@dataclass(frozen=True)
class SetupEvaluation:
    evaluation_id: str
    started_at: str
    original_configuration_id: str
    status: str
    combinations_expected: int
    combinations_observed: int
    restoration_verified: bool
    ended_at: str | None = None
    invalid_reason: str | None = None


@dataclass(frozen=True)
class SetupMeasurement:
    measurement_id: str
    evaluation_id: str
    configuration_id: str
    observed_at: str
    test_name: str
    value: float
    unit: str | None
    category: str
    setup_role: str
    description: str | None = None
    evidence_ref: str | None = None
    raw_text: str | None = None
    development_preview: bool | None = None


@dataclass(frozen=True)
class SetupRecommendation:
    recommendation_id: str
    evaluation_id: str
    configuration_id: str
    created_at: str
    method_version: str
    rationale: str
    status: str
    owner_approved_at: str | None = None
    confirming_race_id: str | None = None


@dataclass(frozen=True)
class ControlConfirmation:
    confirmation_id: str
    run_id: str
    confirmed_at: str
    window_title: str
    window_handle: int
    process_id: int
    executable_path: str
    permitted_keys: tuple[str, ...] = ("Up", "Down", "Space")
    race_id: str | None = None
    released_at: str | None = None
    release_reason: str | None = None


@dataclass(frozen=True)
class PolicyVersion:
    policy_version_id: str
    version: str
    created_at: str
    method: str
    parent_version_id: str | None = None
    training_runs: int = 0
    notes: str | None = None


@dataclass(frozen=True)
class PolicyEvaluationSnapshot:
    snapshot_id: str
    policy_version_id: str
    configuration_id: str
    created_at: str
    method_version: str
    evaluation: dict[str, Any]
    attempt_evidence: tuple[dict[str, Any], ...]


def insert_policy_evaluation_snapshot(
    connection: sqlite3.Connection, snapshot: PolicyEvaluationSnapshot
) -> None:
    connection.execute(
        """INSERT INTO policy_evaluation_snapshots (
               snapshot_id, policy_version_id, configuration_id, created_at, method_version,
               evaluation_json, attempt_evidence_json
           ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            snapshot.snapshot_id, snapshot.policy_version_id, snapshot.configuration_id,
            snapshot.created_at, snapshot.method_version,
            json.dumps(snapshot.evaluation, sort_keys=True, separators=(",", ":"), allow_nan=False),
            json.dumps(snapshot.attempt_evidence, sort_keys=True, separators=(",", ":"), allow_nan=False),
        ),
    )


def load_policy_evaluation_snapshots(
    connection: sqlite3.Connection, policy_version_id: str
) -> tuple[PolicyEvaluationSnapshot, ...]:
    load_policy_version(connection, policy_version_id)
    rows = connection.execute(
        """SELECT * FROM policy_evaluation_snapshots WHERE policy_version_id = ?
           ORDER BY created_at, snapshot_id""",
        (policy_version_id,),
    ).fetchall()
    return tuple(
        PolicyEvaluationSnapshot(
            snapshot_id=row["snapshot_id"], policy_version_id=row["policy_version_id"],
            configuration_id=row["configuration_id"], created_at=row["created_at"],
            method_version=row["method_version"], evaluation=json.loads(row["evaluation_json"]),
            attempt_evidence=tuple(json.loads(row["attempt_evidence_json"])),
        )
        for row in rows
    )


def _encode(value: object) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def _policy_time(value: str) -> datetime:
    try:
        timestamp = datetime.fromisoformat(value)
    except (TypeError, ValueError) as error:
        raise ValueError("Policy creation time must be an ISO 8601 timestamp with timezone.") from error
    if timestamp.utcoffset() is None:
        raise ValueError("Policy creation time must include a timezone.")
    return timestamp


def save_policy_version(connection: sqlite3.Connection, policy: PolicyVersion) -> None:
    for value in (policy.policy_version_id, policy.version, policy.method):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Policy identifier, version and method must be nonempty.")
    if type(policy.training_runs) is not int or policy.training_runs < 0:
        raise ValueError("Policy training runs must be a non-negative integer.")
    created = _policy_time(policy.created_at)
    if policy.parent_version_id is not None:
        if not isinstance(policy.parent_version_id, str) or not policy.parent_version_id.strip():
            raise ValueError("Parent policy identifier must be nonempty.")
        if policy.parent_version_id == policy.policy_version_id:
            raise ValueError("A policy cannot be its own parent.")
        parent = load_policy_version(connection, policy.parent_version_id)
        if _policy_time(parent.created_at) >= created:
            raise ValueError("The parent policy must be created earlier.")
    connection.execute(
        """INSERT INTO policy_versions (
               policy_version_id, version, created_at, parent_version_id, method, training_runs, notes
           ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (policy.policy_version_id, policy.version, policy.created_at, policy.parent_version_id,
         policy.method, policy.training_runs, policy.notes),
    )
    connection.commit()


def load_policy_version(connection: sqlite3.Connection, policy_version_id: str) -> PolicyVersion:
    row = connection.execute(
        """SELECT policy_version_id, version, created_at, method, parent_version_id,
                  training_runs, notes FROM policy_versions WHERE policy_version_id = ?""",
        (policy_version_id,),
    ).fetchone()
    if row is None:
        raise LookupError(f"Policy version not found: {policy_version_id}")
    return PolicyVersion(
        policy_version_id=row["policy_version_id"], version=row["version"],
        created_at=row["created_at"], method=row["method"],
        parent_version_id=row["parent_version_id"], training_runs=row["training_runs"],
        notes=row["notes"],
    )


def load_policy_ancestry(
    connection: sqlite3.Connection, policy_version_id: str
) -> tuple[PolicyVersion, ...]:
    ancestry: list[PolicyVersion] = []
    seen: set[str] = set()
    current: str | None = policy_version_id
    while current is not None:
        if current in seen:
            raise ValueError("Policy ancestry contains a cycle.")
        seen.add(current)
        policy = load_policy_version(connection, current)
        ancestry.append(policy)
        current = policy.parent_version_id
    ancestry.reverse()
    times = [_policy_time(policy.created_at) for policy in ancestry]
    if any(parent >= child for parent, child in zip(times, times[1:])):
        raise ValueError("Policy ancestry is not in creation order.")
    return tuple(ancestry)


def save_game_catalogue(
    connection: sqlite3.Connection,
    catalogue: GameCatalogue,
) -> None:
    benchmarks = (
        _encode(catalogue.leaderboard_benchmarks)
        if catalogue.leaderboard_benchmarks is not None
        else None
    )
    connection.execute(
        """
        INSERT INTO game_catalogues (
            catalogue_id, observed_at, game_version, screens_json,
            controls_json, race_rules_json, car_options_json,
            leaderboard_benchmarks_json, evidence_ref
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            catalogue.catalogue_id,
            catalogue.observed_at,
            catalogue.game_version,
            _encode(catalogue.screens),
            _encode(catalogue.controls),
            _encode(catalogue.race_rules),
            _encode(catalogue.car_options),
            benchmarks,
            catalogue.evidence_ref,
        ),
    )
    connection.commit()


def load_game_catalogue(
    connection: sqlite3.Connection,
    catalogue_id: str,
) -> GameCatalogue:
    row = connection.execute(
        "SELECT * FROM game_catalogues WHERE catalogue_id = ?",
        (catalogue_id,),
    ).fetchone()
    if row is None:
        raise LookupError(f"Game catalogue not found: {catalogue_id}")
    benchmarks = (
        tuple(json.loads(row["leaderboard_benchmarks_json"]))
        if row["leaderboard_benchmarks_json"] is not None
        else None
    )
    return GameCatalogue(
        catalogue_id=row["catalogue_id"],
        observed_at=row["observed_at"],
        screens=tuple(json.loads(row["screens_json"])),
        controls=tuple(json.loads(row["controls_json"])),
        race_rules=tuple(json.loads(row["race_rules_json"])),
        car_options=tuple(json.loads(row["car_options_json"])),
        game_version=row["game_version"],
        leaderboard_benchmarks=benchmarks,
        evidence_ref=row["evidence_ref"],
    )


def save_car_configuration(
    connection: sqlite3.Connection,
    configuration: CarConfiguration,
) -> None:
    connection.execute(
        """
        INSERT INTO car_configurations (
            configuration_id, created_at, component_settings_json,
            energy_settings_json, source, notes
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            configuration.configuration_id,
            configuration.created_at,
            _encode(configuration.component_settings),
            _encode(configuration.energy_settings),
            configuration.source,
            configuration.notes,
        ),
    )
    connection.commit()


def load_car_configuration(
    connection: sqlite3.Connection,
    configuration_id: str,
) -> CarConfiguration:
    row = connection.execute(
        "SELECT * FROM car_configurations WHERE configuration_id = ?",
        (configuration_id,),
    ).fetchone()
    if row is None:
        raise LookupError(f"Car configuration not found: {configuration_id}")
    return CarConfiguration(
        configuration_id=row["configuration_id"],
        created_at=row["created_at"],
        component_settings=json.loads(row["component_settings_json"]),
        energy_settings=json.loads(row["energy_settings_json"]),
        source=row["source"],
        notes=row["notes"],
    )


def save_setup_evaluation(
    connection: sqlite3.Connection, evaluation: SetupEvaluation
) -> None:
    connection.execute(
        """
        INSERT INTO setup_evaluations (
            evaluation_id, started_at, ended_at, original_configuration_id, status,
            combinations_expected, combinations_observed, restoration_verified, invalid_reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            evaluation.evaluation_id, evaluation.started_at, evaluation.ended_at,
            evaluation.original_configuration_id, evaluation.status,
            evaluation.combinations_expected, evaluation.combinations_observed,
            evaluation.restoration_verified, evaluation.invalid_reason,
        ),
    )
    connection.commit()


def update_setup_evaluation(
    connection: sqlite3.Connection, evaluation: SetupEvaluation
) -> None:
    cursor = connection.execute(
        """
        UPDATE setup_evaluations SET
            ended_at = ?, status = ?, combinations_observed = ?,
            restoration_verified = ?, invalid_reason = ?
        WHERE evaluation_id = ? AND started_at = ?
            AND original_configuration_id = ? AND combinations_expected = ?
        """,
        (
            evaluation.ended_at, evaluation.status, evaluation.combinations_observed,
            evaluation.restoration_verified, evaluation.invalid_reason, evaluation.evaluation_id,
            evaluation.started_at, evaluation.original_configuration_id,
            evaluation.combinations_expected,
        ),
    )
    if cursor.rowcount == 0:
        load_setup_evaluation(connection, evaluation.evaluation_id)
        raise ValueError("Setup evaluation original evidence cannot be changed.")
    connection.commit()


def load_setup_evaluation(
    connection: sqlite3.Connection, evaluation_id: str
) -> SetupEvaluation:
    row = connection.execute(
        "SELECT * FROM setup_evaluations WHERE evaluation_id = ?", (evaluation_id,)
    ).fetchone()
    if row is None:
        raise LookupError(f"Setup evaluation not found: {evaluation_id}")
    return SetupEvaluation(
        evaluation_id=row["evaluation_id"],
        started_at=row["started_at"],
        original_configuration_id=row["original_configuration_id"],
        status=row["status"],
        combinations_expected=row["combinations_expected"],
        combinations_observed=row["combinations_observed"],
        restoration_verified=bool(row["restoration_verified"]),
        ended_at=row["ended_at"],
        invalid_reason=row["invalid_reason"],
    )


def save_setup_measurement(
    connection: sqlite3.Connection, measurement: SetupMeasurement
) -> None:
    save_setup_measurements(connection, (measurement,))


def save_setup_measurements(
    connection: sqlite3.Connection, measurements: Sequence[SetupMeasurement]
) -> None:
    for measurement in measurements:
        if not math.isfinite(measurement.value):
            raise ValueError("Setup measurement value must be finite.")
        if measurement.development_preview is not None and type(measurement.development_preview) is not bool:
            raise ValueError("Development preview must be true, false or unknown.")
    if not measurements:
        return
    with connection:
        connection.executemany(
            """
            INSERT INTO setup_measurements (
                measurement_id, evaluation_id, configuration_id, observed_at, test_name,
                value, unit, category, setup_role, description, evidence_ref,
                raw_text, development_preview
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                (
                    measurement.measurement_id, measurement.evaluation_id,
                    measurement.configuration_id, measurement.observed_at, measurement.test_name,
                    measurement.value, measurement.unit, measurement.category,
                    measurement.setup_role, measurement.description, measurement.evidence_ref,
                    measurement.raw_text, measurement.development_preview,
                )
                for measurement in measurements
            ),
        )


def load_setup_measurements(
    connection: sqlite3.Connection, evaluation_id: str
) -> tuple[SetupMeasurement, ...]:
    load_setup_evaluation(connection, evaluation_id)
    rows = connection.execute(
        """
        SELECT * FROM setup_measurements WHERE evaluation_id = ?
        ORDER BY observed_at, measurement_id
        """,
        (evaluation_id,),
    )
    return tuple(
        SetupMeasurement(
            measurement_id=row["measurement_id"],
            evaluation_id=row["evaluation_id"],
            configuration_id=row["configuration_id"],
            observed_at=row["observed_at"],
            test_name=row["test_name"],
            value=row["value"],
            unit=row["unit"],
            category=row["category"],
            setup_role=row["setup_role"],
            description=row["description"],
            evidence_ref=row["evidence_ref"],
            raw_text=row["raw_text"],
            development_preview=(
                bool(row["development_preview"])
                if row["development_preview"] is not None else None
            ),
        )
        for row in rows
    )


def save_setup_recommendation(
    connection: sqlite3.Connection, recommendation: SetupRecommendation
) -> None:
    connection.execute(
        """
        INSERT INTO setup_recommendations (
            recommendation_id, evaluation_id, configuration_id, created_at, method_version,
            rationale, status, owner_approved_at, confirming_race_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            recommendation.recommendation_id, recommendation.evaluation_id,
            recommendation.configuration_id, recommendation.created_at,
            recommendation.method_version, recommendation.rationale, recommendation.status,
            recommendation.owner_approved_at, recommendation.confirming_race_id,
        ),
    )
    connection.commit()


def load_setup_recommendation(
    connection: sqlite3.Connection, recommendation_id: str
) -> SetupRecommendation:
    row = connection.execute(
        "SELECT * FROM setup_recommendations WHERE recommendation_id = ?", (recommendation_id,)
    ).fetchone()
    if row is None:
        raise LookupError(f"Setup recommendation not found: {recommendation_id}")
    return SetupRecommendation(
        recommendation_id=row["recommendation_id"],
        evaluation_id=row["evaluation_id"],
        configuration_id=row["configuration_id"],
        created_at=row["created_at"],
        method_version=row["method_version"],
        rationale=row["rationale"],
        status=row["status"],
        owner_approved_at=row["owner_approved_at"],
        confirming_race_id=row["confirming_race_id"],
    )


def update_setup_recommendation(
    connection: sqlite3.Connection, recommendation: SetupRecommendation
) -> None:
    cursor = connection.execute(
        """
        UPDATE setup_recommendations
        SET status = ?, owner_approved_at = ?, confirming_race_id = ?
        WHERE recommendation_id = ? AND evaluation_id = ? AND configuration_id = ?
            AND created_at = ? AND method_version = ? AND rationale = ?
        """,
        (
            recommendation.status, recommendation.owner_approved_at,
            recommendation.confirming_race_id, recommendation.recommendation_id,
            recommendation.evaluation_id, recommendation.configuration_id,
            recommendation.created_at, recommendation.method_version, recommendation.rationale,
        ),
    )
    if cursor.rowcount == 0:
        load_setup_recommendation(connection, recommendation.recommendation_id)
        raise ValueError("Setup recommendation original evidence cannot be changed.")
    connection.commit()


def save_control_confirmation(
    connection: sqlite3.Connection, confirmation: ControlConfirmation
) -> None:
    if confirmation.race_id is not None or confirmation.released_at is not None or confirmation.release_reason is not None:
        raise ValueError("A new control confirmation must be unlinked and active.")
    confirmed_at = parse_consent_timestamp(confirmation.confirmed_at).astimezone(timezone.utc).isoformat(timespec="microseconds")
    connection.execute(
        """
        INSERT INTO control_confirmations (
            confirmation_id, run_id, confirmed_at, window_title, window_handle,
            process_id, executable_path, permitted_keys_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            confirmation.confirmation_id, confirmation.run_id, confirmed_at,
            confirmation.window_title, confirmation.window_handle, confirmation.process_id,
            confirmation.executable_path, _encode(confirmation.permitted_keys),
        ),
    )
    connection.commit()


def load_control_confirmation(
    connection: sqlite3.Connection, confirmation_id: str
) -> ControlConfirmation:
    row = connection.execute(
        "SELECT * FROM control_confirmations WHERE confirmation_id = ?", (confirmation_id,)
    ).fetchone()
    if row is None:
        raise LookupError(f"Control confirmation not found: {confirmation_id}")
    return ControlConfirmation(
        confirmation_id=row["confirmation_id"],
        run_id=row["run_id"],
        confirmed_at=row["confirmed_at"],
        window_title=row["window_title"],
        window_handle=row["window_handle"],
        process_id=row["process_id"],
        executable_path=row["executable_path"],
        permitted_keys=tuple(json.loads(row["permitted_keys_json"])),
        race_id=row["race_id"],
        released_at=row["released_at"],
        release_reason=row["release_reason"],
    )


def link_control_confirmation(
    connection: sqlite3.Connection, confirmation_id: str, race_id: str
) -> None:
    confirmation = load_control_confirmation(connection, confirmation_id)
    race = connection.execute(
        "SELECT started_at FROM races WHERE race_id = ?", (race_id,)
    ).fetchone()
    if race is not None and race["started_at"] is not None:
        if parse_consent_timestamp(race["started_at"]) < parse_consent_timestamp(confirmation.confirmed_at):
            raise ValueError("Race started before owner confirmation.")
    cursor = connection.execute(
        """
        UPDATE control_confirmations SET race_id = ?
        WHERE confirmation_id = ? AND released_at IS NULL AND race_id IS NULL AND run_id = ?
        """,
        (race_id, confirmation_id, race_id),
    )
    if cursor.rowcount == 0:
        current = load_control_confirmation(connection, confirmation_id)
        if current.released_at is not None:
            raise ValueError("Control confirmation has already been released.")
        if current.race_id is not None:
            raise ValueError("Control confirmation is already linked to a race.")
        raise ValueError("Race does not match the confirmed run.")
    connection.commit()


def release_control_confirmation(
    connection: sqlite3.Connection, confirmation_id: str, released_at: str, reason: str
) -> None:
    current = load_control_confirmation(connection, confirmation_id)
    if current.released_at is not None:
        raise ValueError("Control confirmation has already been released.")
    confirmed = parse_consent_timestamp(current.confirmed_at)
    released = parse_consent_timestamp(released_at)
    if released < confirmed:
        raise ValueError("Consent release cannot be before confirmation.")
    cursor = connection.execute(
        """
        UPDATE control_confirmations SET confirmed_at = ?, released_at = ?, release_reason = ?
        WHERE confirmation_id = ? AND released_at IS NULL
        """,
        (
            confirmed.astimezone(timezone.utc).isoformat(timespec="microseconds"),
            released.astimezone(timezone.utc).isoformat(timespec="microseconds"),
            reason, confirmation_id,
        ),
    )
    if cursor.rowcount == 0:
        load_control_confirmation(connection, confirmation_id)
        raise ValueError("Control confirmation has already been released.")
    connection.commit()
