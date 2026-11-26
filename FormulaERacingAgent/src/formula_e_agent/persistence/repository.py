from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from typing import Any

from formula_e_agent.perception.game_state import GameCatalogue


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


def _encode(value: object) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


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
    if not math.isfinite(measurement.value):
        raise ValueError("Setup measurement value must be finite.")
    connection.execute(
        """
        INSERT INTO setup_measurements (
            measurement_id, evaluation_id, configuration_id, observed_at, test_name,
            value, unit, category, setup_role, description, evidence_ref
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            measurement.measurement_id, measurement.evaluation_id, measurement.configuration_id,
            measurement.observed_at, measurement.test_name, measurement.value, measurement.unit,
            measurement.category, measurement.setup_role, measurement.description,
            measurement.evidence_ref,
        ),
    )
    connection.commit()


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
        )
        for row in rows
    )
