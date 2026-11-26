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
class ExperimentSummary:
    experiment_id: str
    created_at: str
    baseline_configuration_id: str
    changed_parameters: dict[str, Any]
    policy_version_id: str | None
    status: str
    rationale: str
    race_ids: tuple[str, ...]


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


@dataclass(frozen=True)
class DrivingDecision:
    decision_id: str
    race_id: str
    observed_at: str
    frame_age_ms: float | None
    state: dict[str, Any]
    tactic: str
    action: dict[str, Any]
    rationale: str | None = None
    outcome: dict[str, Any] | None = None
    reward: float | None = None
    latency_ms: float | None = None
    evidence_ref: str | None = None


@dataclass(frozen=True)
class RoadFeatureObservation:
    observation_id: str
    race_id: str
    kind: str
    route_distance: float
    lane: int | None = None
    coverage: str | None = None
    distance_interval: dict[str, Any] | None = None
    speed_effect: float | None = None
    energy_effect: float | None = None
    time_effect: float | None = None
    decision_id: str | None = None
    evidence_ref: str | None = None


_DECISION_TACTICS = frozenset({
    "avoid", "ride_trail", "wait_for_strip", "late_lane_change",
    "jump_lane_change", "tow_lane_change", "abandon_after_hit", "none",
})


def _decision_timestamp(value: str) -> datetime:
    try:
        result = datetime.fromisoformat(value)
    except (TypeError, ValueError) as error:
        raise ValueError("Decision observation time must be an ISO timestamp with timezone.") from error
    if result.utcoffset() is None:
        raise ValueError("Decision observation time must include a timezone.")
    return result.astimezone(timezone.utc)


def _finite_number(value: object, name: str, *, nonnegative: bool = False) -> None:
    if (
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(value) or (nonnegative and value < 0)
    ):
        raise ValueError(f"{name} must be a {'non-negative ' if nonnegative else ''}finite number.")


def _json_object(value: object, name: str) -> str:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object.")
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def save_driving_decision(connection: sqlite3.Connection, decision: DrivingDecision) -> None:
    for identifier in (decision.decision_id, decision.race_id):
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("Decision and race identifiers must be nonempty.")
    observed = _decision_timestamp(decision.observed_at).isoformat(timespec="microseconds")
    if decision.frame_age_ms is not None:
        _finite_number(decision.frame_age_ms, "Frame age", nonnegative=True)
    if not isinstance(decision.tactic, str) or decision.tactic not in _DECISION_TACTICS:
        raise ValueError("Unknown decision tactic.")
    state = _json_object(decision.state, "Decision state")
    action = _json_object(decision.action, "Decision action")
    outcome = None if decision.outcome is None else _json_object(decision.outcome, "Decision outcome")
    if decision.reward is not None:
        _finite_number(decision.reward, "Reward")
    if decision.latency_ms is not None:
        _finite_number(decision.latency_ms, "Latency", nonnegative=True)
    if decision.rationale is not None and not isinstance(decision.rationale, str):
        raise ValueError("Decision rationale must be text.")
    if decision.evidence_ref is not None and not isinstance(decision.evidence_ref, str):
        raise ValueError("Decision evidence reference must be text.")
    connection.execute("SAVEPOINT save_driving_decision")
    try:
        if connection.execute(
            "SELECT 1 FROM races WHERE race_id = ?", (decision.race_id,)
        ).fetchone() is None:
            raise LookupError(f"Race not found: {decision.race_id}")
        connection.execute(
            """INSERT INTO driving_decisions (
                   decision_id, race_id, observed_at, frame_age_ms, state_json, tactic,
                   action_json, rationale, outcome_json, reward, latency_ms, evidence_ref
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                decision.decision_id, decision.race_id, observed, decision.frame_age_ms,
                state, decision.tactic, action, decision.rationale, outcome,
                decision.reward, decision.latency_ms, decision.evidence_ref,
            ),
        )
    except BaseException:
        connection.execute("ROLLBACK TO SAVEPOINT save_driving_decision")
        connection.execute("RELEASE SAVEPOINT save_driving_decision")
        raise
    connection.execute("RELEASE SAVEPOINT save_driving_decision")


def complete_driving_decision(
    connection: sqlite3.Connection,
    decision_id: str,
    *,
    outcome: dict[str, Any],
    reward: float | None = None,
    latency_ms: float | None = None,
) -> None:
    if not isinstance(decision_id, str) or not decision_id.strip():
        raise ValueError("Decision identifier must be nonempty.")
    outcome_json = _json_object(outcome, "Decision outcome")
    if reward is not None:
        _finite_number(reward, "Reward")
    if latency_ms is not None:
        _finite_number(latency_ms, "Latency", nonnegative=True)
    connection.execute("SAVEPOINT complete_driving_decision")
    try:
        cursor = connection.execute(
            """UPDATE driving_decisions
               SET outcome_json = ?, reward = COALESCE(?, reward),
                   latency_ms = COALESCE(?, latency_ms)
               WHERE decision_id = ? AND outcome_json IS NULL""",
            (outcome_json, reward, latency_ms, decision_id),
        )
        if cursor.rowcount == 0:
            if connection.execute(
                "SELECT 1 FROM driving_decisions WHERE decision_id = ?", (decision_id,)
            ).fetchone() is None:
                raise LookupError(f"Decision not found: {decision_id}")
            raise ValueError("Decision outcome has already been recorded.")
    except BaseException:
        connection.execute("ROLLBACK TO SAVEPOINT complete_driving_decision")
        connection.execute("RELEASE SAVEPOINT complete_driving_decision")
        raise
    connection.execute("RELEASE SAVEPOINT complete_driving_decision")


def load_driving_decisions(
    connection: sqlite3.Connection, race_id: str
) -> tuple[DrivingDecision, ...]:
    if connection.execute("SELECT 1 FROM races WHERE race_id = ?", (race_id,)).fetchone() is None:
        raise LookupError(f"Race not found: {race_id}")
    rows = connection.execute(
        "SELECT * FROM driving_decisions WHERE race_id = ?", (race_id,)
    ).fetchall()
    decisions = [
        DrivingDecision(
            decision_id=row["decision_id"], race_id=row["race_id"],
            observed_at=row["observed_at"], frame_age_ms=row["frame_age_ms"],
            state=json.loads(row["state_json"]), tactic=row["tactic"],
            action=json.loads(row["action_json"]), rationale=row["rationale"],
            outcome=None if row["outcome_json"] is None else json.loads(row["outcome_json"]),
            reward=row["reward"], latency_ms=row["latency_ms"], evidence_ref=row["evidence_ref"],
        )
        for row in rows
    ]
    decisions.sort(key=lambda decision: (_decision_timestamp(decision.observed_at), decision.decision_id))
    return tuple(decisions)


def save_road_feature_observation(
    connection: sqlite3.Connection, observation: RoadFeatureObservation
) -> None:
    for identifier in (observation.observation_id, observation.race_id):
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("Observation and race identifiers must be nonempty.")
    if observation.kind not in (
        "surge_strip", "slipstream_trail", "car", "static_obstacle", "downhill", "lane_hint"
    ):
        raise ValueError("Unknown road-feature kind.")
    _finite_number(observation.route_distance, "Route distance", nonnegative=True)
    if observation.lane is not None and (
        type(observation.lane) is not int or observation.lane not in (1, 2, 3)
    ):
        raise ValueError("Road-feature lane must be 1, 2, 3 or unknown.")
    if observation.coverage is not None and (
        observation.kind != "surge_strip"
        or observation.coverage not in ("whole", "partial", "missed", "jumped")
    ):
        raise ValueError("Coverage is only valid for a surge strip.")
    interval_json = None
    if observation.distance_interval is not None:
        interval_json = _json_object(observation.distance_interval, "Distance interval")
        if not set(observation.distance_interval).issubset({"start", "end"}):
            raise ValueError("Distance interval may contain only start and end.")
        start = observation.distance_interval.get("start")
        end = observation.distance_interval.get("end")
        for value in (start, end):
            if value is not None:
                _finite_number(value, "Distance interval endpoint", nonnegative=True)
        if start is not None and end is not None and start > end:
            raise ValueError("Distance interval start must not exceed its end.")
    for value in (observation.speed_effect, observation.energy_effect, observation.time_effect):
        if value is not None:
            _finite_number(value, "Measured effect")
    if observation.decision_id is not None and (
        not isinstance(observation.decision_id, str) or not observation.decision_id.strip()
    ):
        raise ValueError("Decision identifier must be nonempty when provided.")
    if observation.evidence_ref is not None and not isinstance(observation.evidence_ref, str):
        raise ValueError("Observation evidence reference must be text.")
    connection.execute("SAVEPOINT save_road_feature_observation")
    try:
        if connection.execute(
            "SELECT 1 FROM races WHERE race_id = ?", (observation.race_id,)
        ).fetchone() is None:
            raise LookupError(f"Race not found: {observation.race_id}")
        if observation.decision_id is not None:
            decision = connection.execute(
                "SELECT race_id FROM driving_decisions WHERE decision_id = ?",
                (observation.decision_id,),
            ).fetchone()
            if decision is None:
                raise LookupError(f"Decision not found: {observation.decision_id}")
            if decision["race_id"] != observation.race_id:
                raise ValueError("Observation and decision must belong to the same race.")
        connection.execute(
            """INSERT INTO road_feature_observations (
                   observation_id, race_id, decision_id, kind, route_distance, lane, coverage,
                   distance_interval_json, speed_effect, energy_effect, time_effect, evidence_ref
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                observation.observation_id, observation.race_id, observation.decision_id,
                observation.kind, observation.route_distance, observation.lane, observation.coverage,
                interval_json, observation.speed_effect, observation.energy_effect,
                observation.time_effect, observation.evidence_ref,
            ),
        )
    except BaseException:
        connection.execute("ROLLBACK TO SAVEPOINT save_road_feature_observation")
        connection.execute("RELEASE SAVEPOINT save_road_feature_observation")
        raise
    connection.execute("RELEASE SAVEPOINT save_road_feature_observation")


def load_road_feature_observations(
    connection: sqlite3.Connection, race_id: str
) -> tuple[RoadFeatureObservation, ...]:
    if connection.execute("SELECT 1 FROM races WHERE race_id = ?", (race_id,)).fetchone() is None:
        raise LookupError(f"Race not found: {race_id}")
    rows = connection.execute(
        """SELECT * FROM road_feature_observations WHERE race_id = ?
           ORDER BY route_distance, observation_id""",
        (race_id,),
    ).fetchall()
    if connection.execute(
        """SELECT 1 FROM road_feature_observations AS feature
           LEFT JOIN driving_decisions AS decision ON decision.decision_id = feature.decision_id
           WHERE feature.race_id = ? AND feature.decision_id IS NOT NULL
             AND (decision.decision_id IS NULL OR decision.race_id != feature.race_id)
           LIMIT 1""",
        (race_id,),
    ).fetchone() is not None:
        raise ValueError("A road feature is linked to a missing decision or a different race.")
    return tuple(
        RoadFeatureObservation(
            observation_id=row["observation_id"], race_id=row["race_id"],
            kind=row["kind"], route_distance=row["route_distance"], lane=row["lane"],
            coverage=row["coverage"],
            distance_interval=(
                None if row["distance_interval_json"] is None
                else json.loads(row["distance_interval_json"])
            ),
            speed_effect=row["speed_effect"], energy_effect=row["energy_effect"],
            time_effect=row["time_effect"], decision_id=row["decision_id"],
            evidence_ref=row["evidence_ref"],
        )
        for row in rows
    )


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


def _policy_evaluation_snapshot(row: sqlite3.Row) -> PolicyEvaluationSnapshot:
    evaluation = json.loads(row["evaluation_json"])
    evidence = json.loads(row["attempt_evidence_json"])
    if not isinstance(evaluation, dict) or not isinstance(evidence, list) or any(
        not isinstance(item, dict) for item in evidence
    ):
        raise ValueError("Policy snapshot evaluation or evidence has an invalid shape.")
    return PolicyEvaluationSnapshot(
        snapshot_id=row["snapshot_id"], policy_version_id=row["policy_version_id"],
        configuration_id=row["configuration_id"], created_at=row["created_at"],
        method_version=row["method_version"], evaluation=evaluation,
        attempt_evidence=tuple(evidence),
    )


def load_policy_evaluation_snapshot(
    connection: sqlite3.Connection, snapshot_id: str
) -> PolicyEvaluationSnapshot:
    row = connection.execute(
        "SELECT * FROM policy_evaluation_snapshots WHERE snapshot_id = ?", (snapshot_id,)
    ).fetchone()
    if row is None:
        raise LookupError(f"Policy evaluation snapshot not found: {snapshot_id}")
    return _policy_evaluation_snapshot(row)


def load_policy_evaluation_snapshots(
    connection: sqlite3.Connection, policy_version_id: str, *, configuration_id: str | None = None
) -> tuple[PolicyEvaluationSnapshot, ...]:
    load_policy_version(connection, policy_version_id)
    rows = connection.execute(
        """SELECT * FROM policy_evaluation_snapshots WHERE policy_version_id = ?
           AND (? IS NULL OR configuration_id = ?)
           ORDER BY created_at, snapshot_id""",
        (policy_version_id, configuration_id, configuration_id),
    ).fetchall()
    return tuple(_policy_evaluation_snapshot(row) for row in rows)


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


def insert_car_configuration(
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


def save_car_configuration(
    connection: sqlite3.Connection,
    configuration: CarConfiguration,
) -> None:
    insert_car_configuration(connection, configuration)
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


def load_experiment_summary(connection: sqlite3.Connection, experiment_id: str) -> ExperimentSummary:
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError("Experiment identifier must be nonempty.")
    connection.execute("SAVEPOINT load_experiment_summary")
    try:
        row = connection.execute(
            "SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,)
        ).fetchone()
        if row is None:
            raise LookupError(f"Experiment not found: {experiment_id}")
        try:
            parameters = json.loads(row["changed_parameters_json"])
            _json_object(parameters, "Experiment changed parameters")
        except (ValueError, TypeError) as error:
            raise ValueError("Experiment changed parameters are invalid.") from error
        race_ids = tuple(
            item["race_id"]
            for item in connection.execute(
                "SELECT race_id FROM races WHERE experiment_id = ? ORDER BY race_id", (experiment_id,)
            )
        )
    except BaseException:
        connection.execute("ROLLBACK TO SAVEPOINT load_experiment_summary")
        connection.execute("RELEASE SAVEPOINT load_experiment_summary")
        raise
    connection.execute("RELEASE SAVEPOINT load_experiment_summary")
    return ExperimentSummary(
        experiment_id=row["experiment_id"], created_at=row["created_at"],
        baseline_configuration_id=row["baseline_configuration_id"], changed_parameters=parameters,
        policy_version_id=row["policy_version_id"], status=row["status"], rationale=row["rationale"],
        race_ids=race_ids,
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
