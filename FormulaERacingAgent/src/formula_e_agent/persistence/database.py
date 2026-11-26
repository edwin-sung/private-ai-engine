from __future__ import annotations

import sqlite3
from datetime import datetime
from os import PathLike, fspath
from pathlib import Path


_SCHEMA = """
CREATE TABLE IF NOT EXISTS game_catalogues (
    catalogue_id TEXT PRIMARY KEY,
    observed_at TEXT NOT NULL,
    game_version TEXT,
    screens_json TEXT NOT NULL,
    controls_json TEXT NOT NULL,
    race_rules_json TEXT NOT NULL,
    car_options_json TEXT NOT NULL,
    leaderboard_benchmarks_json TEXT,
    evidence_ref TEXT
);

CREATE TABLE IF NOT EXISTS car_configurations (
    configuration_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    component_settings_json TEXT NOT NULL,
    energy_settings_json TEXT NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('baseline', 'manual', 'experiment')),
    notes TEXT
);

CREATE TABLE IF NOT EXISTS setup_evaluations (
    evaluation_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    original_configuration_id TEXT NOT NULL
        REFERENCES car_configurations(configuration_id),
    status TEXT NOT NULL CHECK (
        status IN ('planned', 'running', 'completed', 'interrupted', 'invalid')
    ),
    combinations_expected INTEGER NOT NULL CHECK (
        typeof(combinations_expected) = 'integer' AND combinations_expected > 0
    ),
    combinations_observed INTEGER NOT NULL CHECK (
        typeof(combinations_observed) = 'integer'
        AND combinations_observed BETWEEN 0 AND combinations_expected
    ),
    restoration_verified INTEGER NOT NULL CHECK (restoration_verified IN (0, 1)),
    invalid_reason TEXT,
    CHECK (status != 'completed' OR ended_at IS NOT NULL),
    CHECK (status NOT IN ('interrupted', 'invalid') OR
        (invalid_reason IS NOT NULL AND length(trim(invalid_reason)) > 0)),
    CHECK (ended_at IS NULL OR ended_at >= started_at)
);

CREATE TABLE IF NOT EXISTS setup_measurements (
    measurement_id TEXT PRIMARY KEY,
    evaluation_id TEXT NOT NULL REFERENCES setup_evaluations(evaluation_id),
    configuration_id TEXT NOT NULL REFERENCES car_configurations(configuration_id),
    observed_at TEXT NOT NULL,
    test_name TEXT NOT NULL,
    value REAL NOT NULL CHECK (
        value BETWEEN -1.7976931348623157e308 AND 1.7976931348623157e308
    ),
    unit TEXT,
    category TEXT NOT NULL CHECK (
        category IN ('acceleration', 'cruise', 'tow', 'strip', 'impact', 'other')
    ),
    setup_role TEXT NOT NULL CHECK (setup_role IN ('fitted', 'candidate')),
    description TEXT,
    evidence_ref TEXT,
    raw_text TEXT,
    development_preview INTEGER CHECK (development_preview IN (0, 1))
);

CREATE INDEX IF NOT EXISTS ix_setup_measurements_evaluation
    ON setup_measurements(evaluation_id, observed_at, measurement_id);

CREATE TABLE IF NOT EXISTS policy_versions (
    policy_version_id TEXT PRIMARY KEY,
    version TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    parent_version_id TEXT REFERENCES policy_versions(policy_version_id),
    method TEXT NOT NULL,
    training_runs INTEGER NOT NULL DEFAULT 0 CHECK (training_runs >= 0),
    best_verified_distance REAL CHECK (
        best_verified_distance IS NULL OR best_verified_distance >= 0
    ),
    best_verified_seconds REAL CHECK (
        best_verified_seconds IS NULL OR best_verified_seconds > 0
    ),
    average_verified_distance REAL CHECK (
        average_verified_distance IS NULL OR average_verified_distance >= 0
    ),
    average_finish_seconds REAL CHECK (
        average_finish_seconds IS NULL OR average_finish_seconds > 0
    ),
    clean_run_rate REAL CHECK (
        clean_run_rate IS NULL OR clean_run_rate BETWEEN 0 AND 1
    ),
    notes TEXT
);

CREATE TABLE IF NOT EXISTS policy_evaluation_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    policy_version_id TEXT NOT NULL REFERENCES policy_versions(policy_version_id),
    configuration_id TEXT NOT NULL REFERENCES car_configurations(configuration_id),
    created_at TEXT NOT NULL,
    method_version TEXT NOT NULL,
    evaluation_json TEXT NOT NULL,
    attempt_evidence_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_policy_snapshots_history
    ON policy_evaluation_snapshots(policy_version_id, created_at, snapshot_id);

CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    baseline_configuration_id TEXT NOT NULL
        REFERENCES car_configurations(configuration_id),
    changed_parameters_json TEXT NOT NULL,
    policy_version_id TEXT REFERENCES policy_versions(policy_version_id),
    status TEXT NOT NULL CHECK (status IN ('planned', 'running', 'completed', 'invalid')),
    rationale TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS races (
    race_id TEXT PRIMARY KEY,
    experiment_id TEXT REFERENCES experiments(experiment_id),
    configuration_id TEXT NOT NULL REFERENCES car_configurations(configuration_id),
    policy_version_id TEXT REFERENCES policy_versions(policy_version_id),
    started_at TEXT,
    ended_at TEXT,
    status TEXT NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'ended', 'interrupted', 'invalid')),
    end_reason TEXT CHECK (
        end_reason IS NULL OR end_reason IN
            ('reached_cambridge', 'charge_empty', 'ended_after_hit')
    ),
    game_verified INTEGER NOT NULL DEFAULT 0 CHECK (game_verified IN (0, 1)),
    distance_completed REAL CHECK (
        distance_completed IS NULL OR distance_completed >= 0
    ),
    target_distance REAL NOT NULL CHECK (target_distance > 0),
    duration_seconds REAL CHECK (
        duration_seconds IS NULL OR duration_seconds > 0
    ),
    average_speed REAL CHECK (average_speed IS NULL OR average_speed >= 0),
    energy_used REAL CHECK (energy_used IS NULL OR energy_used >= 0),
    hits_taken INTEGER CHECK (hits_taken IS NULL OR hits_taken >= 0),
    lane_changes INTEGER NOT NULL DEFAULT 0 CHECK (lane_changes >= 0),
    successful_avoidances INTEGER NOT NULL DEFAULT 0
        CHECK (successful_avoidances >= 0),
    drafting_share REAL CHECK (
        drafting_share IS NULL OR drafting_share BETWEEN 0 AND 1
    ),
    stop_splits_json TEXT,
    run_telemetry_json TEXT,
    final_state_json TEXT,
    finish_evidence_ref TEXT,
    classification TEXT CHECK (
        classification IS NULL OR classification IN
            ('fast_unsuccessful', 'successful_inefficient', 'successful_optimised')
    ),
    invalid_reason TEXT,
    CHECK (
        status != 'ended' OR (
            ended_at IS NOT NULL AND end_reason IS NOT NULL
            AND distance_completed IS NOT NULL
            AND duration_seconds IS NOT NULL
        )
    ),
    CHECK (
        end_reason != 'reached_cambridge' OR (
            distance_completed IS NOT NULL
            AND distance_completed >= target_distance
        )
    ),
    CHECK (started_at IS NULL OR ended_at IS NULL OR ended_at >= started_at)
);

CREATE TABLE IF NOT EXISTS setup_recommendations (
    recommendation_id TEXT PRIMARY KEY,
    evaluation_id TEXT NOT NULL REFERENCES setup_evaluations(evaluation_id),
    configuration_id TEXT NOT NULL REFERENCES car_configurations(configuration_id),
    created_at TEXT NOT NULL,
    method_version TEXT NOT NULL CHECK (length(trim(method_version)) > 0),
    rationale TEXT NOT NULL CHECK (length(trim(rationale)) > 0),
    status TEXT NOT NULL CHECK (status IN ('provisional', 'verified', 'rejected')),
    owner_approved_at TEXT,
    confirming_race_id TEXT REFERENCES races(race_id)
);

CREATE TRIGGER IF NOT EXISTS setup_recommendation_verify_insert
BEFORE INSERT ON setup_recommendations
WHEN NEW.status = 'verified' AND NOT EXISTS (
    SELECT 1 FROM races
    WHERE race_id = NEW.confirming_race_id AND configuration_id = NEW.configuration_id
        AND status = 'ended' AND game_verified = 1 AND hits_taken = 0
        AND end_reason IN ('reached_cambridge', 'charge_empty')
)
BEGIN
    SELECT RAISE(ABORT, 'verified recommendation requires a clean verified race for its configuration');
END;

CREATE TRIGGER IF NOT EXISTS setup_recommendation_verify_update
BEFORE UPDATE ON setup_recommendations
WHEN NEW.status = 'verified' AND NOT EXISTS (
    SELECT 1 FROM races
    WHERE race_id = NEW.confirming_race_id AND configuration_id = NEW.configuration_id
        AND status = 'ended' AND game_verified = 1 AND hits_taken = 0
        AND end_reason IN ('reached_cambridge', 'charge_empty')
)
BEGIN
    SELECT RAISE(ABORT, 'verified recommendation requires a clean verified race for its configuration');
END;

CREATE TRIGGER IF NOT EXISTS setup_recommendation_protect_race
BEFORE UPDATE ON races
WHEN EXISTS (
    SELECT 1 FROM setup_recommendations
    WHERE confirming_race_id = OLD.race_id AND status = 'verified'
        AND NOT (
            NEW.configuration_id IS configuration_id
            AND NEW.status IS 'ended' AND NEW.game_verified IS 1 AND NEW.hits_taken IS 0
            AND (NEW.end_reason IS 'reached_cambridge' OR NEW.end_reason IS 'charge_empty')
        )
)
BEGIN
    SELECT RAISE(ABORT, 'change recommendation status before invalidating its confirming race');
END;

CREATE TABLE IF NOT EXISTS control_confirmations (
    confirmation_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL UNIQUE CHECK (length(trim(run_id)) > 0),
    race_id TEXT UNIQUE REFERENCES races(race_id),
    confirmed_at TEXT NOT NULL,
    released_at TEXT,
    window_title TEXT NOT NULL CHECK (length(trim(window_title)) > 0),
    window_handle INTEGER NOT NULL CHECK (window_handle > 0),
    process_id INTEGER NOT NULL CHECK (process_id > 0),
    executable_path TEXT NOT NULL CHECK (length(trim(executable_path)) > 0),
    permitted_keys_json TEXT NOT NULL CHECK (permitted_keys_json = '["Up","Down","Space"]'),
    release_reason TEXT,
    CHECK (race_id IS NULL OR race_id = run_id),
    CHECK (
        (released_at IS NULL AND release_reason IS NULL)
        OR (
            released_at IS NOT NULL AND release_reason IS NOT NULL
            AND release_reason IN ('run_ended', 'owner_withdrew', 'foreground_lost', 'safety_stop')
            AND released_at >= confirmed_at
        )
    )
);

CREATE TRIGGER IF NOT EXISTS confirmation_race_start_update_v2
BEFORE UPDATE OF race_id, confirmed_at ON control_confirmations
WHEN NEW.race_id IS NOT NULL AND EXISTS (
    SELECT 1 FROM races
    WHERE race_id = NEW.race_id AND started_at IS NOT NULL
        AND consent_timestamp_at_or_after(started_at, NEW.confirmed_at) != 1
)
BEGIN
    SELECT RAISE(ABORT, 'race started before owner confirmation');
END;

CREATE TRIGGER IF NOT EXISTS confirmation_race_start_insert_v2
BEFORE INSERT ON control_confirmations
WHEN NEW.race_id IS NOT NULL AND EXISTS (
    SELECT 1 FROM races
    WHERE race_id = NEW.race_id AND started_at IS NOT NULL
        AND consent_timestamp_at_or_after(started_at, NEW.confirmed_at) != 1
)
BEGIN
    SELECT RAISE(ABORT, 'race started before owner confirmation');
END;

CREATE TRIGGER IF NOT EXISTS confirmation_race_start_protect_v2
BEFORE UPDATE OF started_at ON races
WHEN NEW.started_at IS NOT NULL AND EXISTS (
    SELECT 1 FROM control_confirmations
    WHERE race_id = NEW.race_id
        AND consent_timestamp_at_or_after(NEW.started_at, confirmed_at) != 1
)
BEGIN
    SELECT RAISE(ABORT, 'race started before owner confirmation');
END;

CREATE TABLE IF NOT EXISTS driving_decisions (
    decision_id TEXT PRIMARY KEY,
    race_id TEXT NOT NULL REFERENCES races(race_id),
    observed_at TEXT NOT NULL,
    frame_age_ms REAL CHECK (frame_age_ms IS NULL OR frame_age_ms >= 0),
    state_json TEXT NOT NULL,
    tactic TEXT NOT NULL CHECK (
        tactic IN (
            'avoid', 'ride_trail', 'wait_for_strip', 'late_lane_change',
            'jump_lane_change', 'tow_lane_change', 'abandon_after_hit', 'none'
        )
    ),
    action_json TEXT NOT NULL,
    rationale TEXT,
    outcome_json TEXT,
    reward REAL,
    latency_ms REAL CHECK (latency_ms IS NULL OR latency_ms >= 0),
    evidence_ref TEXT
);

CREATE TABLE IF NOT EXISTS road_feature_observations (
    observation_id TEXT PRIMARY KEY,
    race_id TEXT NOT NULL REFERENCES races(race_id),
    decision_id TEXT REFERENCES driving_decisions(decision_id),
    kind TEXT NOT NULL CHECK (
        kind IN (
            'surge_strip', 'slipstream_trail', 'car', 'static_obstacle',
            'downhill', 'lane_hint'
        )
    ),
    route_distance REAL NOT NULL CHECK (route_distance >= 0),
    lane INTEGER CHECK (lane IS NULL OR lane BETWEEN 1 AND 3),
    coverage TEXT CHECK (
        coverage IS NULL OR coverage IN ('whole', 'partial', 'missed', 'jumped')
    ),
    distance_interval_json TEXT,
    speed_effect REAL,
    energy_effect REAL,
    time_effect REAL,
    evidence_ref TEXT
);

CREATE TRIGGER IF NOT EXISTS road_feature_decision_race_insert
BEFORE INSERT ON road_feature_observations
WHEN NEW.decision_id IS NOT NULL AND NOT EXISTS (
    SELECT 1 FROM driving_decisions
    WHERE decision_id = NEW.decision_id AND race_id = NEW.race_id
)
BEGIN
    SELECT RAISE(ABORT, 'road feature and decision must belong to the same race');
END;

CREATE TRIGGER IF NOT EXISTS road_feature_decision_race_update
BEFORE UPDATE OF race_id, decision_id ON road_feature_observations
WHEN NEW.decision_id IS NOT NULL AND NOT EXISTS (
    SELECT 1 FROM driving_decisions
    WHERE decision_id = NEW.decision_id AND race_id = NEW.race_id
)
BEGIN
    SELECT RAISE(ABORT, 'road feature and decision must belong to the same race');
END;

CREATE TRIGGER IF NOT EXISTS driving_decision_feature_race_update
BEFORE UPDATE OF race_id ON driving_decisions
WHEN EXISTS (
    SELECT 1 FROM road_feature_observations
    WHERE decision_id = NEW.decision_id AND race_id != NEW.race_id
)
BEGIN
    SELECT RAISE(ABORT, 'road feature and decision must belong to the same race');
END;

CREATE INDEX IF NOT EXISTS ix_races_configuration_id
    ON races(configuration_id);
CREATE INDEX IF NOT EXISTS ix_decisions_race_observed
    ON driving_decisions(race_id, observed_at);
CREATE INDEX IF NOT EXISTS ix_road_features_race_distance
    ON road_feature_observations(race_id, route_distance);
"""


def parse_consent_timestamp(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError) as error:
        raise ValueError("Confirmation timestamp must be ISO 8601 with a timezone.") from error
    if parsed.utcoffset() is None:
        raise ValueError("Confirmation timestamp must include a timezone.")
    return parsed


def _timestamp_at_or_after(value: str, earlier: str) -> int:
    try:
        return int(parse_consent_timestamp(value) >= parse_consent_timestamp(earlier))
    except ValueError:
        return 0


def _migrate_decision_frame_age(connection: sqlite3.Connection) -> None:
    columns = connection.execute("PRAGMA table_xinfo(driving_decisions)").fetchall()
    age = next((row for row in columns if row[1] == "frame_age_ms"), None)
    if age is None:
        raise RuntimeError("The driving_decisions table has no frame_age_ms column.")
    if not age[3]:
        return
    expected = (
        "decision_id", "race_id", "observed_at", "frame_age_ms", "state_json", "tactic",
        "action_json", "rationale", "outcome_json", "reward", "latency_ms", "evidence_ref",
    )
    if tuple(row[1] for row in columns) != expected or any(row[6] != 0 for row in columns):
        raise RuntimeError("Unsupported driving_decisions schema; cannot migrate frame age safely.")
    table = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'driving_decisions'"
    ).fetchone()
    old_column = "frame_age_ms REAL NOT NULL CHECK (frame_age_ms >= 0)"
    new_column = "frame_age_ms REAL CHECK (frame_age_ms IS NULL OR frame_age_ms >= 0)"
    prefix = "CREATE TABLE driving_decisions"
    if (
        table is None or not isinstance(table[0], str) or not table[0].startswith(prefix)
        or table[0].count(old_column) != 1 or "WITHOUT ROWID" in table[0].upper()
    ):
        raise RuntimeError("Unsupported driving_decisions schema; cannot migrate frame age safely.")
    if connection.execute(
        "SELECT 1 FROM sqlite_master WHERE name = '_driving_decisions_age_migration'"
    ).fetchone() is not None:
        raise RuntimeError("A driving-decision migration table already exists; inspect it before retrying.")
    if connection.execute(
        "SELECT 1 FROM sqlite_temp_master WHERE tbl_name = 'driving_decisions'"
    ).fetchone() is not None:
        raise RuntimeError("Temporary driving-decision schema objects prevent safe migration.")

    updated_schema = table[0].replace(old_column, new_column, 1)
    temporary_schema = updated_schema.replace(
        prefix, 'CREATE TABLE "_driving_decisions_age_migration"', 1
    )
    names = ", ".join(f'"{name}"' for name in expected)
    foreign_keys = connection.execute("PRAGMA foreign_keys").fetchone()[0]
    connection.execute("PRAGMA foreign_keys = OFF")
    try:
        connection.execute("BEGIN IMMEDIATE")
        previous_violations = {tuple(row) for row in connection.execute("PRAGMA foreign_key_check")}
        dependent_sql = [
            row[0] for row in connection.execute(
                """SELECT sql FROM sqlite_master
                   WHERE tbl_name = 'driving_decisions' AND type IN ('index', 'trigger')
                     AND sql IS NOT NULL ORDER BY type, name"""
            )
        ]
        connection.execute(temporary_schema)
        connection.execute(
            f'INSERT INTO "_driving_decisions_age_migration" (rowid, {names}) '
            f"SELECT rowid, {names} FROM driving_decisions"
        )
        connection.execute("DROP TABLE driving_decisions")
        connection.execute(updated_schema)
        connection.execute(
            f"INSERT INTO driving_decisions (rowid, {names}) "
            f'SELECT rowid, {names} FROM "_driving_decisions_age_migration"'
        )
        connection.execute('DROP TABLE "_driving_decisions_age_migration"')
        for statement in dependent_sql:
            connection.execute(statement)
        if {tuple(row) for row in connection.execute("PRAGMA foreign_key_check")} != previous_violations:
            raise sqlite3.IntegrityError("Decision migration changed foreign-key integrity.")
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        if foreign_keys:
            connection.execute("PRAGMA foreign_keys = ON")


def initialize_database(connection: sqlite3.Connection) -> None:
    connection.create_function("consent_timestamp_at_or_after", 2, _timestamp_at_or_after)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript(_SCHEMA)
    _migrate_decision_frame_age(connection)
    measurement_columns = {
        row[1] for row in connection.execute("PRAGMA table_info(setup_measurements)")
    }
    if "raw_text" not in measurement_columns:
        connection.execute("ALTER TABLE setup_measurements ADD COLUMN raw_text TEXT")
    if "development_preview" not in measurement_columns:
        connection.execute(
            "ALTER TABLE setup_measurements ADD COLUMN development_preview INTEGER "
            "CHECK (development_preview IN (0, 1))"
        )
    connection.commit()


def open_database(path: str | PathLike[str]) -> sqlite3.Connection:
    database_path = fspath(path)
    if database_path != ":memory:":
        Path(database_path).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path)
    try:
        connection.row_factory = sqlite3.Row
        initialize_database(connection)
    except BaseException:
        connection.close()
        raise
    return connection
