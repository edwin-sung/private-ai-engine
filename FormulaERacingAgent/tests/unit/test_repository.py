from dataclasses import replace
import sqlite3

import pytest

from formula_e_agent.persistence.database import open_database
from formula_e_agent.persistence.repository import (
    CarConfiguration,
    ControlConfirmation,
    SetupEvaluation,
    SetupMeasurement,
    SetupRecommendation,
    load_car_configuration,
    load_game_catalogue,
    load_setup_evaluation,
    load_control_confirmation,
    load_setup_measurements,
    load_setup_recommendation,
    save_car_configuration,
    save_game_catalogue,
    save_control_confirmation,
    save_setup_evaluation,
    save_setup_measurement,
    save_setup_measurements,
    save_setup_recommendation,
    update_setup_evaluation,
    update_setup_recommendation,
    link_control_confirmation,
    release_control_confirmation,
)
from formula_e_agent.perception.game_state import catalogue_from_visible_text


def test_catalogue_and_configuration_round_trip(tmp_path):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        catalogue = catalogue_from_visible_text(
            "Formula E\nGarage\nStart your run\nDover stop: 1,240 km"
        )
        save_game_catalogue(connection, catalogue)

        configuration = CarConfiguration(
            configuration_id="config-1",
            created_at="2026-11-26T00:00:00+00:00",
            component_settings={"aerodynamics": "Low drag"},
            energy_settings={"power_delivery": "Balanced"},
            source="baseline",
            notes=None,
        )
        save_car_configuration(connection, configuration)

        assert load_game_catalogue(connection, catalogue.catalogue_id) == catalogue
        assert load_car_configuration(connection, "config-1") == configuration
    finally:
        connection.close()


def setup_records():
    evaluation = SetupEvaluation(
        evaluation_id="evaluation-1",
        started_at="2026-11-26T00:00:00+00:00",
        original_configuration_id="config-1",
        status="running",
        combinations_expected=27,
        combinations_observed=1,
        restoration_verified=False,
    )
    measurement = SetupMeasurement(
        measurement_id="measurement-1",
        evaluation_id=evaluation.evaluation_id,
        configuration_id="config-1",
        observed_at="2026-11-26T00:00:01+00:00",
        test_name="0-180 km/h",
        value=4.4,
        unit="s",
        category="acceleration",
        setup_role="candidate",
        description="Controlled test",
    )
    return evaluation, measurement


def add_config(connection):
    save_car_configuration(connection, CarConfiguration(
        configuration_id="config-1",
        created_at="2026-11-26T00:00:00+00:00",
        component_settings={"Aerodynamics": "Tow"},
        energy_settings={"Power delivery": "Endurance"},
        source="baseline",
    ))


def test_setup_evaluation_and_measurements_survive_reopen(tmp_path):
    path = tmp_path / "agent.sqlite3"
    evaluation, measurement = setup_records()
    connection = open_database(path)
    add_config(connection)
    save_setup_evaluation(connection, evaluation)
    save_setup_measurement(connection, measurement)
    save_setup_measurement(connection, replace(
        measurement, measurement_id="measurement-2", test_name="Impact",
        value=0, unit=None, category="impact", setup_role="fitted", description=None,
    ))
    evaluation = replace(
        evaluation, status="completed",
        ended_at="2026-11-26T00:01:00+00:00", restoration_verified=True,
    )
    update_setup_evaluation(connection, evaluation)
    connection.close()

    connection = open_database(path)
    try:
        assert load_setup_evaluation(connection, evaluation.evaluation_id) == evaluation
        measurements = load_setup_measurements(connection, evaluation.evaluation_id)
        assert measurements == (
            measurement,
            replace(measurement, measurement_id="measurement-2", test_name="Impact",
                    value=0, unit=None, category="impact", setup_role="fitted",
                    description=None),
        )
    finally:
        connection.close()


@pytest.mark.parametrize("preview", [True, False, None])
def test_setup_measurement_preserves_raw_text_and_preview_provenance(tmp_path, preview):
    path = tmp_path / "agent.sqlite3"
    connection = open_database(path)
    add_config(connection)
    evaluation, measurement = setup_records()
    save_setup_evaluation(connection, evaluation)
    measurement = replace(measurement, raw_text="4.400 s", development_preview=preview)
    save_setup_measurement(connection, measurement)
    connection.close()

    connection = open_database(path)
    try:
        assert load_setup_measurements(connection, evaluation.evaluation_id) == (measurement,)
    finally:
        connection.close()


@pytest.mark.parametrize("preview", [0, 1, "false"])
def test_setup_measurement_rejects_ambiguous_preview_provenance(tmp_path, preview):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        add_config(connection)
        evaluation, measurement = setup_records()
        save_setup_evaluation(connection, evaluation)
        with pytest.raises(ValueError, match="preview"):
            save_setup_measurement(connection, replace(measurement, development_preview=preview))
    finally:
        connection.close()


def test_legacy_setup_measurement_migration_preserves_data_and_unknown_preview(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    connection = sqlite3.connect(path)
    connection.executescript("""
        CREATE TABLE setup_measurements (
            measurement_id TEXT PRIMARY KEY, evaluation_id TEXT NOT NULL,
            configuration_id TEXT NOT NULL, observed_at TEXT NOT NULL,
            test_name TEXT NOT NULL, value REAL NOT NULL, unit TEXT,
            category TEXT NOT NULL, setup_role TEXT NOT NULL, description TEXT, evidence_ref TEXT
        );
        INSERT INTO setup_measurements VALUES (
            'measurement-1', 'evaluation-1', 'config-1', '2026-11-26T00:00:01+00:00',
            '0-180 km/h', 4.4, 's', 'acceleration', 'candidate', 'Controlled test', NULL
        );
    """)
    connection.close()
    connection = open_database(path)
    try:
        add_config(connection)
        evaluation, measurement = setup_records()
        save_setup_evaluation(connection, evaluation)
        assert load_setup_measurements(connection, evaluation.evaluation_id) == (measurement,)
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        connection.close()


def test_setup_measurement_batch_is_atomic_on_constraint_failure(tmp_path):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        add_config(connection)
        evaluation, measurement = setup_records()
        save_setup_evaluation(connection, evaluation)
        with pytest.raises(sqlite3.IntegrityError):
            save_setup_measurements(connection, (measurement, measurement))
        assert load_setup_measurements(connection, evaluation.evaluation_id) == ()
    finally:
        connection.close()


def test_control_confirmation_is_persisted_bound_and_released(tmp_path):
    path = tmp_path / "agent.sqlite3"
    connection = open_database(path)
    add_config(connection)
    insert_race(connection)
    confirmation = ControlConfirmation(
        confirmation_id="confirmation-1",
        run_id="race-1",
        confirmed_at="2026-11-26T00:00:00+00:00",
        window_title="Agentic Engineering Grand Prix",
        window_handle=100,
        process_id=200,
        executable_path=r"C:\Edge\msedge.exe",
    )
    save_control_confirmation(connection, confirmation)
    link_control_confirmation(connection, "confirmation-1", "race-1")
    release_control_confirmation(
        connection, "confirmation-1", "2026-11-26T00:02:00+00:00", "owner_withdrew"
    )
    connection.close()

    connection = open_database(path)
    try:
        saved = load_control_confirmation(connection, "confirmation-1")
        assert saved == replace(
            confirmation, confirmed_at="2026-11-26T00:00:00.000000+00:00",
            race_id="race-1", released_at="2026-11-26T00:02:00.000000+00:00",
            release_reason="owner_withdrew",
        )
        with pytest.raises(ValueError, match="released"):
            release_control_confirmation(
                connection, "confirmation-1", "2026-11-26T00:03:00+00:00", "run_ended"
            )
        with pytest.raises(ValueError, match="released"):
            link_control_confirmation(connection, "confirmation-1", "race-1")
    finally:
        connection.close()


def test_control_confirmation_rejects_invalid_release_and_missing_records(tmp_path):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        confirmation = ControlConfirmation(
            "confirmation-1", "race-1", "2026-11-26T00:00:00+00:00",
            "Game", 100, 200, r"C:\Edge\msedge.exe",
        )
        save_control_confirmation(connection, confirmation)
        with pytest.raises(ValueError, match="before"):
            release_control_confirmation(
                connection, "confirmation-1", "2026-11-25T00:00:00+00:00", "owner_withdrew"
            )
        with pytest.raises(sqlite3.IntegrityError):
            release_control_confirmation(
                connection, "confirmation-1", "2026-11-26T00:01:00+00:00", "unknown"
            )
        with pytest.raises(LookupError, match="missing"):
            load_control_confirmation(connection, "missing")
        with pytest.raises(LookupError, match="missing"):
            link_control_confirmation(connection, "missing", "race-1")
    finally:
        connection.close()


def test_control_confirmation_cannot_link_to_multiple_races_or_share_a_race(tmp_path):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        add_config(connection)
        insert_race(connection, race_id="race-1")
        insert_race(connection, race_id="race-2")
        first = ControlConfirmation(
            "confirmation-1", "race-1", "2026-11-26T00:00:00+00:00",
            "Game", 100, 200, r"C:\Edge\msedge.exe",
        )
        save_control_confirmation(connection, first)
        with pytest.raises(sqlite3.IntegrityError):
            save_control_confirmation(connection, replace(first, confirmation_id="duplicate"))
        save_control_confirmation(connection, replace(first, confirmation_id="confirmation-2", run_id="race-2"))
        link_control_confirmation(connection, "confirmation-1", "race-1")
        with pytest.raises(ValueError, match="linked"):
            link_control_confirmation(connection, "confirmation-1", "race-2")
        with pytest.raises(ValueError, match="run"):
            link_control_confirmation(connection, "confirmation-2", "race-1")
    finally:
        connection.close()


def test_control_confirmation_rejects_misleading_timezone_and_naive_times(tmp_path):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        confirmation = ControlConfirmation(
            "confirmation-1", "race-1", "2026-11-26T00:00:00+00:00",
            "Game", 100, 200, r"C:\Edge\msedge.exe",
        )
        save_control_confirmation(connection, confirmation)
        with pytest.raises(ValueError, match="before"):
            release_control_confirmation(
                connection, "confirmation-1", "2026-11-26T01:00:00+02:00", "owner_withdrew"
            )
        with pytest.raises(ValueError, match="timezone"):
            release_control_confirmation(
                connection, "confirmation-1", "2026-11-26T01:00:00", "owner_withdrew"
            )
        assert load_control_confirmation(connection, "confirmation-1").released_at is None
    finally:
        connection.close()


def test_confirmation_rejects_naive_time_and_accepts_later_time_with_earlier_offset_text(tmp_path):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        confirmation = ControlConfirmation(
            "confirmation-1", "race-1", "2026-11-26T01:00:00+01:00",
            "Game", 100, 200, r"C:\Edge\msedge.exe",
        )
        with pytest.raises(ValueError, match="timezone"):
            save_control_confirmation(connection, replace(confirmation, confirmed_at="2026-11-26T00:00:00"))
        save_control_confirmation(connection, confirmation)
        release_control_confirmation(
            connection, "confirmation-1", "2026-11-26T00:00:00.000001+00:00", "run_ended"
        )
        assert load_control_confirmation(connection, "confirmation-1").release_reason == "run_ended"
    finally:
        connection.close()


def test_confirmation_cannot_link_to_a_race_started_before_owner_approval(tmp_path):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        add_config(connection)
        insert_race(connection)
        connection.execute(
            "UPDATE races SET started_at = '2026-11-25T23:59:00+00:00' WHERE race_id = 'race-1'"
        )
        connection.commit()
        confirmation = ControlConfirmation(
            "confirmation-1", "race-1", "2026-11-26T00:00:00+00:00",
            "Game", 100, 200, r"C:\Edge\msedge.exe",
        )
        save_control_confirmation(connection, confirmation)
        with pytest.raises(ValueError, match="before"):
            link_control_confirmation(connection, "confirmation-1", "race-1")
    finally:
        connection.close()


def test_linked_confirmation_rejects_race_start_before_approval(tmp_path):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        add_config(connection)
        insert_race(connection)
        save_control_confirmation(connection, ControlConfirmation(
            "confirmation-1", "race-1", "2026-11-26T00:00:00+00:00",
            "Game", 100, 200, r"C:\Edge\msedge.exe",
        ))
        link_control_confirmation(connection, "confirmation-1", "race-1")
        with pytest.raises(sqlite3.IntegrityError, match="before"):
            connection.execute(
                "UPDATE races SET started_at = '2026-11-25T23:59:00+00:00' WHERE race_id = 'race-1'"
            )
    finally:
        connection.close()


def test_linked_confirmation_rejects_submillisecond_earlier_and_naive_start(tmp_path):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        add_config(connection)
        insert_race(connection)
        save_control_confirmation(connection, ControlConfirmation(
            "confirmation-1", "race-1", "2026-11-26T00:00:00.000200+00:00",
            "Game", 100, 200, r"C:\Edge\msedge.exe",
        ))
        link_control_confirmation(connection, "confirmation-1", "race-1")
        for start in ("2026-11-26T00:00:00.000100+00:00", "2026-11-26T00:00:01"):
            with pytest.raises(sqlite3.IntegrityError):
                connection.execute("UPDATE races SET started_at = ? WHERE race_id = 'race-1'", (start,))
        connection.execute(
            "UPDATE races SET started_at = '2026-11-25T23:00:00.000201-01:00' WHERE race_id = 'race-1'"
        )
    finally:
        connection.close()


def test_release_normalizes_legacy_offset_confirmation_without_losing_its_instant(tmp_path):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        connection.execute(
            """INSERT INTO control_confirmations (
                confirmation_id, run_id, confirmed_at, window_title, window_handle,
                process_id, executable_path, permitted_keys_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            ("legacy", "race-1", "2026-11-26T01:00:00+01:00", "Game", 100, 200,
             r"C:\Edge\msedge.exe", '["Up","Down","Space"]'),
        )
        connection.commit()
        release_control_confirmation(
            connection, "legacy", "2026-11-26T00:00:00.000001+00:00", "owner_withdrew"
        )
        saved = load_control_confirmation(connection, "legacy")
        assert saved.confirmed_at == "2026-11-26T00:00:00.000000+00:00"
        assert saved.released_at == "2026-11-26T00:00:00.000001+00:00"
    finally:
        connection.close()


@pytest.mark.parametrize("changes", [
    {"combinations_expected": 0},
    {"combinations_observed": 28},
    {"combinations_observed": -1},
    {"status": "completed", "ended_at": None},
    {"status": "interrupted", "invalid_reason": None},
    {"ended_at": "2026-11-25T00:00:00+00:00"},
    {"original_configuration_id": "missing"},
])
def test_setup_evaluation_rejects_invalid_records(tmp_path, changes):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        add_config(connection)
        evaluation, _ = setup_records()
        with pytest.raises(sqlite3.IntegrityError):
            save_setup_evaluation(connection, replace(evaluation, **changes))
    finally:
        connection.close()


@pytest.mark.parametrize("changes", [
    {"evaluation_id": "missing"},
    {"configuration_id": "missing"},
    {"category": "unknown"},
    {"setup_role": "preview"},
])
def test_setup_measurement_rejects_invalid_references_and_categories(tmp_path, changes):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        add_config(connection)
        evaluation, measurement = setup_records()
        save_setup_evaluation(connection, evaluation)
        with pytest.raises(sqlite3.IntegrityError):
            save_setup_measurement(connection, replace(measurement, **changes))
    finally:
        connection.close()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_setup_measurement_rejects_nonfinite_values(tmp_path, value):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        add_config(connection)
        evaluation, measurement = setup_records()
        save_setup_evaluation(connection, evaluation)
        with pytest.raises(ValueError, match="finite"):
            save_setup_measurement(connection, replace(measurement, value=value))
    finally:
        connection.close()


def test_loading_missing_setup_evaluation_reports_error(tmp_path):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        with pytest.raises(LookupError, match="missing"):
            load_setup_evaluation(connection, "missing")
        with pytest.raises(LookupError, match="missing"):
            load_setup_measurements(connection, "missing")
        evaluation, _ = setup_records()
        with pytest.raises(LookupError, match="missing"):
            update_setup_evaluation(connection, replace(evaluation, evaluation_id="missing"))
    finally:
        connection.close()


@pytest.mark.parametrize("changes", [
    {"started_at": "2026-11-25T00:00:00+00:00"},
    {"original_configuration_id": "different"},
    {"combinations_expected": 28},
])
def test_setup_update_cannot_rewrite_original_evaluation_evidence(tmp_path, changes):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        add_config(connection)
        evaluation, _ = setup_records()
        save_setup_evaluation(connection, evaluation)
        with pytest.raises(ValueError, match="original"):
            update_setup_evaluation(connection, replace(evaluation, **changes))
        assert load_setup_evaluation(connection, evaluation.evaluation_id) == evaluation
    finally:
        connection.close()


def setup_recommendation():
    return SetupRecommendation(
        recommendation_id="recommendation-1",
        evaluation_id="evaluation-1",
        configuration_id="config-1",
        created_at="2026-11-26T00:01:00+00:00",
        method_version="provisional-v1",
        rationale="Lower measured charge use, with a top-speed trade-off.",
        status="provisional",
    )


def insert_race(connection, *, race_id="race-1", configuration="config-1",
                verified=1, hits=0, status="ended", reason="charge_empty"):
    connection.execute(
        """
        INSERT INTO races (
            race_id, configuration_id, target_distance, game_verified, hits_taken,
            status, end_reason, ended_at, distance_completed, duration_seconds
        ) VALUES (?, ?, 1480, ?, ?, ?, ?, '2026-11-26T00:03:00+00:00', 1000, 100)
        """,
        (race_id, configuration, verified, hits, status, reason),
    )
    connection.commit()


def test_setup_recommendation_round_trip_and_explicit_confirmation(tmp_path):
    path = tmp_path / "agent.sqlite3"
    connection = open_database(path)
    add_config(connection)
    evaluation, _ = setup_records()
    save_setup_evaluation(connection, evaluation)
    recommendation = setup_recommendation()
    save_setup_recommendation(connection, recommendation)
    insert_race(connection)
    assert load_setup_recommendation(connection, recommendation.recommendation_id) == recommendation
    confirmed = replace(
        recommendation, status="verified", confirming_race_id="race-1",
        owner_approved_at="2026-11-26T00:02:00+00:00",
    )
    update_setup_recommendation(connection, confirmed)
    connection.close()
    connection = open_database(path)
    try:
        assert load_setup_recommendation(connection, recommendation.recommendation_id) == confirmed
    finally:
        connection.close()


@pytest.mark.parametrize(("verified", "hits", "status", "reason"), [
    (0, 0, "ended", "charge_empty"),
    (1, 1, "ended", "charge_empty"),
    (1, None, "ended", "charge_empty"),
    (1, 0, "interrupted", "charge_empty"),
    (1, 0, "ended", "ended_after_hit"),
])
def test_recommendation_cannot_be_confirmed_by_nonclean_race(
    tmp_path, verified, hits, status, reason
):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        add_config(connection)
        evaluation, _ = setup_records()
        save_setup_evaluation(connection, evaluation)
        recommendation = setup_recommendation()
        save_setup_recommendation(connection, recommendation)
        insert_race(connection, verified=verified, hits=hits, status=status, reason=reason)
        confirmed = replace(recommendation, status="verified", confirming_race_id="race-1")
        with pytest.raises(sqlite3.IntegrityError):
            update_setup_recommendation(connection, confirmed)
        with pytest.raises(sqlite3.IntegrityError):
            save_setup_recommendation(connection, replace(confirmed, recommendation_id="other"))
    finally:
        connection.close()


@pytest.mark.parametrize(("column", "value"), [
    ("game_verified", 0), ("hits_taken", None), ("status", "invalid"),
    ("end_reason", "ended_after_hit"), ("configuration_id", "config-2"),
])
def test_confirmation_requires_same_configuration_and_cannot_outlive_race_evidence(
    tmp_path, column, value
):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        add_config(connection)
        save_car_configuration(connection, CarConfiguration(
            "config-2", "2026-11-26T00:00:00+00:00", {}, {}, "experiment"
        ))
        evaluation, _ = setup_records()
        save_setup_evaluation(connection, evaluation)
        recommendation = setup_recommendation()
        save_setup_recommendation(connection, recommendation)
        insert_race(connection, race_id="wrong-race", configuration="config-2")
        with pytest.raises(sqlite3.IntegrityError):
            update_setup_recommendation(
                connection, replace(recommendation, status="verified", confirming_race_id="wrong-race")
            )
        insert_race(connection)
        confirmed = replace(recommendation, status="verified", confirming_race_id="race-1")
        update_setup_recommendation(connection, confirmed)
        with pytest.raises(sqlite3.IntegrityError, match="change recommendation status"):
            connection.execute(f"UPDATE races SET {column} = ? WHERE race_id = 'race-1'", (value,))
        update_setup_recommendation(connection, replace(confirmed, status="provisional",
                                                        confirming_race_id=None))
        connection.execute(f"UPDATE races SET {column} = ? WHERE race_id = 'race-1'", (value,))
    finally:
        connection.close()


@pytest.mark.parametrize("changes", [
    {"status": "verified"},
    {"status": "unknown"},
    {"evaluation_id": "missing"},
    {"configuration_id": "missing"},
    {"rationale": ""},
])
def test_recommendation_rejects_invalid_records(tmp_path, changes):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        add_config(connection)
        evaluation, _ = setup_records()
        save_setup_evaluation(connection, evaluation)
        with pytest.raises(sqlite3.IntegrityError):
            save_setup_recommendation(connection, replace(setup_recommendation(), **changes))
    finally:
        connection.close()


def test_recommendation_update_preserves_original_evidence_and_reports_missing(tmp_path):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        add_config(connection)
        evaluation, _ = setup_records()
        save_setup_evaluation(connection, evaluation)
        recommendation = setup_recommendation()
        save_setup_recommendation(connection, recommendation)
        with pytest.raises(ValueError, match="original"):
            update_setup_recommendation(connection, replace(recommendation, rationale="rewritten"))
        with pytest.raises(LookupError, match="missing"):
            load_setup_recommendation(connection, "missing")
        with pytest.raises(LookupError, match="missing"):
            update_setup_recommendation(connection, replace(recommendation, recommendation_id="missing"))
    finally:
        connection.close()
