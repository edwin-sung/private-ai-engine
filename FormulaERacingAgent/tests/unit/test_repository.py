from dataclasses import replace
import sqlite3

import pytest

from formula_e_agent.persistence.database import open_database
from formula_e_agent.persistence.repository import (
    CarConfiguration,
    SetupEvaluation,
    SetupMeasurement,
    SetupRecommendation,
    load_car_configuration,
    load_game_catalogue,
    load_setup_evaluation,
    load_setup_measurements,
    load_setup_recommendation,
    save_car_configuration,
    save_game_catalogue,
    save_setup_evaluation,
    save_setup_measurement,
    save_setup_recommendation,
    update_setup_evaluation,
    update_setup_recommendation,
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


def test_confirmation_requires_same_configuration_and_cannot_outlive_race_evidence(tmp_path):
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
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("UPDATE races SET game_verified = 0 WHERE race_id = 'race-1'")
        update_setup_recommendation(connection, replace(confirmed, status="provisional",
                                                        confirming_race_id=None))
        connection.execute("UPDATE races SET game_verified = 0 WHERE race_id = 'race-1'")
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
