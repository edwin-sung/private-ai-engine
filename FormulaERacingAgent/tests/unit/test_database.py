import sqlite3

import pytest

from formula_e_agent.persistence.database import open_database


def test_database_initializes_schema_and_enables_foreign_keys(tmp_path):
    database_path = tmp_path / "agent.sqlite3"

    connection = open_database(database_path)
    try:
        tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }

        assert {
            "game_catalogues",
            "car_configurations",
            "experiments",
            "races",
            "driving_decisions",
            "road_feature_observations",
            "policy_versions",
        } <= tables
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        connection.close()


def test_races_reject_missing_car_configuration(tmp_path):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                """
                INSERT INTO races (race_id, configuration_id, target_distance)
                VALUES ('race-1', 'missing-config', 1480)
                """
            )
    finally:
        connection.close()


def test_cambridge_result_must_reach_target_distance(tmp_path):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        connection.execute(
            """
            INSERT INTO car_configurations (
                configuration_id, created_at, component_settings_json,
                energy_settings_json, source
            ) VALUES ('config-1', '2026-11-26T00:00:00+00:00', '{}', '{}', 'baseline')
            """
        )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                """
                INSERT INTO races (
                    race_id, configuration_id, started_at, ended_at, status,
                    end_reason, distance_completed, target_distance, duration_seconds
                ) VALUES (
                    'race-1', 'config-1', '2026-11-26T00:00:00+00:00',
                    '2026-11-26T00:01:00+00:00', 'ended', 'reached_cambridge',
                    1479, 1480, 60
                )
                """
            )
    finally:
        connection.close()


def test_database_data_survives_reopen(tmp_path):
    database_path = tmp_path / "agent.sqlite3"
    connection = open_database(database_path)
    connection.execute(
        """
        INSERT INTO game_catalogues (
            catalogue_id, observed_at, screens_json, controls_json,
            race_rules_json, car_options_json
        ) VALUES ('catalogue-1', '2026-11-26T00:00:00+00:00', '[]', '[]', '[]', '[]')
        """
    )
    connection.commit()
    connection.close()

    reopened = open_database(database_path)
    try:
        row = reopened.execute(
            "SELECT catalogue_id FROM game_catalogues"
        ).fetchone()
        assert row["catalogue_id"] == "catalogue-1"
    finally:
        reopened.close()


def test_unknown_race_metrics_remain_unavailable(tmp_path):
    connection = open_database(tmp_path / "agent.sqlite3")
    try:
        connection.execute(
            """
            INSERT INTO car_configurations (
                configuration_id, created_at, component_settings_json,
                energy_settings_json, source
            ) VALUES ('config-1', '2026-11-26T00:00:00+00:00', '{}', '{}', 'baseline')
            """
        )
        connection.execute(
            """
            INSERT INTO races (race_id, configuration_id, target_distance)
            VALUES ('race-1', 'config-1', 1480)
            """
        )
        row = connection.execute(
            """
            SELECT hits_taken, distance_completed, energy_used, duration_seconds,
                   classification
            FROM races WHERE race_id = 'race-1'
            """
        ).fetchone()

        assert all(value is None for value in row)
    finally:
        connection.close()
