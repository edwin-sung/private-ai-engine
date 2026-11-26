from dataclasses import replace
import sqlite3

import pytest

from formula_e_agent.persistence.database import initialize_database, open_database
from formula_e_agent.persistence.repository import (
    CarConfiguration,
    DrivingDecision,
    RoadFeatureObservation,
    load_road_feature_observations,
    save_car_configuration,
    save_driving_decision,
    save_road_feature_observation,
)


@pytest.fixture
def database(tmp_path):
    connection = open_database(tmp_path / "features.sqlite3")
    save_car_configuration(connection, CarConfiguration(
        "config", "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
    ))
    connection.executemany(
        "INSERT INTO races (race_id, configuration_id, target_distance) VALUES (?, 'config', 1480)",
        [("race",), ("other",)],
    )
    connection.commit()
    save_driving_decision(connection, DrivingDecision(
        "decision", "other", "2026-11-26T00:00:00+00:00", 10,
        {"lane": 2}, "none", {"kind": "hold"},
    ))
    yield connection
    connection.close()


def observation(identifier="feature", distance=100):
    return RoadFeatureObservation(
        observation_id=identifier, race_id="race", kind="surge_strip",
        route_distance=distance, lane=2, coverage="whole",
        distance_interval={"start": 99, "end": 101},
        speed_effect=3, energy_effect=-2, time_effect=None,
    )


def test_observations_survive_reopen_and_are_ordered_by_distance(database):
    save_road_feature_observation(database, observation("second", 200))
    save_road_feature_observation(database, observation("first", 100))
    path = database.execute("PRAGMA database_list").fetchone()["file"]
    reopened = open_database(path)
    try:
        records = load_road_feature_observations(reopened, "race")
        assert [item.observation_id for item in records] == ["first", "second"]
        assert records[0] == observation("first", 100)
        assert load_road_feature_observations(reopened, "other") == ()
    finally:
        reopened.close()


@pytest.mark.parametrize("changes", [
    {"observation_id": ""},
    {"race_id": ""},
    {"kind": "invented"},
    {"route_distance": -1},
    {"route_distance": float("inf")},
    {"route_distance": True},
    {"lane": 4},
    {"lane": True},
    {"coverage": "unknown"},
    {"kind": "car", "coverage": "whole"},
    {"distance_interval": {"start": float("nan")}},
    {"distance_interval": []},
    {"distance_interval": {"start": 2, "end": 1}},
    {"distance_interval": {"start": -1}},
    {"distance_interval": {"unexpected": 1}},
    {"speed_effect": float("nan")},
    {"energy_effect": float("inf")},
    {"time_effect": True},
])
def test_invalid_observation_is_rejected_without_partial_record(database, changes):
    with pytest.raises((ValueError, TypeError)):
        save_road_feature_observation(database, replace(observation(), **changes))
    assert load_road_feature_observations(database, "race") == ()


def test_observation_rejects_missing_race_or_decision_from_another_race(database):
    with pytest.raises(LookupError):
        save_road_feature_observation(database, replace(observation(), race_id="missing"))
    with pytest.raises(ValueError, match="race"):
        save_road_feature_observation(database, replace(observation(), decision_id="decision"))
    with pytest.raises(LookupError):
        save_road_feature_observation(database, replace(observation(), decision_id="missing"))
    assert load_road_feature_observations(database, "race") == ()


def test_observation_can_reference_a_decision_from_the_same_race(database):
    save_driving_decision(database, DrivingDecision(
        "own-decision", "race", "2026-11-26T00:00:00+00:00", 10,
        {"lane": 2}, "none", {"kind": "hold"},
    ))
    original = replace(observation(), decision_id="own-decision")
    save_road_feature_observation(database, original)
    assert load_road_feature_observations(database, "race") == (original,)


def test_database_prevents_linked_observation_from_drifting_to_another_race(database):
    save_driving_decision(database, DrivingDecision(
        "own-decision", "race", "2026-11-26T00:00:00+00:00", 10,
        {"lane": 2}, "none", {"kind": "hold"},
    ))
    save_road_feature_observation(database, replace(observation(), decision_id="own-decision"))
    with pytest.raises(sqlite3.IntegrityError, match="same race"):
        database.execute(
            "UPDATE road_feature_observations SET race_id = 'other' WHERE observation_id = 'feature'"
        )
    with pytest.raises(sqlite3.IntegrityError, match="same race"):
        database.execute(
            "UPDATE driving_decisions SET race_id = 'other' WHERE decision_id = 'own-decision'"
        )
    with pytest.raises(sqlite3.IntegrityError, match="same race"):
        database.execute(
            """INSERT INTO road_feature_observations
               (observation_id, race_id, decision_id, kind, route_distance)
               VALUES ('bad', 'other', 'own-decision', 'car', 10)"""
        )


def test_legacy_cross_race_link_is_reported_without_rewriting_it(database):
    database.execute("DROP TRIGGER road_feature_decision_race_insert")
    database.execute(
        """INSERT INTO road_feature_observations
           (observation_id, race_id, decision_id, kind, route_distance)
           VALUES ('legacy', 'race', 'decision', 'car', 10)"""
    )
    database.commit()
    initialize_database(database)
    with pytest.raises(ValueError, match="different race"):
        load_road_feature_observations(database, "race")
    assert database.execute(
        "SELECT decision_id FROM road_feature_observations WHERE observation_id = 'legacy'"
    ).fetchone()["decision_id"] == "decision"


def test_observation_save_does_not_commit_caller_transaction(database):
    database.execute("UPDATE races SET hits_taken = 1 WHERE race_id = 'race'")
    save_road_feature_observation(database, observation())
    database.rollback()
    assert load_road_feature_observations(database, "race") == ()
    assert database.execute(
        "SELECT hits_taken FROM races WHERE race_id = 'race'"
    ).fetchone()["hits_taken"] is None
