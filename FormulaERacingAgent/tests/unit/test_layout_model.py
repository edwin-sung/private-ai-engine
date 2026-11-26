import pytest

from formula_e_agent.persistence.database import open_database
from formula_e_agent.persistence.repository import (
    CarConfiguration,
    RoadFeatureObservation,
    save_car_configuration,
    save_road_feature_observation,
)
from formula_e_agent.strategy.layout_model import compare_recorded_layouts


@pytest.fixture
def database(tmp_path):
    connection = open_database(tmp_path / "layout.sqlite3")
    save_car_configuration(connection, CarConfiguration("config", "2026-11-26", {}, {}, "baseline"))
    connection.executemany(
        "INSERT INTO races (race_id, configuration_id, target_distance) VALUES (?, 'config', ?)",
        [("first", 1480), ("second", 1480), ("different-route", 1500)],
    )
    connection.commit()
    yield connection
    connection.close()


def observe(connection, identifier, race, distance, *, lane=2, kind="surge_strip"):
    save_road_feature_observation(connection, RoadFeatureObservation(
        observation_id=identifier, race_id=race, kind=kind, route_distance=distance, lane=lane,
    ))


def test_compares_unique_matching_observations_without_asserting_repeatability(database):
    observe(database, "a", "first", 100)
    observe(database, "b", "second", 100.5)
    observe(database, "different-lane", "second", 100, lane=1)
    result = compare_recorded_layouts(database, "first", "second", tolerance_km=1)
    assert [(pair.first.observation_id, pair.second.observation_id) for pair in result.matches] == [("a", "b")]
    assert [item.observation_id for item in result.unmatched_second] == ["different-lane"]
    assert result.ambiguous_first == ()
    assert result.ambiguous_second == ()


def test_duplicate_candidates_are_ambiguous_and_unknown_lanes_are_not_compared(database):
    observe(database, "a", "first", 100)
    observe(database, "b", "second", 100)
    observe(database, "c", "second", 100.5)
    observe(database, "unknown", "first", 200, lane=None)
    result = compare_recorded_layouts(database, "first", "second", tolerance_km=1)
    assert result.matches == ()
    assert [item.observation_id for item in result.ambiguous_first] == ["a"]
    assert {item.observation_id for item in result.ambiguous_second} == {"b", "c"}
    assert [item.observation_id for item in result.unusable_first] == ["unknown"]
    assert result.unmatched_first == ()


def test_distance_boundary_and_competing_first_observations_are_not_matched(database):
    observe(database, "a", "first", 99)
    observe(database, "b", "first", 101)
    observe(database, "c", "second", 100)
    observe(database, "different-kind", "second", 99, kind="car")
    result = compare_recorded_layouts(database, "first", "second", tolerance_km=1)
    assert result.matches == ()
    assert {item.observation_id for item in result.ambiguous_first} == {"a", "b"}
    assert [item.observation_id for item in result.ambiguous_second] == ["c"]
    assert [item.observation_id for item in result.unmatched_second] == ["different-kind"]


def test_nonfinite_persisted_route_distance_is_reported_as_invalid(database):
    observe(database, "bad", "first", 1)
    database.execute("UPDATE road_feature_observations SET route_distance = ? WHERE observation_id = 'bad'",
                     (float("inf"),))
    with pytest.raises(ValueError, match="observation"):
        compare_recorded_layouts(database, "first", "second", tolerance_km=1)


@pytest.mark.parametrize("tolerance", [0, -1, float("nan"), float("inf"), True])
def test_invalid_tolerance_is_rejected(database, tolerance):
    with pytest.raises(ValueError, match="tolerance"):
        compare_recorded_layouts(database, "first", "second", tolerance_km=tolerance)


def test_requires_distinct_known_races_with_matching_targets(database):
    with pytest.raises(ValueError, match="distinct"):
        compare_recorded_layouts(database, "first", "first", tolerance_km=1)
    with pytest.raises(LookupError):
        compare_recorded_layouts(database, "first", "missing", tolerance_km=1)
    with pytest.raises(ValueError, match="target"):
        compare_recorded_layouts(database, "first", "different-route", tolerance_km=1)
