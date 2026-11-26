import pytest

from formula_e_agent.experiments.runner import rank_recorded_races
from formula_e_agent.persistence.database import open_database
from formula_e_agent.persistence.repository import CarConfiguration, save_car_configuration


def insert_race(connection, race_id, *, distance=1000, seconds=100, target=1480,
                status="ended", reason="charge_empty", verified=1, hits=0, config="config-1",
                started_at="2026-11-26T00:00:00+00:00"):
    connection.execute(
        """INSERT INTO races (
            race_id, configuration_id, target_distance, distance_completed, duration_seconds,
            status, end_reason, game_verified, hits_taken, started_at, ended_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (race_id, config, target, distance, seconds, status, reason, verified, hits,
         started_at, "2026-11-26T00:03:00+00:00" if status == "ended" else None),
    )
    connection.commit()


@pytest.fixture
def database(tmp_path):
    connection = open_database(tmp_path / "races.sqlite3")
    for identifier in ("config-1", "config-2"):
        save_car_configuration(connection, CarConfiguration(
            identifier, "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
        ))
    yield connection
    connection.close()


def test_distance_first_ties_on_time_and_fastest_full_route(database):
    insert_race(database, "short", distance=1300, seconds=50)
    insert_race(database, "slow", distance=1480, seconds=150, reason="reached_cambridge")
    insert_race(database, "fast", distance=1480, seconds=140, reason="reached_cambridge", config="config-2")
    insert_race(database, "longer", distance=1481, seconds=160, reason="reached_cambridge")
    result = rank_recorded_races(database)
    assert [race.race_id for race in result.ranked] == ["longer", "fast", "slow", "short"]
    assert result.fastest_full_route.race_id == "fast"
    assert result.ranked[1].configuration_id == "config-2"


def test_hit_unknown_unverified_and_interrupted_are_excluded(database):
    insert_race(database, "hit", distance=1480, reason="ended_after_hit", hits=1)
    insert_race(database, "unknown-hit", hits=None)
    insert_race(database, "unverified", verified=0)
    insert_race(database, "interrupted", status="interrupted", reason=None)
    insert_race(database, "unknown-start", started_at=None)
    insert_race(database, "valid")
    result = rank_recorded_races(database)
    assert [race.race_id for race in result.ranked] == ["valid"]
    assert {race.race_id for race in result.excluded} == {
        "hit", "unknown-hit", "unverified", "interrupted", "unknown-start"
    }
    assert result.fastest_full_route is None


def test_scopes_and_route_mismatch_are_explicit(database):
    insert_race(database, "one", config="config-1")
    insert_race(database, "other-route", config="config-2", target=1500)
    with pytest.raises(ValueError, match="target"):
        rank_recorded_races(database)
    result = rank_recorded_races(database, configuration_id="config-1")
    assert [race.race_id for race in result.ranked] == ["one"]
    assert rank_recorded_races(database, policy_version_id="unknown").ranked == ()


def test_empty_and_nonfinite_results_are_not_reported_as_success(database):
    assert rank_recorded_races(database).ranked == ()
    insert_race(database, "nonfinite", distance=float("inf"))
    result = rank_recorded_races(database)
    assert result.ranked == ()
    assert result.excluded[0].race_id == "nonfinite"


def test_policy_filter_selects_only_that_policys_recorded_races(database):
    database.execute(
        """INSERT INTO policy_versions (policy_version_id, version, created_at, method)
           VALUES ('policy-1', 'v1', '2026-11-26T00:00:00+00:00', 'rules')"""
    )
    insert_race(database, "policy-race")
    insert_race(database, "manual-race")
    database.execute("UPDATE races SET policy_version_id = 'policy-1' WHERE race_id = 'policy-race'")
    database.commit()
    result = rank_recorded_races(database, policy_version_id="policy-1")
    assert [race.race_id for race in result.ranked] == ["policy-race"]


def test_experiment_filter_limits_ranking_and_preserves_exclusions(database):
    database.execute(
        """INSERT INTO experiments VALUES
           ('experiment', '2026-11-26', 'config-1', '{}', NULL, 'planned', 'compare')"""
    )
    insert_race(database, "included", distance=900)
    insert_race(database, "hit", reason="ended_after_hit", hits=1)
    insert_race(database, "unrelated", distance=1480, config="config-2", target=1500)
    database.executemany(
        "UPDATE races SET experiment_id = 'experiment' WHERE race_id = ?",
        [("included",), ("hit",)],
    )
    database.commit()
    result = rank_recorded_races(database, experiment_id="experiment")
    assert [race.race_id for race in result.ranked] == ["included"]
    assert [race.race_id for race in result.excluded] == ["hit"]
    assert rank_recorded_races(database, experiment_id="experiment", configuration_id="config-2").ranked == ()
    assert rank_recorded_races(database, experiment_id="missing").ranked == ()
    with pytest.raises(ValueError, match="filters"):
        rank_recorded_races(database, experiment_id="")
