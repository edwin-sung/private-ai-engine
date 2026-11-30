import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from formula_e_agent.experiments.finalisation import (
    classify_terminal,
    finalise_race,
    interrupt_race,
)
from formula_e_agent.experiments.runner import rank_recorded_races
from formula_e_agent.perception.hud import HudObservation, ResultObservation, ResultTelemetry
from formula_e_agent.persistence.database import open_database
from formula_e_agent.persistence.repository import CarConfiguration, save_car_configuration

STARTED = datetime(2026, 11, 26, 0, 0, tzinfo=timezone.utc)
ENDED = STARTED + timedelta(minutes=3)


def telemetry(**overrides):
    values = dict(hits_taken=0, running_time_seconds=120.0, strips_taken=4, strips_seen=5)
    values.update(overrides)
    return ResultTelemetry(**values)


def verified(reason="charge_empty", **overrides):
    return ResultObservation("verified", telemetry(**overrides), reason)


def hud(distance=900.0):
    return HudObservation(distance_km=distance)


@pytest.fixture
def database(tmp_path):
    connection = open_database(tmp_path / "finalise.sqlite3")
    save_car_configuration(connection, CarConfiguration(
        "config", "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
    ))
    connection.execute(
        "INSERT INTO races (race_id, configuration_id, target_distance, started_at) "
        "VALUES ('race', 'config', 1480, ?)", (STARTED.isoformat(),),
    )
    connection.commit()
    yield connection
    connection.close()


def race(database):
    return dict(database.execute("SELECT * FROM races WHERE race_id = 'race'").fetchone())


def end(database, result, *, final_hud=hud(), finish=False, at=ENDED):
    return finalise_race(
        database, "race", result=result, final_hud=final_hud, finish_observed=finish, ended_at=at
    )


def test_a_verified_battery_ending_records_an_ended_race_that_ranks(database):
    classification = end(database, verified())

    row = race(database)
    assert classification.outcome == "ended"
    assert (row["status"], row["end_reason"], row["game_verified"]) == ("ended", "charge_empty", 1)
    assert (row["distance_completed"], row["duration_seconds"], row["hits_taken"]) == (900.0, 120.0, 0)
    assert json.loads(row["run_telemetry_json"])["strips_taken"] == 4
    assert [item.race_id for item in rank_recorded_races(database).ranked] == ["race"]


def test_a_verified_hit_ending_is_recorded_but_never_ranked(database):
    end(database, verified("ended_after_hit", hits_taken=1))

    assert (race(database)["status"], race(database)["end_reason"]) == ("ended", "ended_after_hit")
    assert rank_recorded_races(database).ranked == ()


def test_a_hit_ending_without_a_recorded_hit_is_invalid(database):
    for hits in (0, None):
        row_id = f"race-{hits}"
        database.execute(
            "INSERT INTO races (race_id, configuration_id, target_distance, started_at) "
            "VALUES (?, 'config', 1480, ?)", (row_id, STARTED.isoformat()),
        )
        result = finalise_race(
            database, row_id, result=verified("ended_after_hit", hits_taken=hits),
            final_hud=hud(), finish_observed=False, ended_at=ENDED,
        )
        assert result.outcome == "invalid"
        stored = database.execute("SELECT * FROM races WHERE race_id = ?", (row_id,)).fetchone()
        assert (stored["status"], stored["game_verified"], stored["end_reason"]) == ("invalid", 0, None)
        assert stored["invalid_reason"]


def test_reaching_cambridge_needs_a_finish_overlay_and_the_full_route(database):
    assert classify_terminal(
        verified(None), final_hud=hud(1479.9), finish_observed=True, target_distance_km=1480
    ).outcome == "invalid"
    done = classify_terminal(
        verified(None), final_hud=hud(1480.0), finish_observed=True, target_distance_km=1480
    )

    assert (done.outcome, done.end_reason) == ("ended", "reached_cambridge")


@pytest.mark.parametrize(
    "result,final_hud,finish",
    [
        (verified(None), hud(), False),
        (verified("charge_empty"), hud(1480.0), True),
        (verified(), None, False),
        (verified(), HudObservation(), False),
        (verified(running_time_seconds=None), hud(), False),
        (verified(running_time_seconds=0.0), hud(), False),
        (ResultObservation("unknown", ResultTelemetry(), None), hud(), False),
    ],
)
def test_missing_or_conflicting_evidence_is_invalid_not_guessed(result, final_hud, finish):
    classification = classify_terminal(
        result, final_hud=final_hud, finish_observed=finish, target_distance_km=1480
    )

    assert classification.outcome == "invalid" and classification.reason
    assert not classification.game_verified


@pytest.mark.parametrize("result", [None, ResultObservation("pending", ResultTelemetry(), None)])
def test_an_unverified_result_stays_pending_and_cannot_be_finalised(database, result):
    assert classify_terminal(
        result, final_hud=hud(), finish_observed=False, target_distance_km=1480
    ).outcome == "pending"
    with pytest.raises(ValueError):
        end(database, result)

    assert race(database)["status"] == "running"


def test_a_race_can_only_be_finalised_once_while_running(database):
    end(database, verified())

    with pytest.raises(ValueError):
        end(database, verified("ended_after_hit", hits_taken=1))
    with pytest.raises(LookupError):
        finalise_race(
            database, "missing", result=verified(), final_hud=hud(), finish_observed=False,
            ended_at=ENDED,
        )

    assert race(database)["end_reason"] == "charge_empty"


def test_an_end_before_the_start_is_rejected_and_leaves_the_race_running(database):
    with pytest.raises(ValueError):
        end(database, verified(), at=STARTED - timedelta(seconds=1))
    with pytest.raises(ValueError):
        end(database, verified(), at=datetime(2026, 11, 26, 3, 0))

    assert race(database)["status"] == "running"


def test_interrupting_records_the_reason_and_excludes_the_race_from_ranking(database):
    interrupt_race(database, "race", "keyboard focus was lost", ended_at=ENDED)

    row = race(database)
    assert (row["status"], row["invalid_reason"], row["game_verified"]) == (
        "interrupted", "keyboard focus was lost", 0
    )
    assert rank_recorded_races(database).ranked == ()
    with pytest.raises(ValueError):
        interrupt_race(database, "race", "again", ended_at=ENDED)
    with pytest.raises(ValueError):
        interrupt_race(database, "race", " ", ended_at=ENDED)


@pytest.mark.parametrize("target", [0, -1, float("nan"), True])
def test_an_invalid_route_length_is_rejected(target):
    with pytest.raises(ValueError):
        classify_terminal(verified(), final_hud=hud(), finish_observed=False, target_distance_km=target)
