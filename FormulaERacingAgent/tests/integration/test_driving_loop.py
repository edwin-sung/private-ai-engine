from dataclasses import replace

import pytest

from formula_e_agent.control.run_guard import RunSafetyContext
from formula_e_agent.experiments.runner import OfflineDrivingLifecycle, record_offline_step
from formula_e_agent.perception.game_state import GameScreen
from formula_e_agent.persistence.database import open_database
from formula_e_agent.persistence.repository import (
    CarConfiguration,
    load_driving_decisions,
    save_car_configuration,
)
from formula_e_agent.strategy.planner import ApproachingHazard, LaneForecast, PlannerObservation


SAFE = RunSafetyContext(
    owner_enabled=True, organiser_permission=True, visible=True, screen=GameScreen.RUNNING,
    frame_age_ms=10, hits_taken=0, native_foreground_verified=True,
    run_consent_active=True, capture_freshness_verified=True,
)

OBSERVATION = PlannerObservation(
    current_lane=2,
    lanes=(LaneForecast(1, 4, True), LaneForecast(2, 0.8), LaneForecast(3, None)),
    hazard=ApproachingHazard(2, 0.8, True, True, True, False),
)


def lifecycle():
    return OfflineDrivingLifecycle(
        horizon_seconds=2, lane_change_seconds=0.3,
        jump_response_seconds=0.2, safety_margin_seconds=0.1,
    )


def test_offline_lifecycle_uses_guard_then_planner():
    run = lifecycle()
    assert run.step(SAFE, OBSERVATION).action == "lane_up"
    clear = replace(
        OBSERVATION,
        lanes=(LaneForecast(1, 4, True), LaneForecast(2, 3), LaneForecast(3, 4, True)),
        hazard=None,
    )
    assert run.step(SAFE, clear).action == "hold"


@pytest.mark.parametrize("unsafe", [
    replace(SAFE, owner_enabled=False),
    replace(SAFE, organiser_permission=False),
    replace(SAFE, visible=False),
    replace(SAFE, native_foreground_verified=False),
    replace(SAFE, run_consent_active=False),
    replace(SAFE, capture_freshness_verified=False),
    replace(SAFE, frame_age_ms=None),
    replace(SAFE, frame_age_ms=100),
    replace(SAFE, hits_taken=1),
    replace(SAFE, screen=GameScreen.PAUSED),
    replace(SAFE, screen=GameScreen.RESULT),
])
def test_unsafe_state_permanently_stops_run_even_if_state_recovers(unsafe):
    run = lifecycle()
    assert run.step(SAFE, OBSERVATION).action == "lane_up"
    stopped = run.step(unsafe, OBSERVATION)
    assert stopped.action == "stop"
    assert run.step(SAFE, OBSERVATION) == stopped


def test_unknown_forecast_stops_and_cannot_restart_without_a_new_lifecycle():
    run = lifecycle()
    stopped = run.step(SAFE, replace(OBSERVATION, current_lane=None))
    assert stopped.action == "stop"
    assert run.step(SAFE, OBSERVATION) == stopped
    assert lifecycle().step(SAFE, OBSERVATION).action == "lane_up"


def test_invalid_observation_stops_lifecycle_and_propagates_error():
    run = lifecycle()
    with pytest.raises(ValueError):
        run.step(SAFE, replace(OBSERVATION, current_lane=4))
    assert run.step(SAFE, OBSERVATION).action == "stop"


def test_safety_denial_does_not_evaluate_invalid_planner_inputs():
    run = lifecycle()
    stopped = run.step(replace(SAFE, organiser_permission=False), replace(OBSERVATION, current_lane=4))
    assert stopped.action == "stop"
    assert "permission" in stopped.reason


def test_explicit_interruption_is_one_way():
    run = lifecycle()
    assert run.step(SAFE, OBSERVATION).action == "lane_up"
    run.interrupt("capture disconnected")
    stopped = run.step(SAFE, OBSERVATION)
    assert stopped.action == "stop"
    assert "capture disconnected" in stopped.reason


def test_invalid_interruption_still_latches_a_stop():
    run = lifecycle()
    with pytest.raises(ValueError):
        run.interrupt("")
    assert run.step(SAFE, OBSERVATION).action == "stop"


def test_offline_steps_record_proposals_and_unknown_age_stops(tmp_path):
    database = open_database(tmp_path / "offline.sqlite3")
    try:
        save_car_configuration(database, CarConfiguration(
            "config", "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
        ))
        database.execute(
            "INSERT INTO races (race_id, configuration_id, target_distance) VALUES ('race', 'config', 1480)"
        )
        database.commit()
        run = lifecycle()
        proposal = record_offline_step(database, "race", run, SAFE, OBSERVATION)
        stop = record_offline_step(database, "race", run, replace(SAFE, frame_age_ms=None), OBSERVATION)
        assert proposal.decision.action == "lane_up"
        assert stop.decision.action == "stop"
        records = {record.decision_id: record for record in load_driving_decisions(database, "race")}
        assert records[proposal.decision_id].action == {"kind": "lane_up", "status": "proposed"}
        assert records[stop.decision_id].action == {"kind": "stop", "status": "proposed"}
        assert records[stop.decision_id].frame_age_ms is None
        assert records[stop.decision_id].state["safety"]["frame_age_ms"] is None
        assert run.step(SAFE, OBSERVATION).action == "stop"
    finally:
        database.close()


def test_offline_audit_failure_latches_stop_without_returning_a_proposal(tmp_path):
    database = open_database(tmp_path / "offline.sqlite3")
    run = lifecycle()
    try:
        with pytest.raises(LookupError):
            record_offline_step(database, "missing", run, SAFE, OBSERVATION)
        assert run.step(SAFE, OBSERVATION).action == "stop"
    finally:
        database.close()


def test_offline_audit_marks_nonfinite_frame_age_invalid(tmp_path):
    database = open_database(tmp_path / "offline.sqlite3")
    try:
        save_car_configuration(database, CarConfiguration(
            "config", "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
        ))
        database.execute(
            "INSERT INTO races (race_id, configuration_id, target_distance) VALUES ('race', 'config', 1480)"
        )
        database.commit()
        recorded = record_offline_step(
            database, "race", lifecycle(), replace(SAFE, frame_age_ms=float("nan")), OBSERVATION
        )
        assert recorded.decision.action == "stop"
        record = load_driving_decisions(database, "race")[0]
        assert record.frame_age_ms is None
        assert record.state["safety"]["frame_age_ms"] == {"invalid_nonfinite_number": "nan"}
    finally:
        database.close()


def test_offline_planner_exception_records_failure_and_preserves_original_error(tmp_path):
    database = open_database(tmp_path / "offline.sqlite3")
    try:
        save_car_configuration(database, CarConfiguration(
            "config", "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
        ))
        database.execute(
            "INSERT INTO races (race_id, configuration_id, target_distance) VALUES ('race', 'config', 1480)"
        )
        database.commit()
        run = lifecycle()
        with pytest.raises(ValueError, match="Player lane is invalid"):
            record_offline_step(database, "race", run, SAFE, replace(OBSERVATION, current_lane=4))
        record = load_driving_decisions(database, "race")[0]
        assert record.action == {"kind": "stop", "status": "evaluation_failed"}
        assert record.outcome == {"error_type": "ValueError", "message": "Player lane is invalid."}
        assert record.state["observation"]["current_lane"] == 4
        assert run.step(SAFE, OBSERVATION).action == "stop"
    finally:
        database.close()


def test_offline_planner_and_audit_failures_are_both_reported(tmp_path):
    database = open_database(tmp_path / "offline.sqlite3")
    run = lifecycle()
    try:
        with pytest.raises(ExceptionGroup) as caught:
            record_offline_step(database, "missing", run, SAFE, replace(OBSERVATION, current_lane=4))
        assert any(isinstance(error, ValueError) for error in caught.value.exceptions)
        assert any(isinstance(error, LookupError) for error in caught.value.exceptions)
        assert run.step(SAFE, OBSERVATION).action == "stop"
    finally:
        database.close()


def test_offline_planner_exception_records_invalid_nonfinite_observation(tmp_path):
    database = open_database(tmp_path / "offline.sqlite3")
    try:
        save_car_configuration(database, CarConfiguration("config", "2026-11-26", {}, {}, "baseline"))
        database.execute(
            "INSERT INTO races (race_id, configuration_id, target_distance) VALUES ('race', 'config', 1480)"
        )
        database.commit()
        invalid = replace(OBSERVATION, lanes=(
            LaneForecast(1, float("nan"), True), LaneForecast(2, 0.8), LaneForecast(3, None),
        ))
        with pytest.raises(ValueError, match="Lane forecasts are invalid"):
            record_offline_step(database, "race", lifecycle(), SAFE, invalid)
        observation = load_driving_decisions(database, "race")[0].state["observation"]
        assert observation["lanes"][0]["clear_for_seconds"] == {"invalid_nonfinite_number": "nan"}
    finally:
        database.close()


def test_offline_failure_record_respects_caller_transaction(tmp_path):
    database = open_database(tmp_path / "offline.sqlite3")
    try:
        save_car_configuration(database, CarConfiguration("config", "2026-11-26", {}, {}, "baseline"))
        database.execute(
            "INSERT INTO races (race_id, configuration_id, target_distance) VALUES ('race', 'config', 1480)"
        )
        database.commit()
        database.execute("UPDATE races SET hits_taken = 0 WHERE race_id = 'race'")
        with pytest.raises(ValueError):
            record_offline_step(database, "race", lifecycle(), SAFE, replace(OBSERVATION, current_lane=4))
        assert len(load_driving_decisions(database, "race")) == 1
        database.rollback()
        assert load_driving_decisions(database, "race") == ()
        assert database.execute("SELECT hits_taken FROM races WHERE race_id = 'race'").fetchone()[0] is None
    finally:
        database.close()
