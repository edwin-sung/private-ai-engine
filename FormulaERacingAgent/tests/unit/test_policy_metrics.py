import sqlite3

import pytest

from formula_e_agent.experiments.runner import (
    evaluate_policy_attempts,
    record_policy_evaluation,
)
from formula_e_agent.persistence.database import open_database
from formula_e_agent.persistence.repository import (
    CarConfiguration,
    load_policy_evaluation_snapshots,
    save_car_configuration,
)


@pytest.fixture
def database(tmp_path):
    connection = open_database(tmp_path / "policy.sqlite3")
    save_car_configuration(connection, CarConfiguration(
        "config", "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
    ))
    connection.executemany(
        """INSERT INTO policy_versions (policy_version_id, version, created_at, method)
           VALUES (?, ?, '2026-11-26T00:00:00+00:00', 'rules')""",
        [("policy-1", "v1"), ("policy-2", "v2")],
    )
    connection.commit()
    yield connection
    connection.close()


def insert_attempt(connection, race_id, *, policy="policy-1", status="ended",
                   reason="charge_empty", verified=1, hits=0, started=True):
    connection.execute(
        """INSERT INTO races (
            race_id, configuration_id, policy_version_id, target_distance, distance_completed,
            duration_seconds, status, end_reason, game_verified, hits_taken, started_at, ended_at
        ) VALUES (?, 'config', ?, 1480, 1000, 100, ?, ?, ?, ?, ?, ?)""",
        (race_id, policy, status, reason, verified, hits,
         "2026-11-26T00:00:00+00:00" if started else None,
         "2026-11-26T00:03:00+00:00" if status == "ended" else None),
    )
    connection.commit()


def test_fixed_attempts_include_unsuccessful_started_runs_in_denominator(database):
    insert_attempt(database, "clean")
    insert_attempt(database, "hit", reason="ended_after_hit", hits=1)
    insert_attempt(database, "invalid", status="invalid", reason=None, verified=0, hits=None)
    insert_attempt(database, "unverified", verified=0)
    insert_attempt(database, "outside-selection")
    result = evaluate_policy_attempts(
        database, "policy-1", "config", ("clean", "hit", "invalid", "unverified")
    )
    assert result.started_attempts == 4
    assert result.clean_runs == 1
    assert result.clean_run_rate == 0.25
    assert [race.race_id for race in result.ranking.ranked] == ["clean"]


def test_empty_or_unknown_start_does_not_invent_clean_rate(database):
    assert evaluate_policy_attempts(database, "policy-1", "config", ()).clean_run_rate is None
    insert_attempt(database, "unknown-start", started=False)
    result = evaluate_policy_attempts(database, "policy-1", "config", ("unknown-start",))
    assert result.unknown_start_attempts == 1
    assert result.clean_run_rate is None


def test_unparseable_start_time_keeps_denominator_unknown(database):
    insert_attempt(database, "bad-start", started=False)
    database.execute("UPDATE races SET started_at = '0000-invalid' WHERE race_id = 'bad-start'")
    database.commit()
    result = evaluate_policy_attempts(database, "policy-1", "config", ("bad-start",))
    assert result.unknown_start_attempts == 1
    assert result.clean_run_rate is None


def test_fixed_attempt_set_rejects_missing_duplicate_or_wrong_policy(database):
    insert_attempt(database, "other-policy", policy="policy-2")
    insert_attempt(database, "clean")
    for selected in (("missing",), ("clean", "clean"), ("other-policy",)):
        with pytest.raises(ValueError):
            evaluate_policy_attempts(database, "policy-1", "config", selected)


def test_policy_rate_rejects_different_route_targets_even_for_invalid_attempts(database):
    insert_attempt(database, "clean")
    insert_attempt(database, "invalid", status="invalid", reason=None, verified=0)
    database.execute("UPDATE races SET target_distance = 1500 WHERE race_id = 'invalid'")
    database.commit()
    with pytest.raises(ValueError, match="target"):
        evaluate_policy_attempts(database, "policy-1", "config", ("clean", "invalid"))


def test_snapshot_retains_selected_evidence_after_source_changes_and_reopen(database):
    insert_attempt(database, "clean")
    insert_attempt(database, "hit", reason="ended_after_hit", hits=1)
    snapshot = record_policy_evaluation(
        database, "policy-1", "config", ("hit", "clean"),
        snapshot_id="eval-1", created_at="2026-11-26T01:00:00+01:00",
    )
    assert snapshot.created_at == "2026-11-26T00:00:00.000000+00:00"
    assert snapshot.evaluation["attempt_ids"] == ["clean", "hit"]
    assert snapshot.evaluation["clean_run_rate"] == 0.5
    assert [item["race_id"] for item in snapshot.attempt_evidence] == ["clean", "hit"]
    database.execute("UPDATE races SET hits_taken = 1 WHERE race_id = 'clean'")
    database.commit()
    path = database.execute("PRAGMA database_list").fetchone()["file"]
    reopened = open_database(path)
    try:
        assert load_policy_evaluation_snapshots(reopened, "policy-1") == (snapshot,)
        assert snapshot.attempt_evidence[0]["hits_taken"] == 0
        assert evaluate_policy_attempts(
            reopened, "policy-1", "config", ("clean", "hit")
        ).clean_run_rate == 0.0
    finally:
        reopened.close()


def test_snapshot_keeps_unknown_rate_and_history_is_filtered_and_ordered(database):
    insert_attempt(database, "unknown", started=False)
    insert_attempt(database, "other", policy="policy-2")
    later = record_policy_evaluation(
        database, "policy-1", "config", ("unknown",),
        snapshot_id="later", created_at="2026-11-26T01:00:00+00:00",
    )
    earlier = record_policy_evaluation(
        database, "policy-1", "config", (),
        snapshot_id="earlier", created_at="2026-11-26T00:00:00+00:00",
    )
    record_policy_evaluation(
        database, "policy-2", "config", ("other",),
        snapshot_id="other", created_at="2026-11-26T00:00:00+00:00",
    )
    assert later.evaluation["clean_run_rate"] is None
    assert later.evaluation["unknown_start_attempts"] == 1
    assert load_policy_evaluation_snapshots(database, "policy-1") == (earlier, later)


def test_failed_snapshot_is_atomic_and_does_not_commit_caller_transaction(database):
    insert_attempt(database, "clean")
    database.execute("UPDATE races SET hits_taken = 1 WHERE race_id = 'clean'")
    with pytest.raises(ValueError, match="timezone"):
        record_policy_evaluation(
            database, "policy-1", "config", ("clean",),
            snapshot_id="bad", created_at="2026-11-26T00:00:00",
        )
    record_policy_evaluation(
        database, "policy-1", "config", ("clean",),
        snapshot_id="valid", created_at="2026-11-26T00:00:00+00:00",
    )
    database.rollback()
    assert load_policy_evaluation_snapshots(database, "policy-1") == ()
    assert database.execute(
        "SELECT hits_taken FROM races WHERE race_id = 'clean'"
    ).fetchone()["hits_taken"] == 0


def test_snapshot_rejects_invalid_selection_without_creating_history(database):
    insert_attempt(database, "clean")
    with pytest.raises(ValueError):
        record_policy_evaluation(
            database, "policy-1", "config", ("clean", "missing"),
            snapshot_id="bad", created_at="2026-11-26T00:00:00+00:00",
        )
    assert load_policy_evaluation_snapshots(database, "policy-1") == ()


def test_snapshot_duplicate_or_nonfinite_evidence_fails_without_partial_record(database):
    insert_attempt(database, "clean")
    record_policy_evaluation(
        database, "policy-1", "config", ("clean",),
        snapshot_id="saved", created_at="2026-11-26T00:00:00+00:00",
    )
    with pytest.raises(sqlite3.IntegrityError):
        record_policy_evaluation(
            database, "policy-1", "config", ("clean",),
            snapshot_id="saved", created_at="2026-11-26T00:00:00+00:00",
        )
    database.execute(
        "UPDATE races SET distance_completed = ? WHERE race_id = 'clean'", (float("inf"),)
    )
    database.commit()
    with pytest.raises(ValueError):
        record_policy_evaluation(
            database, "policy-1", "config", ("clean",),
            snapshot_id="nonfinite", created_at="2026-11-26T00:00:00+00:00",
        )
    assert [item.snapshot_id for item in load_policy_evaluation_snapshots(
        database, "policy-1"
    )] == ["saved"]
