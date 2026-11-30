import json
import sqlite3

import pytest

from formula_e_agent.experiments.runner import (
    compare_policy_snapshots,
    evaluate_policy_attempts,
    record_policy_evaluation,
    replay_policy_snapshot,
)
from formula_e_agent.persistence.database import open_database
from formula_e_agent.persistence.repository import (
    CarConfiguration,
    load_policy_evaluation_snapshots,
    save_car_configuration,
)
from formula_e_agent.reporting.summaries import (
    clean_run_sample_targets, compare_sample_improvement, load_policy_progress,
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


@pytest.mark.parametrize(
    ("attempts", "clean", "baseline_meets", "final_meets"),
    [(19, 19, False, False), (20, 9, False, False), (20, 10, True, False),
     (20, 17, True, False), (20, 18, True, True)],
)
def test_clean_run_sample_targets_require_twenty_attempts_and_exact_rates(
    database, attempts, clean, baseline_meets, final_meets,
):
    for index in range(attempts):
        insert_attempt(
            database, f"run-{index:02}", reason="charge_empty" if index < clean else "ended_after_hit",
            hits=0 if index < clean else 1,
        )
    targets = clean_run_sample_targets(evaluate_policy_attempts(database, "policy-1", "config", None))
    assert targets.baseline_50_percent is baseline_meets
    assert targets.final_90_percent is final_meets


def test_clean_run_sample_targets_remain_unknown_when_start_is_unknown(database):
    insert_attempt(database, "unknown", started=False)
    targets = clean_run_sample_targets(evaluate_policy_attempts(database, "policy-1", "config", None))
    assert targets.baseline_50_percent is None
    assert targets.final_90_percent is None


def test_all_attempts_include_failures_and_unknown_starts_without_other_policies(database):
    save_car_configuration(database, CarConfiguration(
        "other-config", "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
    ))
    insert_attempt(database, "clean")
    insert_attempt(database, "hit", reason="ended_after_hit", hits=1)
    insert_attempt(database, "invalid", status="invalid", reason=None, verified=0, hits=None)
    insert_attempt(database, "unknown", started=False)
    insert_attempt(database, "other-policy", policy="policy-2")
    insert_attempt(database, "other-configuration")
    database.execute(
        "UPDATE races SET configuration_id = 'other-config' WHERE race_id = 'other-configuration'"
    )
    result = evaluate_policy_attempts(database, "policy-1", "config", None)
    assert result.attempt_ids == ("clean", "hit", "invalid", "unknown")
    assert result.started_attempts == 3
    assert result.unknown_start_attempts == 1
    assert result.clean_runs == 1
    assert result.clean_run_rate is None


def test_all_attempts_empty_and_mixed_route_targets_remain_unavailable(database):
    assert evaluate_policy_attempts(database, "policy-1", "config", None).clean_run_rate is None
    insert_attempt(database, "first")
    insert_attempt(database, "different")
    database.execute("UPDATE races SET target_distance = 1500 WHERE race_id = 'different'")
    with pytest.raises(ValueError, match="target"):
        evaluate_policy_attempts(database, "policy-1", "config", None)


def test_all_attempts_snapshot_preserves_evidence_at_evaluation_time(database):
    insert_attempt(database, "clean")
    insert_attempt(database, "hit", reason="ended_after_hit", hits=1)
    snapshot = record_policy_evaluation(
        database, "policy-1", "config", None,
        snapshot_id="all", created_at="2026-11-26T01:00:00+00:00",
    )
    insert_attempt(database, "later", status="invalid", reason=None, verified=0)
    assert snapshot.evaluation["attempt_ids"] == ["clean", "hit"]
    assert snapshot.evaluation["clean_run_rate"] == 0.5
    assert snapshot.evaluation["selection"] == "all_recorded"
    assert evaluate_policy_attempts(database, "policy-1", "config", None).clean_run_rate == pytest.approx(1 / 3)


def test_snapshot_selection_is_preserved_and_legacy_selection_is_unknown(database):
    insert_attempt(database, "clean")
    for selection, snapshot_id in ((None, "all"), (("clean",), "explicit")):
        record_policy_evaluation(
            database, "policy-1", "config", selection, snapshot_id=snapshot_id,
            created_at="2026-11-26T01:00:00+00:00",
        )
    snapshots = load_policy_evaluation_snapshots(database, "policy-1")
    assert [snapshot.evaluation["selection"] for snapshot in snapshots] == ["all_recorded", "explicit"]
    assert [item.selection for item in load_policy_progress(database, "policy-1", "config").snapshots] == [
        "all_recorded", "explicit",
    ]
    assert compare_policy_snapshots(database, "all", "explicit").baseline_selection == "all_recorded"
    assert compare_policy_snapshots(database, "all", "explicit").candidate_selection == "explicit"

    legacy_evaluation = dict(snapshots[0].evaluation)
    del legacy_evaluation["selection"]
    database.execute(
        "UPDATE policy_evaluation_snapshots SET evaluation_json = ? WHERE snapshot_id = 'all'",
        (json.dumps(legacy_evaluation),),
    )
    legacy = load_policy_evaluation_snapshots(database, "policy-1")[0]
    assert replay_policy_snapshot(legacy)[0].clean_run_rate == 1
    assert load_policy_progress(database, "policy-1", "config").snapshots[0].selection is None
    assert compare_policy_snapshots(database, "all", "explicit").baseline_selection is None


@pytest.mark.parametrize("selection", ["everything", None, [], False])
def test_snapshot_replay_rejects_invalid_selection_metadata(database, selection):
    insert_attempt(database, "clean")
    snapshot = record_policy_evaluation(
        database, "policy-1", "config", None, snapshot_id="snapshot",
        created_at="2026-11-26T01:00:00+00:00",
    )
    invalid = dict(snapshot.evaluation, selection=selection)
    database.execute(
        "UPDATE policy_evaluation_snapshots SET evaluation_json = ? WHERE snapshot_id = 'snapshot'",
        (json.dumps(invalid),),
    )
    with pytest.raises(ValueError, match="selection"):
        load_policy_progress(database, "policy-1", "config")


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


def test_compare_snapshots_uses_saved_evidence_and_preserves_selection(database):
    insert_attempt(database, "baseline-clean")
    insert_attempt(database, "baseline-hit", reason="ended_after_hit", hits=1)
    insert_attempt(database, "candidate-clean", policy="policy-2")
    database.execute(
        "UPDATE races SET distance_completed = 1100, duration_seconds = 110 WHERE race_id = 'candidate-clean'"
    )
    database.commit()
    for policy, attempts, snapshot in (
        ("policy-1", ("baseline-clean", "baseline-hit"), "baseline"),
        ("policy-2", ("candidate-clean",), "candidate"),
    ):
        record_policy_evaluation(
            database, policy, "config", attempts, snapshot_id=snapshot,
            created_at="2026-11-26T01:00:00+00:00",
        )
    database.execute("UPDATE races SET hits_taken = 1 WHERE race_id = 'candidate-clean'")
    database.commit()
    comparison = compare_policy_snapshots(database, "baseline", "candidate")
    assert comparison.baseline.clean_run_rate == 0.5
    assert comparison.candidate.clean_run_rate == 1.0
    assert comparison.clean_run_rate_delta == 0.5
    assert comparison.best_distance_delta == 100
    assert comparison.best_time_delta is None
    database.execute("UPDATE policy_versions SET notes = 'pending' WHERE policy_version_id = 'policy-1'")
    assert compare_policy_snapshots(database, "baseline", "candidate").baseline_policy.notes == "pending"
    database.rollback()
    assert database.execute(
        "SELECT notes FROM policy_versions WHERE policy_version_id = 'policy-1'"
    ).fetchone()["notes"] is None


@pytest.mark.parametrize(
    ("baseline_distance", "candidate_distance", "baseline_time", "candidate_time",
     "both_finished", "metric", "improvement", "meets"),
    [
        (1000, 1100, 100, 110, False, "distance", 0.1, True),
        (1000, 1099, 100, 90, False, "distance", 0.099, False),
        (1480, 1480, 100, 90, True, "finish_time", 0.1, True),
        (1480, 1480, 100, 91, True, "finish_time", 0.09, False),
        (0, 100, 100, 100, False, "distance", None, None),
    ],
)
def test_sample_improvement_uses_sc006_metric_and_exact_threshold(
    database, baseline_distance, candidate_distance, baseline_time, candidate_time,
    both_finished, metric, improvement, meets,
):
    insert_attempt(database, "baseline-run")
    insert_attempt(database, "candidate-run", policy="policy-2")
    reason = "reached_cambridge" if both_finished else "charge_empty"
    database.execute(
        "UPDATE races SET distance_completed = ?, duration_seconds = ?, end_reason = ? WHERE race_id = ?",
        (baseline_distance, baseline_time, reason, "baseline-run"),
    )
    database.execute(
        "UPDATE races SET distance_completed = ?, duration_seconds = ?, end_reason = ? WHERE race_id = ?",
        (candidate_distance, candidate_time, reason, "candidate-run"),
    )
    database.commit()
    for policy, race, snapshot in (
        ("policy-1", "baseline-run", "baseline"), ("policy-2", "candidate-run", "candidate")
    ):
        record_policy_evaluation(
            database, policy, "config", (race,), snapshot_id=snapshot,
            created_at="2026-11-26T01:00:00+00:00",
        )

    comparison = compare_sample_improvement(database, "baseline", "candidate")

    assert comparison.metric == metric
    if improvement is None:
        assert comparison.relative_improvement is None
    else:
        assert comparison.relative_improvement == pytest.approx(improvement)
    assert comparison.sample_meets_10_percent is meets


def test_sample_improvement_accepts_different_configurations_and_excludes_hit_runs(database):
    save_car_configuration(database, CarConfiguration(
        "final", "2026-11-26T00:00:00+00:00", {}, {}, "experiment"
    ))
    insert_attempt(database, "baseline-run")
    insert_attempt(database, "candidate-run", policy="policy-2")
    insert_attempt(database, "candidate-hit", policy="policy-2", reason="ended_after_hit", hits=1)
    database.execute("UPDATE races SET configuration_id = 'final' WHERE policy_version_id = 'policy-2'")
    database.execute("UPDATE races SET distance_completed = 1100 WHERE race_id = 'candidate-run'")
    database.execute("UPDATE races SET distance_completed = 1400 WHERE race_id = 'candidate-hit'")
    database.commit()
    for policy, config, attempts, snapshot in (
        ("policy-1", "config", ("baseline-run",), "baseline"),
        ("policy-2", "final", ("candidate-run", "candidate-hit"), "candidate"),
    ):
        record_policy_evaluation(
            database, policy, config, attempts, snapshot_id=snapshot,
            created_at="2026-11-26T01:00:00+00:00",
        )

    comparison = compare_sample_improvement(database, "baseline", "candidate")
    assert comparison.candidate_best.race_id == "candidate-run"
    assert comparison.sample_meets_10_percent is True


def test_sample_improvement_remains_unknown_without_clean_results(database):
    insert_attempt(database, "baseline-run")
    insert_attempt(database, "candidate-hit", policy="policy-2", reason="ended_after_hit", hits=1)
    for policy, race, snapshot in (
        ("policy-1", "baseline-run", "baseline"), ("policy-2", "candidate-hit", "candidate")
    ):
        record_policy_evaluation(
            database, policy, "config", (race,), snapshot_id=snapshot,
            created_at="2026-11-26T01:00:00+00:00",
        )
    comparison = compare_sample_improvement(database, "baseline", "candidate")
    assert comparison.candidate_best is None
    assert comparison.metric is None
    assert comparison.sample_meets_10_percent is None


def test_sample_improvement_uses_distance_if_only_one_sample_finished(database):
    insert_attempt(database, "baseline-run")
    insert_attempt(database, "candidate-run", policy="policy-2")
    database.execute(
        "UPDATE races SET distance_completed = 1480, end_reason = 'reached_cambridge' WHERE race_id = 'candidate-run'"
    )
    database.commit()
    for policy, race, snapshot in (
        ("policy-1", "baseline-run", "baseline"), ("policy-2", "candidate-run", "candidate")
    ):
        record_policy_evaluation(
            database, policy, "config", (race,), snapshot_id=snapshot,
            created_at="2026-11-26T01:00:00+00:00",
        )
    comparison = compare_sample_improvement(database, "baseline", "candidate")
    assert comparison.metric == "distance"
    assert comparison.relative_improvement == pytest.approx(0.48)
    assert comparison.sample_meets_10_percent is True


def test_sample_improvement_uses_fastest_full_route_results(database):
    insert_attempt(database, "baseline-run")
    insert_attempt(database, "candidate-slower", policy="policy-2")
    insert_attempt(database, "candidate-faster", policy="policy-2")
    database.execute("UPDATE races SET distance_completed = 1480, end_reason = 'reached_cambridge'")
    database.execute("UPDATE races SET distance_completed = 1481 WHERE race_id = 'candidate-slower'")
    database.execute("UPDATE races SET duration_seconds = 90 WHERE race_id = 'candidate-faster'")
    database.commit()
    for policy, attempts, snapshot in (
        ("policy-1", ("baseline-run",), "baseline"),
        ("policy-2", ("candidate-slower", "candidate-faster"), "candidate"),
    ):
        record_policy_evaluation(
            database, policy, "config", attempts, snapshot_id=snapshot,
            created_at="2026-11-26T01:00:00+00:00",
        )
    comparison = compare_sample_improvement(database, "baseline", "candidate")
    assert comparison.candidate_best.race_id == "candidate-faster"
    assert comparison.relative_improvement == pytest.approx(0.1)
    assert comparison.sample_meets_10_percent is True


def test_sample_improvement_rejects_mixed_targets_and_identical_snapshots(database):
    insert_attempt(database, "baseline-run")
    insert_attempt(database, "candidate-run", policy="policy-2")
    database.execute("UPDATE races SET target_distance = 1500 WHERE race_id = 'candidate-run'")
    database.commit()
    for policy, race, snapshot in (
        ("policy-1", "baseline-run", "baseline"), ("policy-2", "candidate-run", "candidate")
    ):
        record_policy_evaluation(
            database, policy, "config", (race,), snapshot_id=snapshot,
            created_at="2026-11-26T01:00:00+00:00",
        )
    with pytest.raises(ValueError, match="different target"):
        compare_sample_improvement(database, "baseline", "candidate")
    with pytest.raises(ValueError, match="distinct"):
        compare_sample_improvement(database, "baseline", "baseline")


def test_compare_snapshots_reports_unknown_and_rejects_mixed_targets(database):
    insert_attempt(database, "known")
    insert_attempt(database, "unknown", policy="policy-2", started=False)
    for policy, attempts, snapshot in (
        ("policy-1", ("known",), "baseline"),
        ("policy-2", ("unknown",), "candidate"),
    ):
        record_policy_evaluation(
            database, policy, "config", attempts, snapshot_id=snapshot,
            created_at="2026-11-26T01:00:00+00:00",
        )
    comparison = compare_policy_snapshots(database, "baseline", "candidate")
    assert comparison.clean_run_rate_delta is None
    assert comparison.best_distance_delta is None
    database.execute(
        "UPDATE policy_evaluation_snapshots SET attempt_evidence_json = "
        "replace(attempt_evidence_json, '1480.0', '1500.0') WHERE snapshot_id = 'candidate'"
    )
    database.commit()
    with pytest.raises(ValueError, match="target"):
        compare_policy_snapshots(database, "baseline", "candidate")


def test_compare_snapshots_rejects_invalid_or_incompatible_saved_evidence(database):
    insert_attempt(database, "known")
    record_policy_evaluation(
        database, "policy-1", "config", ("known",), snapshot_id="baseline",
        created_at="2026-11-26T01:00:00+00:00",
    )
    with pytest.raises(LookupError):
        compare_policy_snapshots(database, "baseline", "missing")
    with pytest.raises(ValueError, match="distinct"):
        compare_policy_snapshots(database, "baseline", "baseline")
    database.execute(
        "UPDATE policy_evaluation_snapshots SET evaluation_json = "
        "replace(evaluation_json, '\"clean_runs\":1', '\"clean_runs\":0') WHERE snapshot_id = 'baseline'"
    )
    database.commit()
    insert_attempt(database, "other", policy="policy-2")
    record_policy_evaluation(
        database, "policy-2", "config", ("other",), snapshot_id="other",
        created_at="2026-11-26T01:00:00+00:00",
    )
    with pytest.raises(ValueError, match="evidence"):
        compare_policy_snapshots(database, "baseline", "other")


def test_compare_snapshots_time_tiebreak_empty_and_incompatible_configuration(database):
    insert_attempt(database, "first")
    insert_attempt(database, "second", policy="policy-2")
    database.execute("UPDATE races SET duration_seconds = 90 WHERE race_id = 'second'")
    database.commit()
    for policy, attempts, snapshot in (
        ("policy-1", ("first",), "first"),
        ("policy-2", ("second",), "second"),
        ("policy-2", (), "empty"),
    ):
        record_policy_evaluation(
            database, policy, "config", attempts, snapshot_id=snapshot,
            created_at="2026-11-26T01:00:00+00:00",
        )
    assert compare_policy_snapshots(database, "first", "second").best_time_delta == -10
    empty = compare_policy_snapshots(database, "first", "empty")
    assert empty.target_distance is None
    assert empty.clean_run_rate_delta is None
    assert empty.best_distance_delta is None
    save_car_configuration(database, CarConfiguration(
        "other-config", "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
    ))
    record_policy_evaluation(
        database, "policy-2", "other-config", (), snapshot_id="other-config-snapshot",
        created_at="2026-11-26T01:00:00+00:00",
    )
    with pytest.raises(ValueError, match="configurations"):
        compare_policy_snapshots(database, "first", "other-config-snapshot")
    database.execute(
        "UPDATE policy_evaluation_snapshots SET method_version = 'unknown' WHERE snapshot_id = 'second'"
    )
    database.commit()
    with pytest.raises(ValueError, match="methods"):
        compare_policy_snapshots(database, "first", "second")


@pytest.mark.parametrize("evidence", [
    "null",
    '{"race_id":"not-a-list"}',
    '[{"race_id":"missing-fields"}]',
])
def test_compare_snapshots_rejects_malformed_evidence(database, evidence):
    insert_attempt(database, "first")
    insert_attempt(database, "second", policy="policy-2")
    for policy, attempt in (("policy-1", "first"), ("policy-2", "second")):
        record_policy_evaluation(
            database, policy, "config", (attempt,), snapshot_id=attempt,
            created_at="2026-11-26T01:00:00+00:00",
        )
    database.execute(
        "UPDATE policy_evaluation_snapshots SET attempt_evidence_json = ? WHERE snapshot_id = 'second'",
        (evidence,),
    )
    database.commit()
    with pytest.raises(ValueError, match="evidence"):
        compare_policy_snapshots(database, "first", "second")


def test_policy_progress_replays_ordered_ancestry_and_clean_averages(database):
    database.execute(
        "UPDATE policy_versions SET parent_version_id = 'policy-1', "
        "created_at = '2026-11-26T00:01:00+00:00', training_runs = 12 "
        "WHERE policy_version_id = 'policy-2'"
    )
    database.commit()
    insert_attempt(database, "partial")
    insert_attempt(database, "finish")
    insert_attempt(database, "hit", reason="ended_after_hit", hits=1)
    insert_attempt(database, "unknown", policy="policy-2", started=False)
    database.execute(
        "UPDATE races SET distance_completed = 1480, duration_seconds = 120, "
        "end_reason = 'reached_cambridge' WHERE race_id = 'finish'"
    )
    database.commit()
    record_policy_evaluation(
        database, "policy-2", "config", ("unknown",), snapshot_id="later",
        created_at="2026-11-26T02:00:00+00:00",
    )
    record_policy_evaluation(
        database, "policy-1", "config", ("partial", "finish", "hit"), snapshot_id="earlier",
        created_at="2026-11-26T01:00:00+00:00",
    )
    database.execute("UPDATE races SET hits_taken = 1 WHERE race_id = 'partial'")
    database.commit()
    progress = load_policy_progress(database, "policy-2", "config")
    assert [version.policy_version_id for version in progress.ancestry] == ["policy-1", "policy-2"]
    assert progress.ancestry[-1].training_runs == 12
    assert [item.snapshot_id for item in progress.snapshots] == ["earlier", "later"]
    first, second = progress.snapshots
    assert first.evaluation.clean_run_rate == pytest.approx(2 / 3)
    assert first.average_verified_distance == 1240
    assert first.average_finish_seconds == 120
    assert first.evaluation.ranking.ranked[0].race_id == "finish"
    assert second.evaluation.clean_run_rate is None
    assert second.average_verified_distance is None
    assert second.average_finish_seconds is None
    database.execute("UPDATE policy_versions SET notes = 'pending' WHERE policy_version_id = 'policy-1'")
    assert load_policy_progress(database, "policy-2", "config").ancestry[0].notes == "pending"
    database.rollback()
    assert database.execute(
        "SELECT notes FROM policy_versions WHERE policy_version_id = 'policy-1'"
    ).fetchone()["notes"] is None


def test_policy_progress_empty_mixed_targets_and_invalid_evidence(database):
    assert load_policy_progress(database, "policy-1", "config").snapshots == ()
    with pytest.raises(LookupError):
        load_policy_progress(database, "missing", "config")
    with pytest.raises(LookupError):
        load_policy_progress(database, "policy-1", "missing")
    insert_attempt(database, "first")
    insert_attempt(database, "second")
    database.execute("UPDATE races SET target_distance = 1500 WHERE race_id = 'second'")
    database.commit()
    for race in ("first", "second"):
        record_policy_evaluation(
            database, "policy-1", "config", (race,), snapshot_id=race,
            created_at="2026-11-26T01:00:00+00:00",
        )
    progress = load_policy_progress(database, "policy-1", "config")
    assert [item.target_distance for item in progress.snapshots] == [1480, 1500]
    database.execute(
        "UPDATE policy_evaluation_snapshots SET evaluation_json = '{}' WHERE snapshot_id = 'second'"
    )
    with pytest.raises(ValueError, match="evidence"):
        load_policy_progress(database, "policy-1", "config")
    database.rollback()
    assert len(load_policy_progress(database, "policy-1", "config").snapshots) == 2


def test_policy_progress_filters_configurations_and_orders_instants(database):
    insert_attempt(database, "first")
    insert_attempt(database, "second")
    for race in ("first", "second"):
        record_policy_evaluation(
            database, "policy-1", "config", (race,), snapshot_id=race,
            created_at="2026-11-26T01:00:00+00:00",
        )
    save_car_configuration(database, CarConfiguration(
        "other-config", "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
    ))
    record_policy_evaluation(
        database, "policy-1", "other-config", (), snapshot_id="unrelated",
        created_at="2026-11-26T00:00:00+00:00",
    )
    database.execute(
        "UPDATE policy_evaluation_snapshots SET created_at = '2026-11-26T00:30:00+00:00' "
        "WHERE snapshot_id = 'second'"
    )
    database.execute(
        "UPDATE policy_evaluation_snapshots SET method_version = 'unknown' WHERE snapshot_id = 'unrelated'"
    )
    database.commit()
    progress = load_policy_progress(database, "policy-1", "config")
    assert [item.snapshot_id for item in progress.snapshots] == ["second", "first"]
    with pytest.raises(ValueError, match="method"):
        load_policy_progress(database, "policy-1", "other-config")
    database.execute(
        "UPDATE policy_evaluation_snapshots SET created_at = '2026-11-26T00:30:00' "
        "WHERE snapshot_id = 'second'"
    )
    with pytest.raises(ValueError, match="timezone"):
        load_policy_progress(database, "policy-1", "config")
    database.rollback()
