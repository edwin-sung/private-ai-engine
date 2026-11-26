import json
import sqlite3

import pytest

from formula_e_agent.experiments.runner import (
    create_experiment_candidate,
    ExperimentProposal,
    SetupCombination,
    SetupOptions,
    link_recorded_race_to_experiment,
    record_experiment_proposal,
    select_single_variable_experiments,
)
from formula_e_agent.persistence.database import open_database
from formula_e_agent.persistence.repository import (
    CarConfiguration, load_car_configuration, load_experiment_summary, save_car_configuration,
)


ORIGINAL = SetupCombination("Balanced", "Balanced", "Balanced")
OPTIONS = SetupOptions(
    ("Balanced", "Endurance", "Attack"),
    ("Balanced", "Tow"),
    ("Balanced", "Agile"),
)
POOR = SetupCombination("Attack", "Balanced", "Balanced")


def test_selects_only_one_changed_dimension_and_skips_marked_poor_setup():
    selection = select_single_variable_experiments(
        OPTIONS, ORIGINAL, poor_combinations=(POOR,)
    )
    assert {item.combination for item in selection.proposed} == {
        SetupCombination("Endurance", "Balanced", "Balanced"),
        SetupCombination("Balanced", "Tow", "Balanced"),
        SetupCombination("Balanced", "Balanced", "Agile"),
    }
    assert selection.skipped == (POOR,)


def test_retesting_poor_setup_requires_explicit_nonempty_reason():
    with pytest.raises(ValueError, match="reason"):
        select_single_variable_experiments(
            OPTIONS, ORIGINAL, poor_combinations=(POOR,), retest_reasons={POOR: " "}
        )
    selection = select_single_variable_experiments(
        OPTIONS, ORIGINAL, poor_combinations=(POOR,),
        retest_reasons={POOR: "repeat under a fixed driving policy"},
    )
    retest = next(item for item in selection.proposed if item.combination == POOR)
    assert retest.retest_reason == "repeat under a fixed driving policy"
    assert selection.skipped == ()


def test_rejects_retest_reasons_without_matching_poor_single_variable_setup():
    with pytest.raises(ValueError, match="poor"):
        select_single_variable_experiments(
            OPTIONS, ORIGINAL, retest_reasons={POOR: "repeat"}
        )
    with pytest.raises(ValueError, match="single-variable"):
        select_single_variable_experiments(
            OPTIONS, ORIGINAL,
            poor_combinations=(SetupCombination("Attack", "Tow", "Balanced"),),
        )


@pytest.fixture
def database(tmp_path):
    connection = open_database(tmp_path / "experiments.sqlite3")
    save_car_configuration(connection, CarConfiguration(
        "baseline", "2026-11-26T00:00:00+00:00",
        {"aerodynamics": "Balanced", "tyres_and_chassis": "Balanced"},
        {"power_delivery": "Balanced"}, "baseline",
    ))
    yield connection
    connection.close()


def test_saves_proposal_and_retest_rationale_without_claiming_it_was_run(database):
    database.execute(
        "INSERT INTO policy_versions (policy_version_id, version, created_at, method) "
        "VALUES ('policy', 'v1', '2026-11-26T00:00:00+00:00', 'rules')"
    )
    database.commit()
    proposal = select_single_variable_experiments(
        OPTIONS, ORIGINAL, poor_combinations=(POOR,),
        retest_reasons={POOR: "repeat under a fixed driving policy"},
    ).proposed
    attack = next(item for item in proposal if item.combination == POOR)
    record_experiment_proposal(
        database, experiment_id="experiment", baseline_configuration_id="baseline",
        created_at="2026-11-26T01:00:00+00:00", proposal=attack,
        rationale="Compare power delivery", policy_version_id="policy",
    )
    reopened = open_database(database.execute("PRAGMA database_list").fetchone()["file"])
    try:
        row = reopened.execute("SELECT * FROM experiments WHERE experiment_id = 'experiment'").fetchone()
        assert row["status"] == "planned"
        assert row["policy_version_id"] == "policy"
        assert row["baseline_configuration_id"] == "baseline"
        assert row["rationale"] == "Compare power delivery"
        assert json.loads(row["changed_parameters_json"]) == {
            "dimension": "power_delivery", "original_value": "Balanced",
            "candidate_value": "Attack", "retest_reason": "repeat under a fixed driving policy",
            "baseline_setup": {
                "power_delivery": "Balanced", "aerodynamics": "Balanced", "tyres_and_chassis": "Balanced",
            },
            "candidate_setup": {
                "power_delivery": "Attack", "aerodynamics": "Balanced", "tyres_and_chassis": "Balanced",
            },
            "baseline_configuration": {
                "component_settings": {"aerodynamics": "Balanced", "tyres_and_chassis": "Balanced"},
                "energy_settings": {"power_delivery": "Balanced"},
            },
        }
    finally:
        reopened.close()


@pytest.mark.parametrize("proposal", [
    ExperimentProposal(POOR, "power_delivery", "Endurance", "Attack", None),
    ExperimentProposal(SetupCombination("Attack", "Tow", "Balanced"),
                       "power_delivery", "Balanced", "Attack", None),
    ExperimentProposal(POOR, "power_delivery", "Balanced", "Endurance", None),
    ExperimentProposal(POOR, "invalid", "Balanced", "Attack", None),
    ExperimentProposal(POOR, "power_delivery", "Balanced", "Attack", " "),
])
def test_rejects_proposals_not_matching_the_baseline_or_change(database, proposal):
    with pytest.raises(ValueError):
        record_experiment_proposal(
            database, experiment_id="invalid", baseline_configuration_id="baseline",
            created_at="2026-11-26T01:00:00+00:00", proposal=proposal, rationale="compare",
        )
    assert database.execute("SELECT count(*) FROM experiments").fetchone()[0] == 0


def test_proposal_save_respects_caller_transaction_and_rejects_unknown_policy(database):
    proposal = select_single_variable_experiments(OPTIONS, ORIGINAL).proposed[0]
    with pytest.raises(LookupError, match="Policy"):
        record_experiment_proposal(
            database, experiment_id="invalid", baseline_configuration_id="baseline",
            created_at="2026-11-26T01:00:00+00:00", proposal=proposal,
            rationale="compare", policy_version_id="missing",
        )
    database.execute("UPDATE car_configurations SET notes = 'pending' WHERE configuration_id = 'baseline'")
    record_experiment_proposal(
        database, experiment_id="planned", baseline_configuration_id="baseline",
        created_at="2026-11-26T01:00:00+00:00", proposal=proposal, rationale="compare",
    )
    database.rollback()
    assert database.execute("SELECT count(*) FROM experiments").fetchone()[0] == 0
    assert database.execute(
        "SELECT notes FROM car_configurations WHERE configuration_id = 'baseline'"
    ).fetchone()[0] is None


def test_proposal_requires_complete_baseline_and_timezone(database):
    proposal = select_single_variable_experiments(OPTIONS, ORIGINAL).proposed[0]
    with pytest.raises(ValueError, match="timezone"):
        record_experiment_proposal(
            database, experiment_id="invalid", baseline_configuration_id="baseline",
            created_at="2026-11-26T01:00:00", proposal=proposal, rationale="compare",
        )
    database.execute(
        "UPDATE car_configurations SET component_settings_json = '{}' WHERE configuration_id = 'baseline'"
    )
    with pytest.raises(ValueError, match="all observed"):
        record_experiment_proposal(
            database, experiment_id="invalid", baseline_configuration_id="baseline",
            created_at="2026-11-26T01:00:00+00:00", proposal=proposal, rationale="compare",
        )
    assert database.execute("SELECT count(*) FROM experiments").fetchone()[0] == 0


def test_experiment_summary_reports_linked_races_without_classifying_results(database):
    proposal = select_single_variable_experiments(OPTIONS, ORIGINAL).proposed[0]
    record_experiment_proposal(
        database, experiment_id="planned", baseline_configuration_id="baseline",
        created_at="2026-11-26T01:00:00+00:00", proposal=proposal, rationale="compare",
    )
    database.executemany(
        "INSERT INTO races (race_id, configuration_id, target_distance, experiment_id) "
        "VALUES (?, 'baseline', 1480, 'planned')",
        [("race-b",), ("race-a",)],
    )
    summary = load_experiment_summary(database, "planned")
    assert summary.status == "planned"
    assert summary.changed_parameters["candidate_value"] == proposal.candidate_value
    assert summary.race_ids == ("race-a", "race-b")
    database.execute("UPDATE car_configurations SET component_settings_json = '{}' WHERE configuration_id = 'baseline'")
    assert load_experiment_summary(database, "planned").changed_parameters["baseline_setup"]["aerodynamics"] == "Balanced"
    with pytest.raises(LookupError):
        load_experiment_summary(database, "missing")


def test_experiment_summary_rejects_malformed_changed_parameters(database):
    proposal = select_single_variable_experiments(OPTIONS, ORIGINAL).proposed[0]
    record_experiment_proposal(
        database, experiment_id="planned", baseline_configuration_id="baseline",
        created_at="2026-11-26T01:00:00+00:00", proposal=proposal, rationale="compare",
    )
    database.execute("UPDATE experiments SET changed_parameters_json = '[]' WHERE experiment_id = 'planned'")
    with pytest.raises(ValueError, match="parameters"):
        load_experiment_summary(database, "planned")


@pytest.fixture
def planned_experiment(database):
    proposal = next(
        item for item in select_single_variable_experiments(OPTIONS, ORIGINAL).proposed
        if item.combination == POOR
    )
    record_experiment_proposal(
        database, experiment_id="experiment", baseline_configuration_id="baseline",
        created_at="2026-11-26T01:00:00+00:00", proposal=proposal, rationale="compare",
    )
    save_car_configuration(database, CarConfiguration(
        "candidate", "2026-11-26T01:00:00+00:00",
        {"aerodynamics": "Balanced", "tyres_and_chassis": "Balanced"},
        {"power_delivery": "Attack"}, "experiment",
    ))
    database.executemany(
        "INSERT INTO races (race_id, configuration_id, target_distance) VALUES (?, ?, 1480)",
        [("baseline-race", "baseline"), ("candidate-race", "candidate")],
    )
    database.commit()
    return database


@pytest.mark.parametrize("dimension,choice", [
    ("power_delivery", "Attack"),
    ("aerodynamics", "Tow"),
    ("tyres_and_chassis", "Agile"),
])
def test_creates_local_candidate_from_snapshot_without_modifying_baseline(database, dimension, choice):
    combination = SetupCombination(
        choice if dimension == "power_delivery" else "Balanced",
        choice if dimension == "aerodynamics" else "Balanced",
        choice if dimension == "tyres_and_chassis" else "Balanced",
    )
    record_experiment_proposal(
        database, experiment_id="experiment", baseline_configuration_id="baseline",
        created_at="2026-11-26T01:00:00+00:00", rationale="compare",
        proposal=ExperimentProposal(combination, dimension, "Balanced", choice, None),
    )
    result = create_experiment_candidate(
        database, "experiment", configuration_id="new-candidate",
        created_at="2026-11-26T02:00:00+00:00",
    )
    assert result == load_car_configuration(database, "new-candidate")
    assert result.source == "experiment"
    assert result.energy_settings["power_delivery"] == combination.power_delivery
    assert result.component_settings["aerodynamics"] == combination.aerodynamics
    assert result.component_settings["tyres_and_chassis"] == combination.tyres_and_chassis
    assert load_car_configuration(database, "baseline").energy_settings["power_delivery"] == "Balanced"
    assert database.execute("SELECT COUNT(*) FROM races").fetchone()[0] == 0
    assert load_experiment_summary(database, "experiment").status == "planned"
    database.execute(
        "INSERT INTO races (race_id, configuration_id, target_distance) VALUES ('race', 'new-candidate', 1480)"
    )
    link_recorded_race_to_experiment(database, "experiment", "race")
    assert load_experiment_summary(database, "experiment").race_ids == ("race",)

    with pytest.raises(sqlite3.IntegrityError):
        create_experiment_candidate(
            database, "experiment", configuration_id="new-candidate",
            created_at="2026-11-26T02:00:00+00:00",
        )
    assert load_car_configuration(database, "new-candidate") == result


def test_candidate_creation_respects_transaction_and_rejects_stale_baseline(database):
    proposal = select_single_variable_experiments(OPTIONS, ORIGINAL).proposed[0]
    record_experiment_proposal(
        database, experiment_id="experiment", baseline_configuration_id="baseline",
        created_at="2026-11-26T01:00:00+00:00", proposal=proposal, rationale="compare",
    )
    database.execute("UPDATE car_configurations SET notes = 'pending' WHERE configuration_id = 'baseline'")
    create_experiment_candidate(
        database, "experiment", configuration_id="candidate",
        created_at="2026-11-26T02:00:00+00:00",
    )
    database.rollback()
    with pytest.raises(LookupError):
        load_car_configuration(database, "candidate")
    database.execute("UPDATE car_configurations SET energy_settings_json = '{}' WHERE configuration_id = 'baseline'")
    with pytest.raises(ValueError, match="snapshot"):
        create_experiment_candidate(
            database, "experiment", configuration_id="stale",
            created_at="2026-11-26T02:00:00+00:00",
        )
    with pytest.raises(LookupError):
        load_car_configuration(database, "stale")


def test_candidate_creation_rejects_closed_experiment_and_invalid_times(database):
    proposal = select_single_variable_experiments(OPTIONS, ORIGINAL).proposed[0]
    record_experiment_proposal(
        database, experiment_id="experiment", baseline_configuration_id="baseline",
        created_at="2026-11-26T01:00:00+00:00", proposal=proposal, rationale="compare",
    )
    for timestamp in ("2026-11-26T02:00:00", "2026-11-26T00:00:00+00:00"):
        with pytest.raises(ValueError):
            create_experiment_candidate(database, "experiment", configuration_id="candidate", created_at=timestamp)
    database.execute("UPDATE experiments SET status = 'completed' WHERE experiment_id = 'experiment'")
    with pytest.raises(ValueError, match="status"):
        create_experiment_candidate(
            database, "experiment", configuration_id="candidate", created_at="2026-11-26T02:00:00+00:00"
        )


def test_links_existing_baseline_and_candidate_races_without_claiming_comparison(planned_experiment):
    connection = planned_experiment
    link_recorded_race_to_experiment(connection, "experiment", "baseline-race")
    link_recorded_race_to_experiment(connection, "experiment", "candidate-race")
    link_recorded_race_to_experiment(connection, "experiment", "candidate-race")
    summary = load_experiment_summary(connection, "experiment")
    assert summary.race_ids == ("baseline-race", "candidate-race")
    assert summary.status == "planned"


@pytest.mark.parametrize("dimension,choice", [("aerodynamics", "Tow"), ("tyres_and_chassis", "Agile")])
def test_link_accepts_single_component_changes_with_matching_policy(database, dimension, choice):
    database.execute(
        "INSERT INTO policy_versions (policy_version_id, version, created_at, method) "
        "VALUES ('policy', 'v1', '2026-11-26T00:00:00+00:00', 'rules')"
    )
    candidate = SetupCombination(
        "Balanced", choice if dimension == "aerodynamics" else "Balanced",
        choice if dimension == "tyres_and_chassis" else "Balanced",
    )
    record_experiment_proposal(
        database, experiment_id="experiment", baseline_configuration_id="baseline",
        created_at="2026-11-26T01:00:00+00:00", rationale="compare", policy_version_id="policy",
        proposal=ExperimentProposal(candidate, dimension, "Balanced", choice, None),
    )
    settings = {"aerodynamics": "Balanced", "tyres_and_chassis": "Balanced"}
    settings[dimension] = choice
    save_car_configuration(database, CarConfiguration(
        "candidate", "2026-11-26T01:00:00+00:00", settings,
        {"power_delivery": "Balanced"}, "experiment",
    ))
    database.execute(
        "INSERT INTO races (race_id, configuration_id, target_distance, policy_version_id) "
        "VALUES ('race', 'candidate', 1480, 'policy')"
    )
    link_recorded_race_to_experiment(database, "experiment", "race")
    assert load_experiment_summary(database, "experiment").race_ids == ("race",)


@pytest.mark.parametrize("changes", [
    {"component_settings": {"aerodynamics": "Tow", "tyres_and_chassis": "Balanced"}},
    {"energy_settings": {"power_delivery": "Endurance"}},
    {"energy_settings": {"power_delivery": "Attack", "other_option": "different"}},
    {"component_settings": {
        "aerodynamics": "Balanced", "tyres_and_chassis": "Balanced", "development_levels": {"Pace": 2},
    }},
])
def test_link_rejects_configuration_not_matching_the_planned_single_change(planned_experiment, changes):
    for column, value in changes.items():
        planned_experiment.execute(
            f"UPDATE car_configurations SET {column}_json = ? WHERE configuration_id = 'candidate'",
            (json.dumps(value),),
        )
    with pytest.raises(ValueError, match="configuration"):
        link_recorded_race_to_experiment(planned_experiment, "experiment", "candidate-race")
    assert load_experiment_summary(planned_experiment, "experiment").race_ids == ()


def test_link_rejects_baseline_drift_policy_mismatch_and_existing_other_link(planned_experiment):
    connection = planned_experiment
    connection.execute(
        "UPDATE car_configurations SET component_settings_json = ? WHERE configuration_id = 'baseline'",
        (json.dumps({"aerodynamics": "Tow", "tyres_and_chassis": "Balanced"}),),
    )
    with pytest.raises(ValueError, match="baseline"):
        link_recorded_race_to_experiment(connection, "experiment", "baseline-race")
    connection.rollback()
    connection.execute(
        "INSERT INTO policy_versions (policy_version_id, version, created_at, method) "
        "VALUES ('policy', 'v1', '2026-11-26T00:00:00+00:00', 'rules')"
    )
    connection.execute("UPDATE races SET policy_version_id = 'policy' WHERE race_id = 'candidate-race'")
    with pytest.raises(ValueError, match="policy"):
        link_recorded_race_to_experiment(connection, "experiment", "candidate-race")
    connection.execute("UPDATE races SET policy_version_id = NULL WHERE race_id = 'candidate-race'")
    connection.execute(
        "INSERT INTO experiments SELECT 'other', created_at, baseline_configuration_id, "
        "changed_parameters_json, policy_version_id, status, rationale FROM experiments WHERE experiment_id = 'experiment'"
    )
    connection.execute("UPDATE races SET experiment_id = 'other' WHERE race_id = 'candidate-race'")
    with pytest.raises(ValueError, match="already"):
        link_recorded_race_to_experiment(connection, "experiment", "candidate-race")
    assert connection.execute(
        "SELECT experiment_id FROM races WHERE race_id = 'candidate-race'"
    ).fetchone()[0] == "other"


def test_link_is_transaction_safe_and_requires_known_records(planned_experiment):
    connection = planned_experiment
    with pytest.raises(LookupError):
        link_recorded_race_to_experiment(connection, "missing", "candidate-race")
    with pytest.raises(LookupError):
        link_recorded_race_to_experiment(connection, "experiment", "missing")
    connection.execute("UPDATE car_configurations SET notes = 'pending' WHERE configuration_id = 'baseline'")
    link_recorded_race_to_experiment(connection, "experiment", "candidate-race")
    connection.rollback()
    assert load_experiment_summary(connection, "experiment").race_ids == ()
    assert connection.execute(
        "SELECT notes FROM car_configurations WHERE configuration_id = 'baseline'"
    ).fetchone()[0] is None


@pytest.mark.parametrize("change", ["missing_snapshot", "inconsistent_candidate"])
def test_link_rejects_legacy_or_corrupt_proposal_evidence(planned_experiment, change):
    row = planned_experiment.execute(
        "SELECT changed_parameters_json FROM experiments WHERE experiment_id = 'experiment'"
    ).fetchone()
    parameters = json.loads(row[0])
    if change == "missing_snapshot":
        del parameters["baseline_configuration"]
    else:
        parameters["candidate_setup"]["aerodynamics"] = "Tow"
    planned_experiment.execute(
        "UPDATE experiments SET changed_parameters_json = ? WHERE experiment_id = 'experiment'",
        (json.dumps(parameters),),
    )
    with pytest.raises(ValueError, match="configuration|candidate"):
        link_recorded_race_to_experiment(planned_experiment, "experiment", "candidate-race")
    assert load_experiment_summary(planned_experiment, "experiment").race_ids == ()


@pytest.mark.parametrize("status", ["completed", "invalid"])
def test_link_does_not_change_closed_experiments(planned_experiment, status):
    planned_experiment.execute(
        "UPDATE experiments SET status = ? WHERE experiment_id = 'experiment'", (status,)
    )
    with pytest.raises(ValueError, match="status"):
        link_recorded_race_to_experiment(planned_experiment, "experiment", "candidate-race")
    assert load_experiment_summary(planned_experiment, "experiment").race_ids == ()
