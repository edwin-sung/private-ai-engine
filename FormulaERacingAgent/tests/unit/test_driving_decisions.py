from dataclasses import replace
import sqlite3

import pytest

from formula_e_agent.persistence.database import _SCHEMA, open_database
from formula_e_agent.persistence.repository import (
    CarConfiguration,
    DrivingDecision,
    complete_driving_decision,
    load_driving_decisions,
    save_car_configuration,
    save_driving_decision,
)


@pytest.fixture
def database(tmp_path):
    connection = open_database(tmp_path / "decisions.sqlite3")
    save_car_configuration(connection, CarConfiguration(
        "config", "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
    ))
    connection.execute(
        """INSERT INTO races (race_id, configuration_id, target_distance)
           VALUES ('race', 'config', 1480)"""
    )
    connection.commit()
    yield connection
    connection.close()


def decision(identifier="one", observed_at="2026-11-26T00:00:00+00:00"):
    return DrivingDecision(
        decision_id=identifier, race_id="race", observed_at=observed_at,
        frame_age_ms=30, state={"lane": 2}, tactic="avoid",
        action={"kind": "lane_up"}, rationale="obstacle ahead",
    )


def test_decisions_and_later_outcome_survive_reopen_in_observation_order(database):
    first = decision("first", "2026-11-26T01:00:00+01:00")
    second = decision("second", "2026-11-25T23:00:01-01:00")
    save_driving_decision(database, second)
    save_driving_decision(database, first)
    complete_driving_decision(
        database, "first", outcome={"lane": 1}, reward=0.5, latency_ms=20
    )
    path = database.execute("PRAGMA database_list").fetchone()["file"]
    reopened = open_database(path)
    try:
        records = load_driving_decisions(reopened, "race")
        assert [item.decision_id for item in records] == ["first", "second"]
        assert records[0].observed_at == "2026-11-26T00:00:00.000000+00:00"
        assert records[0].state == {"lane": 2}
        assert records[0].action == {"kind": "lane_up"}
        assert records[0].outcome == {"lane": 1}
        assert records[0].reward == 0.5
        assert records[0].latency_ms == 20
        assert records[1].outcome is None
    finally:
        reopened.close()


@pytest.mark.parametrize("changes", [
    {"decision_id": ""},
    {"race_id": ""},
    {"observed_at": "2026-11-26T00:00:00"},
    {"frame_age_ms": True},
    {"frame_age_ms": float("inf")},
    {"frame_age_ms": -1},
    {"tactic": "invented"},
    {"state": {"confidence": float("nan")}},
    {"action": []},
    {"outcome": {"distance": float("inf")}},
    {"reward": float("nan")},
    {"latency_ms": -1},
])
def test_invalid_decision_is_rejected_without_partial_record(database, changes):
    with pytest.raises((ValueError, TypeError)):
        save_driving_decision(database, replace(decision(), **changes))
    assert load_driving_decisions(database, "race") == ()


def test_unknown_race_and_duplicate_decision_are_rejected(database):
    with pytest.raises(LookupError):
        save_driving_decision(database, replace(decision(), race_id="missing"))
    save_driving_decision(database, decision())
    with pytest.raises(sqlite3.IntegrityError):
        save_driving_decision(database, decision())
    assert len(load_driving_decisions(database, "race")) == 1


def test_unknown_frame_age_remains_unknown_after_reopen(database):
    unknown = replace(decision(), frame_age_ms=None, action={"kind": "stop"})
    save_driving_decision(database, unknown)
    path = database.execute("PRAGMA database_list").fetchone()["file"]
    reopened = open_database(path)
    try:
        assert load_driving_decisions(reopened, "race")[0].frame_age_ms is None
    finally:
        reopened.close()


def test_legacy_frame_age_migration_preserves_records_links_and_schema(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    new = "frame_age_ms REAL CHECK (frame_age_ms IS NULL OR frame_age_ms >= 0)"
    old = "frame_age_ms REAL NOT NULL CHECK (frame_age_ms >= 0)"
    assert new in _SCHEMA
    connection = sqlite3.connect(path)
    connection.executescript(_SCHEMA.replace(new, old))
    connection.executescript("""
        INSERT INTO car_configurations VALUES
            ('config', '2026-11-26T00:00:00+00:00', '{}', '{}', 'baseline', NULL);
        INSERT INTO races (race_id, configuration_id, target_distance)
            VALUES ('race', 'config', 1480);
        INSERT INTO driving_decisions
            (rowid, decision_id, race_id, observed_at, frame_age_ms, state_json, tactic, action_json)
            VALUES (17, 'old', 'race', '2026-11-26T00:00:00+00:00', 25, '{}', 'none', '{}');
        INSERT INTO road_feature_observations
            (observation_id, race_id, decision_id, kind, route_distance)
            VALUES ('feature', 'race', 'old', 'car', 10);
        CREATE INDEX custom_decision_tactic ON driving_decisions(tactic);
        CREATE TABLE audit_log (decision_id TEXT);
        CREATE TRIGGER custom_decision_audit AFTER INSERT ON driving_decisions
            BEGIN INSERT INTO audit_log VALUES (NEW.decision_id); END;
        CREATE VIEW custom_decisions AS SELECT decision_id FROM driving_decisions;
    """)
    connection.close()

    connection = open_database(path)
    try:
        assert load_driving_decisions(connection, "race")[0].frame_age_ms == 25
        assert connection.execute(
            "SELECT rowid FROM driving_decisions WHERE decision_id = 'old'"
        ).fetchone()[0] == 17
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("SELECT decision_id FROM custom_decisions").fetchone()[0] == "old"
        assert connection.execute(
            "SELECT decision_id FROM road_feature_observations WHERE observation_id = 'feature'"
        ).fetchone()[0] == "old"
        save_driving_decision(connection, replace(
            decision("new"), frame_age_ms=None, action={"kind": "stop"}
        ))
        assert connection.execute("SELECT decision_id FROM audit_log").fetchone()[0] == "new"
        assert connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='index' AND name='custom_decision_tactic'"
        ).fetchone() is not None
        with pytest.raises(sqlite3.IntegrityError, match="same race"):
            connection.execute(
                "UPDATE driving_decisions SET race_id = 'different' WHERE decision_id = 'old'"
            )
        with pytest.raises(sqlite3.IntegrityError, match="same race"):
            connection.execute(
                "UPDATE road_feature_observations SET race_id = 'different' WHERE observation_id = 'feature'"
            )
    finally:
        connection.close()
    reopened = open_database(path)
    try:
        assert [item.frame_age_ms for item in load_driving_decisions(
            reopened, "race"
        )] == [None, 25]
    finally:
        reopened.close()


def test_unrecognized_legacy_schema_is_not_rewritten(tmp_path):
    path = tmp_path / "unsupported.sqlite3"
    new = "frame_age_ms REAL CHECK (frame_age_ms IS NULL OR frame_age_ms >= 0)"
    old = "frame_age_ms REAL NOT NULL CONSTRAINT legacy_age CHECK (frame_age_ms >= 0)"
    connection = sqlite3.connect(path)
    connection.executescript(_SCHEMA.replace(new, old))
    connection.executescript("""
        INSERT INTO car_configurations VALUES
            ('config', '2026-11-26T00:00:00+00:00', '{}', '{}', 'baseline', NULL);
        INSERT INTO races (race_id, configuration_id, target_distance)
            VALUES ('race', 'config', 1480);
        INSERT INTO driving_decisions
            (decision_id, race_id, observed_at, frame_age_ms, state_json, tactic, action_json)
            VALUES ('old', 'race', '2026-11-26T00:00:00+00:00', 25, '{}', 'none', '{}');
    """)
    connection.close()

    with pytest.raises(RuntimeError, match="Unsupported"):
        open_database(path)
    connection = sqlite3.connect(path)
    try:
        schema = connection.execute(
            "SELECT sql FROM sqlite_master WHERE name='driving_decisions'"
        ).fetchone()[0]
        assert old in schema
        assert connection.execute(
            "SELECT decision_id, frame_age_ms FROM driving_decisions"
        ).fetchone() == ("old", 25)
        assert connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name='_driving_decisions_age_migration'"
        ).fetchone() is None
    finally:
        connection.close()


def test_failed_legacy_migration_rolls_back_table_and_records(tmp_path):
    path = tmp_path / "migration-failure.sqlite3"
    new = "frame_age_ms REAL CHECK (frame_age_ms IS NULL OR frame_age_ms >= 0)"
    old = "frame_age_ms REAL NOT NULL CHECK (frame_age_ms >= 0)"
    connection = sqlite3.connect(path)
    connection.create_collation("CUSTOM_ORDER", lambda a, b: (a > b) - (a < b))
    connection.executescript(_SCHEMA.replace(new, old))
    connection.executescript("""
        INSERT INTO car_configurations VALUES
            ('config', '2026-11-26T00:00:00+00:00', '{}', '{}', 'baseline', NULL);
        INSERT INTO races (race_id, configuration_id, target_distance)
            VALUES ('race', 'config', 1480);
        INSERT INTO driving_decisions
            (decision_id, race_id, observed_at, frame_age_ms, state_json, tactic, action_json)
            VALUES ('old', 'race', '2026-11-26T00:00:00+00:00', 25, '{}', 'none', '{}');
        CREATE INDEX custom_collation_index ON driving_decisions(tactic COLLATE CUSTOM_ORDER);
    """)
    connection.close()
    with pytest.raises(sqlite3.OperationalError, match="collation"):
        open_database(path)
    connection = sqlite3.connect(path)
    try:
        assert old in connection.execute(
            "SELECT sql FROM sqlite_master WHERE name='driving_decisions'"
        ).fetchone()[0]
        assert connection.execute(
            "SELECT decision_id, frame_age_ms FROM driving_decisions"
        ).fetchone() == ("old", 25)
        assert connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name='custom_collation_index'"
        ).fetchone() is not None
        assert connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name='_driving_decisions_age_migration'"
        ).fetchone() is None
    finally:
        connection.close()


def test_outcome_can_only_be_recorded_once_and_unknown_decisions_fail(database):
    save_driving_decision(database, decision())
    complete_driving_decision(database, "one", outcome={"result": "avoided"})
    with pytest.raises(ValueError, match="already"):
        complete_driving_decision(database, "one", outcome={"result": "hit"})
    with pytest.raises(LookupError):
        complete_driving_decision(database, "missing", outcome={"result": "unknown"})
    assert load_driving_decisions(database, "race")[0].outcome == {"result": "avoided"}


def test_invalid_completion_and_caller_rollback_do_not_commit_other_changes(database):
    save_driving_decision(database, decision())
    database.execute("UPDATE races SET hits_taken = 1 WHERE race_id = 'race'")
    with pytest.raises(ValueError):
        complete_driving_decision(database, "one", outcome={"value": float("nan")})
    complete_driving_decision(database, "one", outcome={"result": "avoided"})
    database.rollback()
    assert load_driving_decisions(database, "race")[0].outcome is None
    assert database.execute(
        "SELECT hits_taken FROM races WHERE race_id = 'race'"
    ).fetchone()["hits_taken"] is None
