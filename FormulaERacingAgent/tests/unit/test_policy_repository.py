from dataclasses import replace

import pytest

from formula_e_agent.persistence.database import open_database
from formula_e_agent.persistence.repository import (
    PolicyVersion,
    load_policy_ancestry,
    load_policy_version,
    save_policy_version,
)


def version(identifier, *, parent=None, created_at="2026-11-26T00:00:00+00:00"):
    return PolicyVersion(
        policy_version_id=identifier, version=identifier, created_at=created_at,
        method="rules", parent_version_id=parent, training_runs=2,
    )


def test_policy_ancestry_and_training_count_survive_database_reopen(tmp_path):
    path = tmp_path / "policy.sqlite3"
    connection = open_database(path)
    original = version("baseline")
    child = version("next", parent="baseline", created_at="2026-11-26T00:01:00+00:00")
    save_policy_version(connection, original)
    save_policy_version(connection, child)
    connection.close()

    connection = open_database(path)
    try:
        assert load_policy_version(connection, "baseline") == original
        assert load_policy_version(connection, "next") == child
        assert load_policy_ancestry(connection, "next") == (original, child)
    finally:
        connection.close()


def test_policy_ancestry_rejects_cycles_in_existing_records(tmp_path):
    connection = open_database(tmp_path / "policy.sqlite3")
    try:
        save_policy_version(connection, version("baseline"))
        save_policy_version(connection, version(
            "next", parent="baseline", created_at="2026-11-26T00:01:00+00:00"
        ))
        connection.execute(
            "UPDATE policy_versions SET parent_version_id = 'next' WHERE policy_version_id = 'baseline'"
        )
        connection.commit()
        with pytest.raises(ValueError, match="cycle"):
            load_policy_ancestry(connection, "next")
    finally:
        connection.close()


def test_policy_ancestry_rejects_out_of_order_existing_records(tmp_path):
    connection = open_database(tmp_path / "policy.sqlite3")
    try:
        save_policy_version(connection, version("baseline"))
        save_policy_version(connection, version(
            "next", parent="baseline", created_at="2026-11-26T00:01:00+00:00"
        ))
        connection.execute(
            "UPDATE policy_versions SET created_at = ? WHERE policy_version_id = 'next'",
            ("2026-11-26T01:00:00+02:00",),
        )
        connection.commit()
        with pytest.raises(ValueError, match="creation order"):
            load_policy_ancestry(connection, "next")
    finally:
        connection.close()


def test_policy_rejects_missing_or_non_earlier_parent(tmp_path):
    connection = open_database(tmp_path / "policy.sqlite3")
    try:
        save_policy_version(connection, version("baseline"))
        with pytest.raises(LookupError):
            save_policy_version(connection, version("missing-child", parent="unknown"))
        with pytest.raises(ValueError, match="earlier"):
            save_policy_version(connection, version("child", parent="baseline"))
        with pytest.raises(ValueError, match="own parent"):
            save_policy_version(connection, version("self", parent="self"))
    finally:
        connection.close()


def test_parent_order_compares_absolute_times_not_timestamp_strings(tmp_path):
    connection = open_database(tmp_path / "policy.sqlite3")
    try:
        save_policy_version(connection, version("baseline"))
        with pytest.raises(ValueError, match="earlier"):
            save_policy_version(connection, version(
                "before", parent="baseline", created_at="2026-11-26T01:00:00+02:00"
            ))
        save_policy_version(connection, version(
            "after", parent="baseline", created_at="2026-11-25T23:01:00-01:00"
        ))
        assert load_policy_version(connection, "after").parent_version_id == "baseline"
    finally:
        connection.close()


@pytest.mark.parametrize("changes", [
    {"policy_version_id": ""},
    {"version": " "},
    {"method": ""},
    {"training_runs": -1},
    {"training_runs": True},
    {"created_at": "2026-11-26T00:00:00"},
])
def test_policy_rejects_invalid_metadata(tmp_path, changes):
    connection = open_database(tmp_path / "policy.sqlite3")
    try:
        with pytest.raises(ValueError):
            save_policy_version(connection, replace(version("policy"), **changes))
    finally:
        connection.close()
