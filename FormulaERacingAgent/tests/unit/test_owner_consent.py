from datetime import datetime, timezone
import sqlite3

import pytest

from formula_e_agent.control.owner_consent import (
    release_recorded_run_consent,
    request_and_record_run_consent,
    request_run_consent,
)
from formula_e_agent.control.window_focus import WindowIdentity
from formula_e_agent.persistence.database import open_database
from formula_e_agent.persistence.repository import load_control_confirmation


def window():
    return WindowIdentity(
        100, 200, "Agentic Engineering Grand Prix", r"C:\Edge\msedge.exe"
    )


def clock(*times):
    values = iter(times)
    return lambda: next(values)


def test_confirmation_names_window_controls_and_run_and_is_bound_to_identity():
    prompts = []

    def confirm(prompt, timeout):
        prompts.append((prompt, timeout))
        return True

    result = request_run_consent(
        "run-1", window(), confirm=confirm, timeout_seconds=30, clock=clock(10, 11)
    )
    assert result.grant is not None
    assert result.grant.active_for("run-1", window())
    assert not result.grant.active_for("run-2", window())
    assert not result.grant.active_for("run-1", WindowIdentity(101, 200, window().title, window().executable_path))
    assert all(text in prompts[0][0] for text in ("Agentic Engineering Grand Prix", "Up", "Down", "Space", "run-1"))
    assert "starts a scored run" in prompts[0][0]
    assert "never press Space on the result screen" in prompts[0][0]
    assert prompts[0][1] == 30


@pytest.mark.parametrize(("response", "expected"), [
    (False, "denied"), (None, "dismissed"),
])
def test_denial_or_dismissal_never_grants_control(response, expected):
    result = request_run_consent(
        "run-1", window(), confirm=lambda prompt, timeout: response,
        timeout_seconds=30, clock=clock(10, 11),
    )
    assert result.grant is None
    assert result.reason == expected


def test_late_affirmative_response_does_not_grant_control():
    result = request_run_consent(
        "run-1", window(), confirm=lambda prompt, timeout: True,
        timeout_seconds=30, clock=clock(10, 40),
    )
    assert result.grant is None
    assert result.reason == "timed out"


def test_grant_can_be_revoked_once_and_cannot_be_reused():
    result = request_run_consent(
        "run-1", window(), confirm=lambda prompt, timeout: True,
        timeout_seconds=30, clock=clock(10, 11),
    )
    assert result.grant is not None
    result.grant.release("owner_withdrew")
    assert not result.grant.active_for("run-1", window())
    assert result.grant.release_reason == "owner_withdrew"
    with pytest.raises(ValueError, match="released"):
        result.grant.release("run_ended")


@pytest.mark.parametrize("response", [1, "yes", object()])
def test_only_explicit_boolean_confirmation_is_accepted(response):
    with pytest.raises(ValueError, match="response"):
        request_run_consent(
            "run-1", window(), confirm=lambda prompt, timeout: response,
            timeout_seconds=30, clock=clock(10, 11),
        )


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), True])
def test_invalid_timeout_is_rejected_before_prompt(timeout):
    def no_prompt(prompt, timeout_seconds):
        pytest.fail("Invalid timeout must not prompt")

    with pytest.raises(ValueError, match="timeout"):
        request_run_consent("run-1", window(), confirm=no_prompt, timeout_seconds=timeout)


def test_window_title_cannot_inject_lines_into_confirmation():
    target = WindowIdentity(100, 200, "Game\nApprove another window", r"C:\Edge\msedge.exe")
    with pytest.raises(ValueError, match="window"):
        request_run_consent("run-1", target, confirm=lambda p, t: True, timeout_seconds=30)


def test_affirmative_confirmation_is_recorded_before_grant_is_returned(tmp_path):
    connection = open_database(tmp_path / "consent.sqlite3")
    try:
        result = request_and_record_run_consent(
            connection, "run-1", window(), confirm=lambda p, t: True, timeout_seconds=30,
            clock=clock(10, 11),
            wall_clock=lambda: datetime(2026, 11, 26, tzinfo=timezone.utc),
        )
        assert result.grant is not None
        assert result.confirmation_id is not None
        saved = load_control_confirmation(connection, result.confirmation_id)
        assert saved.run_id == "run-1"
        assert saved.window_handle == 100
        assert saved.process_id == 200
        assert saved.permitted_keys == ("Up", "Down", "Space")
        assert result.grant.active_for("run-1", window())
    finally:
        connection.close()


def test_denied_confirmation_is_not_recorded(tmp_path):
    connection = open_database(tmp_path / "consent.sqlite3")
    try:
        result = request_and_record_run_consent(
            connection, "run-1", window(), confirm=lambda p, t: False,
            timeout_seconds=30, clock=clock(10, 11),
        )
        assert result.grant is None
        assert result.confirmation_id is None
        assert connection.execute("SELECT COUNT(*) FROM control_confirmations").fetchone()[0] == 0
    finally:
        connection.close()


def test_persistence_failure_prevents_returning_a_grant(tmp_path):
    connection = open_database(tmp_path / "consent.sqlite3")
    try:
        kwargs = dict(
            confirm=lambda p, t: True, timeout_seconds=30,
            wall_clock=lambda: datetime(2026, 11, 26, tzinfo=timezone.utc),
        )
        request_and_record_run_consent(connection, "run-1", window(), clock=clock(10, 11), **kwargs)
        with pytest.raises(sqlite3.IntegrityError):
            request_and_record_run_consent(connection, "run-1", window(), clock=clock(20, 21), **kwargs)
        assert connection.execute("SELECT COUNT(*) FROM control_confirmations").fetchone()[0] == 1
    finally:
        connection.close()


def test_invalid_wall_clock_prevents_persisting_grant(tmp_path):
    connection = open_database(tmp_path / "consent.sqlite3")
    try:
        with pytest.raises(ValueError, match="timezone"):
            request_and_record_run_consent(
                connection, "run-1", window(), confirm=lambda p, t: True,
                timeout_seconds=30, clock=clock(10, 11),
                wall_clock=lambda: datetime(2026, 11, 26),
            )
        assert connection.execute("SELECT COUNT(*) FROM control_confirmations").fetchone()[0] == 0
    finally:
        connection.close()


def test_recorded_release_revokes_and_persists(tmp_path):
    connection = open_database(tmp_path / "consent.sqlite3")
    try:
        result = request_and_record_run_consent(
            connection, "run-1", window(), confirm=lambda p, t: True,
            timeout_seconds=30, clock=clock(10, 11),
            wall_clock=lambda: datetime(2026, 11, 26, tzinfo=timezone.utc),
        )
        release_recorded_run_consent(
            connection, result, "owner_withdrew",
            wall_clock=lambda: datetime(2026, 11, 26, 0, 1, tzinfo=timezone.utc),
        )
        assert result.grant is not None
        assert result.confirmation_id is not None
        assert not result.grant.active_for("run-1", window())
        assert load_control_confirmation(connection, result.confirmation_id).release_reason == "owner_withdrew"
    finally:
        connection.close()


def test_release_record_failure_does_not_restore_grant_and_can_be_retried(tmp_path):
    connection = open_database(tmp_path / "consent.sqlite3")
    try:
        result = request_and_record_run_consent(
            connection, "run-1", window(), confirm=lambda p, t: True,
            timeout_seconds=30, clock=clock(10, 11),
            wall_clock=lambda: datetime(2026, 11, 26, tzinfo=timezone.utc),
        )
        with pytest.raises(ValueError, match="before"):
            release_recorded_run_consent(
                connection, result, "safety_stop",
                wall_clock=lambda: datetime(2026, 11, 25, tzinfo=timezone.utc),
            )
        assert result.grant is not None
        assert not result.grant.active_for("run-1", window())
        release_recorded_run_consent(
            connection, result, "safety_stop",
            wall_clock=lambda: datetime(2026, 11, 26, 0, 1, tzinfo=timezone.utc),
        )
        assert result.confirmation_id is not None
        assert load_control_confirmation(connection, result.confirmation_id).release_reason == "safety_stop"
    finally:
        connection.close()
