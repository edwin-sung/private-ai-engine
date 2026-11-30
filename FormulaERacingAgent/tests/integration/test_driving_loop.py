from dataclasses import replace
from datetime import datetime, timezone
import sqlite3
import time

import numpy as np
import pytest

from formula_e_agent.capture.frame_source import ScreencastObservation
from formula_e_agent.capture.freshness import CaptureLatencyCalibration, estimate_frame_age
from formula_e_agent.control.run_guard import RunSafetyContext
from formula_e_agent.control.safety_context import build_safety_context
from formula_e_agent.control import actions
from formula_e_agent.control.actions import RecordedGuardedInput
from formula_e_agent.control.watchdog import LoopStalledError
from formula_e_agent.control.owner_consent import (
    release_recorded_run_consent,
    request_and_record_run_consent,
)
from formula_e_agent.control import owner_consent
from formula_e_agent.control.window_focus import WindowIdentity
from formula_e_agent.experiments import runner
from formula_e_agent.experiments.finalisation import finalise_race
from formula_e_agent.experiments.runner import OfflineControlSimulation, OfflineDrivingLifecycle, record_offline_step
from formula_e_agent.perception.game_state import GameScreen
from formula_e_agent.perception.hud import HudObservation, ResultObservation, ResultTelemetry
from formula_e_agent.perception.running_state import RunningStateTracker
from formula_e_agent.persistence.database import open_database
from formula_e_agent.persistence.repository import (
    CarConfiguration,
    load_driving_decisions,
    load_control_confirmation,
    release_control_confirmation,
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


class MockWindow:
    foreground = 100

    def __init__(self):
        self.activation_calls = []
        self.activation_allowed = True
        self.on_activation = None

    def activate_window(self, handle):
        self.activation_calls.append(handle)
        if self.on_activation is not None:
            self.on_activation()
        if self.activation_allowed:
            self.foreground = handle
        return self.activation_allowed

    def foreground_window(self):
        return self.foreground

    def is_window(self, handle):
        return True

    def is_window_visible(self, handle):
        return True

    def is_window_minimized(self, handle):
        return False

    def is_window_cloaked(self, handle):
        return False

    def window_process_id(self, handle):
        return 200

    def window_title(self, handle):
        return "Game"

    def process_executable(self, process_id):
        return r"C:\Edge\msedge.exe"


class MockKeyboard:
    def __init__(self):
        self.events = []
        self.fail_release = False

    def down(self, key):
        self.events.append(("down", key))

    def up(self, key):
        self.events.append(("up", key))
        if self.fail_release:
            raise RuntimeError("key release failed")


@pytest.fixture
def recorded_control(tmp_path):
    database = open_database(tmp_path / "guarded.sqlite3")
    window = WindowIdentity(100, 200, "Game", r"C:\Edge\msedge.exe")
    times = iter((1.0, 2.0))
    confirmation = request_and_record_run_consent(
        database, "run-1", window, confirm=lambda prompt, timeout: True,
        timeout_seconds=30, clock=lambda: next(times),
        wall_clock=lambda: datetime(2026, 11, 26, tzinfo=timezone.utc),
    )
    keyboard = MockKeyboard()
    probe = MockWindow()
    control = RecordedGuardedInput(
        keyboard, connection=database, consent=confirmation, run_id="run-1",
        window=window, probe=probe, read_safety=lambda: SAFE,
        wall_clock=lambda: datetime(2026, 11, 27, tzinfo=timezone.utc),
    )
    yield database, confirmation, keyboard, probe, control
    database.close()


def test_recorded_guard_revokes_and_records_consent_on_focus_loss(recorded_control):
    database, confirmation, keyboard, probe, control = recorded_control
    assert control.hold("lane_up").allowed
    probe.foreground = 101
    assert not control.hold("jump").allowed
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert confirmation.confirmation_id is not None
    assert load_control_confirmation(database, confirmation.confirmation_id).release_reason == "safety_stop"
    probe.foreground = 100
    assert not control.hold("jump").allowed
    assert keyboard.events == [("down", "Up"), ("up", "Up")]


def test_recorded_guard_releases_and_records_extremely_stale_frame(recorded_control):
    database, confirmation, keyboard, _, control = recorded_control
    assert control.hold("lane_up").allowed
    control._read_safety = lambda: replace(SAFE, frame_age_ms=10**400)

    decision = control.hold("jump")

    assert not decision.allowed
    assert decision.reason == "the latest frame is stale"
    assert keyboard.events == [("down", "Up"), ("up", "Up")]
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert load_control_confirmation(database, confirmation.confirmation_id).release_reason == "safety_stop"


def test_recorded_emergency_release_frees_keys_without_touching_the_database(recorded_control):
    database, confirmation, keyboard, _, control = recorded_control
    assert control.hold("lane_up").allowed

    control.emergency_release()

    assert keyboard.events == [("down", "Up"), ("up", "Up")]
    assert load_control_confirmation(database, confirmation.confirmation_id).release_reason is None
    assert not control.hold("jump").allowed
    assert keyboard.events == [("down", "Up"), ("up", "Up")]
    assert load_control_confirmation(database, confirmation.confirmation_id).release_reason == "safety_stop"


def test_recorded_guard_activates_only_once_before_control(recorded_control):
    database, confirmation, keyboard, probe, control = recorded_control
    probe.foreground = 101
    assert control.activate_window(probe).verified
    assert probe.activation_calls == [100]
    assert control.hold("lane_up").allowed
    assert not control.activate_window(probe).verified
    assert probe.activation_calls == [100]
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert load_control_confirmation(database, confirmation.confirmation_id).release_reason == "safety_stop"
    assert keyboard.events == [("down", "Up"), ("up", "Up")]


def test_recorded_guard_denied_activation_revokes_consent(recorded_control):
    database, confirmation, keyboard, probe, control = recorded_control
    probe.foreground = 101
    probe.activation_allowed = False
    assert not control.activate_window(probe).verified
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert load_control_confirmation(database, confirmation.confirmation_id).release_reason == "safety_stop"
    assert not control.hold("lane_up").allowed
    assert keyboard.events == []


def test_recorded_guard_rechecks_consent_after_activation(recorded_control):
    database, confirmation, keyboard, probe, control = recorded_control
    probe.foreground = 101
    probe.on_activation = lambda: release_recorded_run_consent(
        database, confirmation, "owner_withdrew",
        wall_clock=lambda: datetime(2026, 11, 27, tzinfo=timezone.utc),
    )
    assert not control.activate_window(probe).verified
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "owner_withdrew"
    assert load_control_confirmation(database, confirmation.confirmation_id).release_reason == "owner_withdrew"
    assert not control.hold("lane_up").allowed
    assert keyboard.events == []


def test_recorded_guard_does_not_activate_after_consent_is_withdrawn(recorded_control):
    database, confirmation, keyboard, probe, control = recorded_control
    release_recorded_run_consent(
        database, confirmation, "owner_withdrew",
        wall_clock=lambda: datetime(2026, 11, 27, tzinfo=timezone.utc),
    )
    assert not control.activate_window(probe).verified
    assert probe.activation_calls == []
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "owner_withdrew"
    assert keyboard.events == []


def test_recorded_guard_revokes_consent_when_activation_raises(recorded_control):
    database, confirmation, keyboard, probe, control = recorded_control

    def fail_activation():
        raise RuntimeError("activation failed")

    probe.on_activation = fail_activation
    with pytest.raises(RuntimeError, match="activation failed"):
        control.activate_window(probe)
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert load_control_confirmation(database, confirmation.confirmation_id).release_reason == "safety_stop"
    assert not control.hold("lane_up").allowed
    assert keyboard.events == []


def test_recorded_guard_rejects_an_unrelated_activation_probe(recorded_control):
    _, confirmation, keyboard, _, control = recorded_control
    other = MockWindow()
    assert not control.activate_window(other).verified
    assert other.activation_calls == []
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert keyboard.events == []


def test_recorded_guard_detects_owner_withdrawal_and_releases_keys(recorded_control):
    database, confirmation, keyboard, _, control = recorded_control
    assert control.hold("lane_up").allowed
    release_recorded_run_consent(
        database, confirmation, "owner_withdrew",
        wall_clock=lambda: datetime(2026, 11, 27, tzinfo=timezone.utc),
    )
    assert not control.refresh().allowed
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "owner_withdrew"
    assert keyboard.events == [("down", "Up"), ("up", "Up")]


def test_recorded_guard_rejects_a_grant_for_another_run(recorded_control):
    database, confirmation, keyboard, probe, _ = recorded_control
    with pytest.raises(ValueError, match="consent"):
        RecordedGuardedInput(
            keyboard, connection=database, consent=confirmation, run_id="run-2",
            window=WindowIdentity(100, 200, "Game", r"C:\Edge\msedge.exe"),
            probe=probe, read_safety=lambda: SAFE,
        )
    assert keyboard.events == []


def test_recorded_guard_revokes_consent_even_when_key_release_fails(recorded_control):
    database, confirmation, keyboard, probe, control = recorded_control
    assert control.hold("lane_up").allowed
    keyboard.fail_release = True
    probe.foreground = 101
    with pytest.raises(RuntimeError, match="key release failed"):
        control.refresh()
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert confirmation.confirmation_id is not None
    assert load_control_confirmation(database, confirmation.confirmation_id).release_reason == "safety_stop"
    keyboard.fail_release = False
    assert not control.hold("jump").allowed
    assert keyboard.events == [("down", "Up"), ("up", "Up"), ("up", "Up")]


def test_recorded_guard_honors_a_release_already_saved_in_the_database(recorded_control):
    database, confirmation, keyboard, _, control = recorded_control
    assert control.hold("lane_up").allowed
    assert confirmation.confirmation_id is not None
    release_control_confirmation(
        database, confirmation.confirmation_id, "2026-11-27T00:00:00+00:00", "owner_withdrew"
    )
    assert not control.hold("jump").allowed
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "owner_withdrew"
    assert keyboard.events == [("down", "Up"), ("up", "Up")]


def test_recorded_guard_detects_focus_loss_during_safety_read(recorded_control):
    database, confirmation, keyboard, probe, control = recorded_control

    def lose_focus():
        probe.foreground = 101
        return SAFE

    control._read_safety = lose_focus
    assert not control.hold("jump").allowed
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert load_control_confirmation(database, confirmation.confirmation_id).release_reason == "safety_stop"
    assert keyboard.events == []


def test_recorded_guard_detects_recorded_withdrawal_during_safety_read(recorded_control):
    database, confirmation, keyboard, _, control = recorded_control
    assert confirmation.confirmation_id is not None

    def withdraw():
        release_control_confirmation(
            database, confirmation.confirmation_id, "2026-11-27T00:00:00+00:00", "owner_withdrew"
        )
        return SAFE

    control._read_safety = withdraw
    assert not control.hold("jump").allowed
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "owner_withdrew"
    assert keyboard.events == []


def test_recorded_guard_detects_withdrawal_during_window_verification(recorded_control):
    database, confirmation, keyboard, probe, control = recorded_control
    assert confirmation.confirmation_id is not None
    process_executable = probe.process_executable

    def withdraw_during_verification(process_id):
        release_control_confirmation(
            database, confirmation.confirmation_id, "2026-11-27T00:00:00+00:00", "owner_withdrew"
        )
        return process_executable(process_id)

    probe.process_executable = withdraw_during_verification
    assert not control.hold("jump").allowed
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "owner_withdrew"
    assert keyboard.events == []


@pytest.mark.parametrize(("elapsed_ns", "allowed"), [(89_000_000, True), (90_000_000, False)])
def test_recorded_guard_accounts_for_safety_check_time(recorded_control, monkeypatch, elapsed_ns, allowed):
    database, confirmation, keyboard, _, control = recorded_control
    clock_values = iter((1_000_000_000, 1_000_000_000 + elapsed_ns))
    monkeypatch.setattr(actions, "now_ns", lambda: next(clock_values))

    decision = control.hold("jump")

    assert decision.allowed is allowed
    assert keyboard.events == ([("down", "Space")] if allowed else [])
    if not allowed:
        assert confirmation.grant is not None
        assert confirmation.grant.release_reason == "safety_stop"
        assert load_control_confirmation(database, confirmation.confirmation_id).release_reason == "safety_stop"


def test_recorded_guard_stops_on_backwards_safety_clock(recorded_control, monkeypatch):
    _, confirmation, keyboard, _, control = recorded_control
    clock_values = iter((1_000_000_000, 999_999_999))
    monkeypatch.setattr(actions, "now_ns", lambda: next(clock_values))

    with pytest.raises(ValueError, match="clock"):
        control.hold("jump")

    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert keyboard.events == []


def test_slow_safety_check_revokes_consent_and_releases_held_key(recorded_control, monkeypatch):
    database, confirmation, keyboard, _, control = recorded_control
    assert control.hold("lane_up").allowed
    clock_values = iter((1_000_000_000, 1_090_000_000))
    monkeypatch.setattr(actions, "now_ns", lambda: next(clock_values))

    assert not control.refresh().allowed
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert load_control_confirmation(database, confirmation.confirmation_id).release_reason == "safety_stop"
    assert keyboard.events == [("down", "Up"), ("up", "Up")]


def test_elapsed_time_does_not_make_an_invalid_frame_age_valid(recorded_control, monkeypatch):
    _, _, keyboard, _, control = recorded_control
    control._read_safety = lambda: replace(SAFE, frame_age_ms=-1)
    clock_values = iter((1_000_000_000, 1_010_000_000))
    monkeypatch.setattr(actions, "now_ns", lambda: next(clock_values))

    assert not control.hold("jump").allowed
    assert keyboard.events == []


def test_recorded_guard_revokes_grant_if_database_was_released_before_construction(recorded_control):
    database, confirmation, keyboard, probe, _ = recorded_control
    assert confirmation.confirmation_id is not None
    release_control_confirmation(
        database, confirmation.confirmation_id, "2026-11-27T00:00:00+00:00", "owner_withdrew"
    )
    with pytest.raises(ValueError, match="already been released"):
        RecordedGuardedInput(
            keyboard, connection=database, consent=confirmation, run_id="run-1",
            window=WindowIdentity(100, 200, "Game", r"C:\Edge\msedge.exe"),
            probe=probe, read_safety=lambda: SAFE,
        )
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "owner_withdrew"
    assert keyboard.events == []


def test_explicit_run_stop_releases_and_records_consent(recorded_control):
    database, confirmation, keyboard, _, control = recorded_control
    assert control.hold("jump").allowed
    control.stop("run_ended")
    assert not control.hold("lane_up").allowed
    assert confirmation.confirmation_id is not None
    assert load_control_confirmation(database, confirmation.confirmation_id).release_reason == "run_ended"
    assert keyboard.events == [("down", "Space"), ("up", "Space")]


@pytest.mark.parametrize("reason", ["run_ended", "owner_withdrew", "safety_stop"])
def test_explicit_stop_revokes_consent_before_attempting_key_release(recorded_control, reason):
    _, confirmation, keyboard, _, control = recorded_control
    assert confirmation.grant is not None
    assert control.hold("lane_up").allowed
    observed = []
    release = keyboard.up

    def observe_release(key):
        observed.append(confirmation.grant.release_reason)
        release(key)

    keyboard.up = observe_release
    control.stop(reason)
    assert observed == [reason]


def test_detected_focus_loss_revokes_consent_before_attempting_key_release(recorded_control):
    _, confirmation, keyboard, probe, control = recorded_control
    assert confirmation.grant is not None
    assert control.hold("lane_up").allowed
    observed = []
    release = keyboard.up

    def observe_release(key):
        observed.append(confirmation.grant.release_reason)
        release(key)

    keyboard.up = observe_release
    probe.foreground = 101
    assert not control.refresh().allowed
    assert observed == ["safety_stop"]


def test_safety_read_failure_revokes_consent_before_attempting_key_release(recorded_control):
    database, confirmation, keyboard, _, control = recorded_control
    assert confirmation.grant is not None
    assert control.hold("lane_up").allowed
    observed = []
    release = keyboard.up

    def observe_release(key):
        observed.append(confirmation.grant.release_reason)
        release(key)

    def fail_safety():
        raise RuntimeError("safety unavailable")

    keyboard.up = observe_release
    control._read_safety = fail_safety
    with pytest.raises(RuntimeError, match="safety unavailable"):
        control.refresh()
    assert observed == ["safety_stop"]
    assert confirmation.confirmation_id is not None
    assert load_control_confirmation(database, confirmation.confirmation_id).release_reason == "safety_stop"
    assert not control.hold("jump").allowed
    assert keyboard.events == [("down", "Up"), ("up", "Up")]


def test_invalid_stop_reason_still_stops_and_records_safety_release(recorded_control):
    database, confirmation, keyboard, _, control = recorded_control
    assert control.hold("lane_up").allowed
    with pytest.raises(ValueError, match="Invalid control stop reason"):
        control.stop("invalid")
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert confirmation.confirmation_id is not None
    assert load_control_confirmation(database, confirmation.confirmation_id).release_reason == "safety_stop"
    assert not control.hold("jump").allowed
    assert keyboard.events == [("down", "Up"), ("up", "Up")]


def test_invalid_stop_reason_preserves_cleanup_failure(recorded_control):
    _, confirmation, keyboard, _, control = recorded_control
    assert control.hold("lane_up").allowed
    keyboard.fail_release = True
    with pytest.raises(ExceptionGroup) as error:
        control.stop("invalid")
    assert [str(item) for item in error.value.exceptions] == [
        "Invalid control stop reason.", "key release failed",
    ]
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    keyboard.fail_release = False
    assert not control.hold("jump").allowed
    assert keyboard.events == [("down", "Up"), ("up", "Up"), ("up", "Up")]


def test_recorded_guard_reports_and_retries_key_and_consent_release_failures(
    recorded_control, monkeypatch
):
    database, confirmation, keyboard, probe, control = recorded_control
    assert control.hold("lane_up").allowed
    keyboard.fail_release = True
    probe.foreground = 101
    release = owner_consent.release_control_confirmation

    def failed_record(*args):
        raise sqlite3.OperationalError("recording failed")

    monkeypatch.setattr(owner_consent, "release_control_confirmation", failed_record)
    with pytest.raises(ExceptionGroup) as error:
        control.refresh()
    assert [str(item) for item in error.value.exceptions] == ["key release failed", "recording failed"]
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert confirmation.confirmation_id is not None
    assert load_control_confirmation(database, confirmation.confirmation_id).released_at is None

    monkeypatch.setattr(owner_consent, "release_control_confirmation", release)
    keyboard.fail_release = False
    assert not control.hold("jump").allowed
    assert load_control_confirmation(database, confirmation.confirmation_id).release_reason == "safety_stop"
    assert keyboard.events == [("down", "Up"), ("up", "Up"), ("up", "Up")]


def test_recorded_guard_rejects_mismatched_confirmation_id(recorded_control):
    database, confirmation, keyboard, probe, _ = recorded_control
    forged = replace(confirmation, confirmation_id="different")
    with pytest.raises(ValueError, match="consent"):
        RecordedGuardedInput(
            keyboard, connection=database, consent=forged, run_id="run-1",
            window=WindowIdentity(100, 200, "Game", r"C:\Edge\msedge.exe"),
            probe=probe, read_safety=lambda: SAFE,
        )
    assert keyboard.events == []


def test_recorded_guard_revokes_grant_if_confirmation_cannot_be_verified(recorded_control):
    database, confirmation, keyboard, probe, _ = recorded_control
    assert confirmation.confirmation_id is not None
    database.execute(
        "UPDATE control_confirmations SET window_title = ? WHERE confirmation_id = ?",
        ("Different window", confirmation.confirmation_id),
    )
    with pytest.raises(ValueError, match="does not match"):
        RecordedGuardedInput(
            keyboard, connection=database, consent=confirmation, run_id="run-1",
            window=WindowIdentity(100, 200, "Game", r"C:\Edge\msedge.exe"),
            probe=probe, read_safety=lambda: SAFE,
        )
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert keyboard.events == []


def lifecycle():
    return OfflineDrivingLifecycle(
        horizon_seconds=2, lane_change_seconds=0.3,
        jump_response_seconds=0.2, safety_margin_seconds=0.1,
    )


def build_simulation(recorded_control, **options):
    database, confirmation, _, probe, _ = recorded_control
    save_car_configuration(database, CarConfiguration(
        "config", "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
    ))
    database.execute(
        "INSERT INTO races (race_id, configuration_id, target_distance) VALUES (?, ?, ?)",
        ("run-1", "config", 1480),
    )
    database.commit()
    instance = OfflineControlSimulation(
        connection=database, consent=confirmation, run_id="run-1",
        window=WindowIdentity(100, 200, "Game", r"C:\Edge\msedge.exe"),
        probe=probe, lifecycle=lifecycle(),
        wall_clock=lambda: datetime(2026, 11, 27, tzinfo=timezone.utc),
        **options,
    )
    return database, confirmation, probe, instance


@pytest.fixture
def simulation(recorded_control):
    return build_simulation(recorded_control)


class FakeClock:
    def __init__(self):
        self.now_ns = 1_000_000_000

    def __call__(self):
        return self.now_ns

    def advance_ms(self, milliseconds):
        self.now_ns += milliseconds * 1_000_000


@pytest.fixture
def watched(recorded_control):
    clock = FakeClock()
    database, confirmation, probe, instance = build_simulation(
        recorded_control, watchdog_deadline_ns=250_000_000, watchdog_clock=clock
    )
    return database, confirmation, clock, instance


def test_offline_simulation_records_proposals_and_only_simulated_events(simulation):
    database, _, _, instance = simulation
    first = instance.step(SAFE, OBSERVATION)
    clear = replace(
        OBSERVATION,
        lanes=(LaneForecast(1, 4, True), LaneForecast(2, 3), LaneForecast(3, 4, True)),
        hazard=None,
    )
    second = instance.step(SAFE, clear)
    assert first.decision.action == "lane_up"
    assert second.decision.action == "hold"
    assert instance.events == (("down", "Up"), ("up", "Up"))
    records = {record.decision_id: record for record in load_driving_decisions(database, "run-1")}
    assert records[first.decision_id].action["status"] == "proposed"
    assert records[first.decision_id].outcome["status"] == "simulated"
    assert records[second.decision_id].outcome["status"] == "simulated"


def test_offline_simulation_outcome_is_persistent_after_reopening(simulation):
    database, _, _, instance = simulation
    step = instance.step(SAFE, OBSERVATION)
    path = database.execute("PRAGMA database_list").fetchone()["file"]
    reopened = open_database(path)
    try:
        recorded = load_driving_decisions(reopened, "run-1")
        assert len(recorded) == 1
        assert recorded[0].decision_id == step.decision_id
        assert recorded[0].outcome["status"] == "simulated"
    finally:
        reopened.close()


def test_offline_simulation_focus_loss_blocks_and_latches_stop(simulation):
    database, confirmation, probe, instance = simulation
    instance.step(SAFE, OBSERVATION)
    probe.foreground = 101
    blocked = instance.step(SAFE, OBSERVATION)
    probe.foreground = 100
    stopped = instance.step(SAFE, OBSERVATION)
    records = {record.decision_id: record for record in load_driving_decisions(database, "run-1")}
    assert records[blocked.decision_id].outcome["status"] == "blocked"
    assert stopped.decision.action == "stop"
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert instance.events == (("down", "Up"), ("up", "Up"))


def test_offline_simulation_hit_stops_and_never_resumes(simulation):
    database, _, _, instance = simulation
    instance.step(SAFE, OBSERVATION)
    stopped = instance.step(replace(SAFE, hits_taken=1), OBSERVATION)
    assert stopped.decision.action == "stop"
    assert instance.step(SAFE, OBSERVATION).decision.action == "stop"
    records = {record.decision_id: record for record in load_driving_decisions(database, "run-1")}
    assert records[stopped.decision_id].outcome["status"] == "stopped"
    assert instance.events == (("down", "Up"), ("up", "Up"))


def test_recorded_perception_chain_drives_then_stops_when_the_run_time_freezes(simulation):
    database, confirmation, _, instance = simulation
    tracker = RunningStateTracker()
    calibration = CaptureLatencyCalibration.from_samples(
        [20.0] * 30, scope="game", calibrated_at_ns=0, valid_for_ns=60_000_000_000
    )
    frame = np.zeros((1, 1, 3), np.uint8)

    def context(at_ms, run_time):
        now_ns = at_ms * 1_000_000
        hud = tracker.observe(
            HudObservation(charge_percent=80.0, velocity_kmh=120.0, run_time_seconds=run_time,
                           distance_km=run_time * 10),
            observed_at_ns=now_ns,
        )
        age = estimate_frame_age(
            ScreencastObservation(frame, now_ns - 10_000_000, None),
            now_ns=now_ns, calibration=calibration, scope="game",
        )
        return build_safety_context(
            hud, age, owner_enabled=True, organiser_permission=True, visible=True,
            native_foreground_verified=True, run_consent_active=True, hits_taken=0,
        )

    # The first observation can never be running, so the loop must warm the tracker up before it steps.
    assert context(1000, 3.0).screen is GameScreen.UNKNOWN
    assert instance.step(context(1100, 3.1), OBSERVATION).decision.action == "lane_up"
    assert instance.step(context(1200, 3.2), OBSERVATION).decision.action == "lane_up"
    assert instance.events == (("down", "Up"),)

    assert instance.step(context(1600, 3.2), OBSERVATION).decision.action == "lane_up"
    stopped = instance.step(context(1800, 3.2), OBSERVATION)

    assert (stopped.decision.action, stopped.decision.reason) == ("stop", "the game is not in a running state")
    assert instance.events == (("down", "Up"), ("up", "Up"))
    assert confirmation.grant is not None and confirmation.grant.release_reason == "safety_stop"
    result = ResultObservation("verified", ResultTelemetry(hits_taken=0, running_time_seconds=3.2), "charge_empty")
    ended = finalise_race(
        database, "run-1", result=result, final_hud=HudObservation(distance_km=32.0),
        finish_observed=False, ended_at=datetime(2026, 11, 27, tzinfo=timezone.utc),
    )
    assert ended.outcome == "ended"
    assert database.execute("SELECT status FROM races WHERE race_id = 'run-1'").fetchone()[0] == "ended"


@pytest.mark.parametrize("unsafe", [
    replace(SAFE, screen=GameScreen.RESULT),
    replace(SAFE, screen=GameScreen.PAUSED),
    replace(SAFE, screen=GameScreen.UNKNOWN),
    replace(SAFE, owner_enabled=False),
    replace(SAFE, visible=False),
    replace(SAFE, native_foreground_verified=False),
    replace(SAFE, run_consent_active=False),
    replace(SAFE, capture_freshness_verified=False),
    replace(SAFE, frame_age_ms=None),
    replace(SAFE, frame_age_ms=100),
    replace(SAFE, organiser_permission=False),
    replace(SAFE, hits_taken=None),
])
def test_offline_simulation_unsafe_facts_never_generate_keydown(simulation, unsafe):
    _, _, _, instance = simulation
    assert instance.step(unsafe, OBSERVATION).decision.action == "stop"
    assert instance.step(SAFE, OBSERVATION).decision.action == "stop"
    assert instance.events == ()


def test_offline_simulation_detects_recorded_owner_withdrawal(simulation):
    database, confirmation, _, instance = simulation
    instance.step(SAFE, OBSERVATION)
    release_recorded_run_consent(
        database, confirmation, "owner_withdrew",
        wall_clock=lambda: datetime(2026, 11, 27, tzinfo=timezone.utc),
    )
    blocked = instance.step(SAFE, OBSERVATION)
    records = {record.decision_id: record for record in load_driving_decisions(database, "run-1")}
    assert records[blocked.decision_id].outcome["status"] == "blocked"
    assert instance.step(SAFE, OBSERVATION).decision.action == "stop"
    assert instance.events == (("down", "Up"), ("up", "Up"))


def test_offline_simulation_interruption_releases_and_revokes_between_steps(simulation):
    database, confirmation, _, instance = simulation
    instance.step(SAFE, OBSERVATION)
    instance.interrupt("capture disconnected")
    stopped = instance.step(SAFE, OBSERVATION)
    assert stopped.decision.action == "stop"
    assert stopped.decision.reason == "capture disconnected"
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert confirmation.confirmation_id is not None
    assert load_control_confirmation(database, confirmation.confirmation_id).release_reason == "safety_stop"
    assert instance.events == (("down", "Up"), ("up", "Up"))


def test_offline_simulation_invalid_interruption_still_stops(simulation):
    _, confirmation, _, instance = simulation
    instance.step(SAFE, OBSERVATION)
    with pytest.raises(ValueError, match="interruption reason"):
        instance.interrupt("")
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert instance.step(SAFE, OBSERVATION).decision.action == "stop"
    assert instance.events == (("down", "Up"), ("up", "Up"))


def test_the_watchdog_is_off_unless_a_deadline_is_requested(simulation):
    assert simulation[3].watchdog is None


def test_steps_inside_the_deadline_keep_the_run_going(watched):
    _, confirmation, clock, instance = watched
    for _ in range(4):
        assert instance.step(SAFE, OBSERVATION).decision.action == "lane_up"
        clock.advance_ms(200)

    assert not instance.watchdog.tripped
    assert confirmation.grant is not None and confirmation.grant.release_reason is None


def test_a_late_step_is_a_stall_that_releases_keys_and_revokes_consent(watched):
    database, confirmation, clock, instance = watched
    instance.step(SAFE, OBSERVATION)
    clock.advance_ms(300)

    with pytest.raises(LoopStalledError):
        instance.step(SAFE, OBSERVATION)

    assert instance.watchdog.tripped and instance.watchdog.release_confirmed
    assert instance.events == (("down", "Up"), ("up", "Up"))
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert len(load_driving_decisions(database, "run-1")) == 1
    stopped = instance.step(SAFE, OBSERVATION)
    assert (stopped.decision.action, stopped.decision.reason) == ("stop", "driving loop stalled")
    assert instance.events == (("down", "Up"), ("up", "Up"))


def test_a_watchdog_trip_between_steps_releases_keys_before_the_next_step(watched):
    _, confirmation, clock, instance = watched
    instance.step(SAFE, OBSERVATION)
    clock.advance_ms(300)

    assert instance.watchdog.check()
    assert instance.events == (("down", "Up"), ("up", "Up"))
    assert confirmation.grant is not None and confirmation.grant.release_reason is None
    with pytest.raises(LoopStalledError):
        instance.step(SAFE, OBSERVATION)

    assert confirmation.grant.release_reason == "safety_stop"
    assert instance.events == (("down", "Up"), ("up", "Up"))


def test_a_finished_run_is_not_reported_as_a_stall(watched):
    _, _, clock, instance = watched
    instance.step(SAFE, OBSERVATION)
    assert instance.step(replace(SAFE, hits_taken=1), OBSERVATION).decision.action == "stop"
    clock.advance_ms(5_000)

    assert instance.step(SAFE, OBSERVATION).decision.action == "stop"
    assert not instance.watchdog.tripped


def test_the_watchdog_thread_releases_keys_while_the_loop_is_blocked(recorded_control):
    _, _, _, instance = build_simulation(
        recorded_control, watchdog_deadline_ns=50_000_000
    )
    instance.step(SAFE, OBSERVATION)
    instance.start_watchdog(interval_seconds=0.005)
    try:
        deadline = time.monotonic() + 2.0
        while instance.events != (("down", "Up"), ("up", "Up")) and time.monotonic() < deadline:
            time.sleep(0.005)
    finally:
        instance.close()

    assert instance.events == (("down", "Up"), ("up", "Up"))
    assert instance.watchdog.tripped


def test_offline_simulation_rejects_nonrunning_race_and_releases_keys(simulation):
    database, confirmation, _, instance = simulation
    instance.step(SAFE, OBSERVATION)
    database.execute("UPDATE races SET status = 'interrupted' WHERE race_id = 'run-1'")
    with pytest.raises(ValueError, match="running race"):
        instance.step(SAFE, OBSERVATION)
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert len(load_driving_decisions(database, "run-1")) == 1
    assert instance.events == (("down", "Up"), ("up", "Up"))


def test_offline_simulation_recording_failure_releases_and_revokes(simulation, monkeypatch):
    _, confirmation, _, instance = simulation
    complete = runner.complete_driving_decision

    def fail_recording(*args, **kwargs):
        raise sqlite3.OperationalError("outcome recording failed")

    monkeypatch.setattr(runner, "complete_driving_decision", fail_recording)
    with pytest.raises(sqlite3.OperationalError, match="outcome recording failed"):
        instance.step(SAFE, OBSERVATION)
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert instance.events == (("down", "Up"), ("up", "Up"))
    monkeypatch.setattr(runner, "complete_driving_decision", complete)
    assert instance.step(SAFE, OBSERVATION).decision.action == "stop"
    assert instance.events == (("down", "Up"), ("up", "Up"))


def test_offline_simulation_reports_both_outcome_and_consent_recording_failures(simulation, monkeypatch):
    _, confirmation, _, instance = simulation

    def fail_outcome(*args, **kwargs):
        raise sqlite3.OperationalError("outcome recording failed")

    def fail_consent(*args, **kwargs):
        raise sqlite3.OperationalError("consent recording failed")

    monkeypatch.setattr(runner, "complete_driving_decision", fail_outcome)
    monkeypatch.setattr(owner_consent, "release_control_confirmation", fail_consent)
    with pytest.raises(ExceptionGroup) as error:
        instance.step(SAFE, OBSERVATION)
    assert [str(item) for item in error.value.exceptions] == [
        "outcome recording failed", "consent recording failed",
    ]
    assert confirmation.grant is not None
    assert confirmation.grant.release_reason == "safety_stop"
    assert instance.events == (("down", "Up"), ("up", "Up"))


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
