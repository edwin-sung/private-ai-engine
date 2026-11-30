from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from typing import Literal, Protocol

from formula_e_agent.clock import now_ns
from formula_e_agent.control.owner_consent import ConsentResult, release_recorded_run_consent
from formula_e_agent.control.run_guard import RunSafetyContext, SafetyDecision, assess_run_safety
from formula_e_agent.control.window_focus import (
    WindowActivationProbe,
    WindowFocusCheck,
    WindowIdentity,
    WindowProbe,
    request_foreground_activation,
    verify_foreground_window,
)
from formula_e_agent.persistence.repository import ControlConfirmation, load_control_confirmation


class KeyboardBoundary(Protocol):
    def down(self, key: str) -> None: ...

    def up(self, key: str) -> None: ...


class GuardedInput:
    """Mockable input boundary; it is not connected to a live keyboard.

    stop() may be called from a watchdog thread: the key lock covers only held-key state and
    keyboard calls, never the safety read, so a stalled read cannot delay a release.
    """

    def __init__(
        self, keyboard: KeyboardBoundary, *, read_safety: Callable[[], RunSafetyContext]
    ) -> None:
        self._keyboard = keyboard
        self._read_safety = read_safety
        self._key_lock = threading.RLock()
        self._held: set[str] = set()
        self._release_uncertain = False
        self._stopped: SafetyDecision | None = None

    def refresh(self) -> SafetyDecision:
        if self._stopped is not None:
            self.release_all()
            return self._stopped
        try:
            decision = assess_run_safety(self._read_safety())
        except BaseException as error:
            self._stopped = SafetyDecision(False, "safety evaluation failed")
            self._release_after_failure(error)
            raise
        if not decision.allowed:
            self._stopped = decision
            self.release_all()
        return decision

    def hold(self, action: Literal["lane_up", "lane_down", "jump"]) -> SafetyDecision:
        keys = {"lane_up": "Up", "lane_down": "Down", "jump": "Space"}
        if not isinstance(action, str) or action not in keys:
            error = ValueError("Unsupported driving action.")
            if self._stopped is None:
                self._stopped = SafetyDecision(False, "unsupported driving action")
            self._release_after_failure(error)
            raise error
        if self._release_uncertain:
            self.release_all()
        decision = self.refresh()
        if not decision.allowed:
            return decision
        key = keys[action]
        if key in self._held:
            return decision
        if self._held:
            self.release_all()
            decision = self.refresh()
            if not decision.allowed:
                return decision
        with self._key_lock:
            if self._stopped is not None:
                return self._stopped
            self._held.add(key)
            try:
                self._keyboard.down(key)
            except BaseException as error:
                self._stopped = SafetyDecision(False, "keyboard input failed")
                self._release_after_failure(error)
                raise
        return decision

    def _release_after_failure(self, error: BaseException) -> None:
        try:
            self.release_all()
        except BaseException as release_error:
            raise BaseExceptionGroup(
                "Input operation and key release both failed.", [error, release_error]
            ) from None

    def stop(self) -> None:
        with self._key_lock:
            if self._stopped is None:
                self._stopped = SafetyDecision(False, "control stopped")
            self.release_all()

    def release_all(self) -> None:
        with self._key_lock:
            released = False
            try:
                for key in sorted(self._held):
                    self._keyboard.up(key)
                    self._held.remove(key)
                released = True
            finally:
                self._release_uncertain = not released
                if not released and self._stopped is None:
                    self._stopped = SafetyDecision(False, "key release failed")


class RecordedGuardedInput:
    """Mockable sequential integration; it does not make live input safe."""

    def __init__(
        self,
        keyboard: KeyboardBoundary,
        *,
        connection: sqlite3.Connection,
        consent: ConsentResult,
        run_id: str,
        window: WindowIdentity,
        probe: WindowProbe,
        read_safety: Callable[[], RunSafetyContext],
        wall_clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        grant = consent.grant
        confirmation_id = consent.confirmation_id
        if (
            grant is None or confirmation_id is None
            or not grant.recorded_for(confirmation_id, run_id, window)
        ):
            raise ValueError("An active recorded consent grant for this run and window is required.")
        self._connection = connection
        self._consent = consent
        self._grant = grant
        self._confirmation_id = confirmation_id
        self._run_id = run_id
        self._window = window
        self._probe = probe
        self._read_safety = read_safety
        self._wall_clock = wall_clock
        self._release_done = False
        self._activation_attempted = False
        self._input_started = False
        try:
            confirmation = self._load_confirmation()
        except BaseException:
            grant.release_if_active("safety_stop")
            raise
        if confirmation.release_reason is not None:
            grant.release_if_active(confirmation.release_reason)
            raise ValueError("The recorded consent has already been released.")
        self._input = GuardedInput(keyboard, read_safety=self._read_verified_safety)

    def _load_confirmation(self) -> ControlConfirmation:
        confirmation = load_control_confirmation(self._connection, self._confirmation_id)
        if (
            confirmation.run_id != self._run_id
            or confirmation.window_handle != self._window.handle
            or confirmation.process_id != self._window.process_id
            or confirmation.window_title != self._window.title
            or confirmation.executable_path != self._window.executable_path
            or confirmation.permitted_keys != ("Up", "Down", "Space")
            or (confirmation.released_at is None) != (confirmation.release_reason is None)
        ):
            raise ValueError("Recorded consent does not match the run and window.")
        return confirmation

    def _read_verified_safety(self) -> RunSafetyContext:
        try:
            started_ns = now_ns()
            supplied = self._read_safety()
            confirmation = self._load_confirmation()
            if confirmation.release_reason is not None:
                self._grant.release_if_active(confirmation.release_reason)
            focus = verify_foreground_window(self._probe, self._window)
            confirmation = self._load_confirmation()
            if confirmation.release_reason is not None:
                self._grant.release_if_active(confirmation.release_reason)
            checked_ns = now_ns()
            if (
                type(started_ns) is not int or started_ns < 0
                or type(checked_ns) is not int or checked_ns < started_ns
            ):
                raise ValueError("Safety clock is invalid or moved backwards.")
            frame_age = supplied.frame_age_ms
            if (
                not isinstance(frame_age, bool)
                and isinstance(frame_age, (int, float))
                and 0 <= frame_age < 100
            ):
                frame_age += (checked_ns - started_ns) / 1_000_000
            context = replace(
                supplied,
                frame_age_ms=frame_age,
                native_foreground_verified=focus.verified,
                run_consent_active=(
                    confirmation.released_at is None
                    and self._grant.active_for(self._run_id, self._window)
                ),
            )
            if not assess_run_safety(context).allowed:
                self._grant.release_if_active("safety_stop")
            return context
        except BaseException:
            self._grant.release_if_active("safety_stop")
            raise

    def _record_stop(self, reason: str) -> None:
        if self._release_done:
            return
        actual_reason = self._grant.release_if_active(reason)
        confirmation = self._load_confirmation()
        if confirmation.released_at is not None:
            if confirmation.release_reason != actual_reason:
                raise ValueError("Recorded consent release does not match the in-memory grant.")
        else:
            release_recorded_run_consent(
                self._connection, self._consent, actual_reason, wall_clock=self._wall_clock
            )
        self._release_done = True

    def _record_after_failure(self, error: BaseException, reason: str) -> None:
        try:
            self._record_stop(reason)
        except BaseException as record_error:
            raise BaseExceptionGroup(
                "Input operation and consent release recording both failed.", [error, record_error]
            ) from None

    def refresh(self) -> SafetyDecision:
        try:
            decision = self._input.refresh()
        except BaseException as error:
            self._record_after_failure(error, "safety_stop")
            raise
        if not decision.allowed:
            self._record_stop("safety_stop")
        return decision

    def _recorded_consent_active(self) -> bool:
        confirmation = self._load_confirmation()
        if confirmation.release_reason is not None:
            self._grant.release_if_active(confirmation.release_reason)
        return confirmation.released_at is None and self._grant.recorded_for(
            self._confirmation_id, self._run_id, self._window
        )

    def activate_window(self, probe: WindowActivationProbe) -> WindowFocusCheck:
        """Request one initial activation while the recorded run grant remains active."""
        try:
            if self._activation_attempted or self._input_started:
                result = WindowFocusCheck(False, "Window activation is no longer available.")
            elif probe is not self._probe:
                result = WindowFocusCheck(False, "Activation probe does not match the control probe.")
            else:
                self._activation_attempted = True
                if not self._recorded_consent_active():
                    result = WindowFocusCheck(False, "Recorded run consent is no longer active.")
                else:
                    result = request_foreground_activation(probe, self._window, authorized=True)
                    if result.verified:
                        if not self._recorded_consent_active():
                            result = WindowFocusCheck(False, "Recorded run consent was withdrawn.")
                        else:
                            result = verify_foreground_window(probe, self._window)
        except BaseException as error:
            try:
                self.stop("safety_stop")
            except BaseException as stop_error:
                raise BaseExceptionGroup(
                    "Window activation and safety stop both failed.", [error, stop_error]
                ) from None
            raise
        if not result.verified:
            self.stop("safety_stop")
        return result

    def hold(self, action: Literal["lane_up", "lane_down", "jump"]) -> SafetyDecision:
        self._input_started = True
        try:
            decision = self._input.hold(action)
        except BaseException as error:
            self._record_after_failure(error, "safety_stop")
            raise
        if not decision.allowed:
            self._record_stop("safety_stop")
        return decision

    def emergency_release(self) -> None:
        """Release held keys only; safe to call from a watchdog thread and never records consent.

        The next call from the driving thread sees the stopped state and records the release.
        """
        self._input.stop()

    def release_all(self) -> None:
        try:
            self._input.release_all()
        except BaseException as error:
            self._record_after_failure(error, "safety_stop")
            raise

    def stop(self, reason: Literal["run_ended", "owner_withdrew", "safety_stop"]) -> None:
        if reason not in ("run_ended", "owner_withdrew", "safety_stop"):
            error = ValueError("Invalid control stop reason.")
            try:
                self.stop("safety_stop")
            except BaseException as stop_error:
                raise BaseExceptionGroup(
                    "Invalid stop reason and safety stop both failed.", [error, stop_error]
                ) from None
            raise error
        self._grant.release_if_active(reason)
        try:
            self._input.stop()
        except BaseException as error:
            self._record_after_failure(error, reason)
            raise
        self._record_stop(reason)
