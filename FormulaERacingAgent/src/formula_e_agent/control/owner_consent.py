from __future__ import annotations

import math
import sqlite3
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from uuid import uuid4

from formula_e_agent.control.window_focus import WindowIdentity, is_valid_window_identity
from formula_e_agent.persistence.repository import (
    ControlConfirmation,
    release_control_confirmation,
    save_control_confirmation,
)


class RunConsent:
    def __init__(self, run_id: str, window: WindowIdentity, confirmed_at_monotonic: float) -> None:
        self._run_id = run_id
        self._window = window
        self._confirmed_at_monotonic = confirmed_at_monotonic
        self._confirmation_id: str | None = None
        self._release_reason: str | None = None
        self._lock = Lock()

    @property
    def release_reason(self) -> str | None:
        with self._lock:
            return self._release_reason

    def active_for(self, run_id: str, window: WindowIdentity) -> bool:
        with self._lock:
            return self._release_reason is None and self._run_id == run_id and self._window == window

    def recorded_for(self, confirmation_id: str, run_id: str, window: WindowIdentity) -> bool:
        with self._lock:
            return (
                self._confirmation_id == confirmation_id
                and self._run_id == run_id
                and self._window == window
                and self._release_reason is None
            )

    def release_if_active(self, reason: str) -> str:
        if reason not in ("run_ended", "owner_withdrew", "foreground_lost", "safety_stop"):
            raise ValueError("Invalid consent release reason.")
        with self._lock:
            if self._release_reason is None:
                self._release_reason = reason
            return self._release_reason

    def release(self, reason: str) -> None:
        if reason not in ("run_ended", "owner_withdrew", "foreground_lost", "safety_stop"):
            raise ValueError("Invalid consent release reason.")
        with self._lock:
            if self._release_reason is not None:
                raise ValueError("Consent has already been released.")
            self._release_reason = reason


@dataclass(frozen=True)
class ConsentResult:
    grant: RunConsent | None
    reason: str
    confirmation_id: str | None = None


def _safe_prompt_text(text: str) -> bool:
    return bool(text.strip()) and not any(
        unicodedata.category(character).startswith("C") for character in text
    )


def request_run_consent(
    run_id: str,
    window: WindowIdentity,
    *,
    confirm: Callable[[str, float], bool | None],
    timeout_seconds: float,
    clock: Callable[[], float] = time.monotonic,
) -> ConsentResult:
    """Request a run-bound grant; the confirmation adapter must enforce its own timeout."""
    if not isinstance(run_id, str) or not _safe_prompt_text(run_id):
        raise ValueError("A valid run identifier is required.")
    if not is_valid_window_identity(window) or not _safe_prompt_text(window.title):
        raise ValueError("A valid window identity is required.")
    if (
        isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds) or timeout_seconds <= 0
    ):
        raise ValueError("Consent timeout must be positive and finite.")
    started = clock()
    if not math.isfinite(started):
        raise ValueError("Consent clock is invalid.")
    prompt = (
        f"Allow control of window '{window.title}' for run '{run_id}' only? "
        "The agent may use Up and Down to change lanes and Space to jump. "
        "Space also starts a scored run; the agent must never press Space on the result screen."
    )
    response = confirm(prompt, timeout_seconds)
    finished = clock()
    if not math.isfinite(finished) or finished < started:
        raise ValueError("Consent clock is invalid or moved backwards.")
    if finished - started >= timeout_seconds:
        return ConsentResult(None, "timed out")
    if response is False:
        return ConsentResult(None, "denied")
    if response is None:
        return ConsentResult(None, "dismissed")
    if response is not True:
        raise ValueError("Consent response must be an explicit yes, no or dismissal.")
    return ConsentResult(RunConsent(run_id, window, finished), "confirmed")


def request_and_record_run_consent(
    connection: sqlite3.Connection,
    run_id: str,
    window: WindowIdentity,
    *,
    confirm: Callable[[str, float], bool | None],
    timeout_seconds: float,
    clock: Callable[[], float] = time.monotonic,
    wall_clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> ConsentResult:
    """Return an in-memory grant only after its confirmation has been saved."""
    result = request_run_consent(
        run_id, window, confirm=confirm, timeout_seconds=timeout_seconds, clock=clock
    )
    if result.grant is None:
        return result
    saved = False
    try:
        confirmed_at = wall_clock()
        if not isinstance(confirmed_at, datetime) or confirmed_at.utcoffset() is None:
            raise ValueError("Confirmation clock must return a timezone-aware datetime.")
        confirmation_id = str(uuid4())
        save_control_confirmation(connection, ControlConfirmation(
            confirmation_id=confirmation_id,
            run_id=run_id,
            confirmed_at=confirmed_at.isoformat(),
            window_title=window.title,
            window_handle=window.handle,
            process_id=window.process_id,
            executable_path=window.executable_path,
        ))
        result.grant._confirmation_id = confirmation_id
        saved = True
        return ConsentResult(result.grant, result.reason, confirmation_id)
    finally:
        if not saved:
            result.grant.release("safety_stop")


def release_recorded_run_consent(
    connection: sqlite3.Connection,
    result: ConsentResult,
    reason: str,
    *,
    wall_clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> None:
    """Revoke immediately, then record the release; failures never reactivate the grant."""
    grant = result.grant
    if grant is None or result.confirmation_id is None or grant._confirmation_id != result.confirmation_id:
        raise ValueError("A matching recorded consent grant is required.")
    if grant.release_if_active(reason) != reason:
        raise ValueError("Consent has already been released for a different reason.")
    released_at = wall_clock()
    if not isinstance(released_at, datetime) or released_at.utcoffset() is None:
        raise ValueError("Release clock must return a timezone-aware datetime.")
    release_control_confirmation(connection, result.confirmation_id, released_at.isoformat(), reason)
