from __future__ import annotations

import ntpath
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from formula_e_agent.control.window_focus import (
    WindowIdentity,
    WindowProbe,
    is_valid_window_identity,
    verify_foreground_window,
)

DEFAULT_ALLOWED_EXECUTABLES = ("msedge.exe",)


class WindowCheckError(RuntimeError):
    pass


def pin_foreground_window(
    probe: WindowProbe,
    *,
    title_contains: str,
    allowed_executables: Sequence[str] = DEFAULT_ALLOWED_EXECUTABLES,
) -> WindowIdentity:
    """Record the foreground window as the expected identity, after naming what it must be.

    This only reads the window; it never activates or sends input to it. A refused window's title
    is not repeated, because it may belong to something unrelated to the game.
    """
    if not isinstance(title_contains, str) or not title_contains.strip():
        raise WindowCheckError("Say what the game window's title must contain.")
    try:
        handle = probe.foreground_window()
        if type(handle) is not int or handle <= 0:
            raise WindowCheckError("There is no foreground window to pin.")
        process_id = probe.window_process_id(handle)
        title = probe.window_title(handle)
        executable = probe.process_executable(process_id)
    except OSError as error:
        raise WindowCheckError(f"The foreground window could not be read: {error}") from error
    allowed = {name.casefold() for name in allowed_executables}
    if ntpath.basename(executable).casefold() not in allowed:
        raise WindowCheckError("The foreground window does not belong to an allowed browser.")
    if title_contains.strip().casefold() not in title.casefold():
        raise WindowCheckError("The foreground window's title does not contain the expected text.")
    identity = WindowIdentity(
        handle=handle, process_id=process_id, title=title, executable_path=executable
    )
    if not is_valid_window_identity(identity):
        raise WindowCheckError("The foreground window's identity is incomplete.")
    confirmation = verify_foreground_window(probe, identity)
    if not confirmation.verified:
        raise WindowCheckError(f"The pinned window could not be verified: {confirmation.reason}")
    return identity


@dataclass(frozen=True)
class WindowStabilityReport:
    samples: int
    verified: int
    failures: dict[str, int]

    @property
    def stable(self) -> bool:
        return self.verified == self.samples

    def to_dict(self) -> dict[str, object]:
        return {
            "samples": self.samples,
            "verified": self.verified,
            "stable": self.stable,
            "failures": dict(self.failures),
        }


def check_window_stability(
    probe: WindowProbe,
    expected: WindowIdentity,
    *,
    samples: int,
    interval_ns: int,
    sleep: Callable[[float], None] = time.sleep,
) -> WindowStabilityReport:
    """Verify the pinned window repeatedly so title, process or foreground drift shows up."""
    if type(samples) is not int or samples < 1:
        raise ValueError("At least one sample is required.")
    if type(interval_ns) is not int or interval_ns < 0:
        raise ValueError("The interval must be a non-negative integer number of nanoseconds.")
    verified = 0
    failures: dict[str, int] = {}
    for index in range(samples):
        result = verify_foreground_window(probe, expected)
        if result.verified:
            verified += 1
        else:
            failures[result.reason] = failures.get(result.reason, 0) + 1
        if index < samples - 1:
            sleep(interval_ns / 1_000_000_000)
    return WindowStabilityReport(samples=samples, verified=verified, failures=failures)
