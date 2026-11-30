"""Supervised live-readiness checks; each only observes and none sends game input."""
from __future__ import annotations

import json
import ntpath
import sys
import time
from dataclasses import asdict
from pathlib import Path

from playwright.sync_api import sync_playwright

from formula_e_agent.browser.live_checks import (
    measure_page_capture_latency,
    sample_page_running_state,
)
from formula_e_agent.browser.session import attach_to_game
from formula_e_agent.capture.calibration import CalibrationError
from formula_e_agent.control.window_check import (
    WindowCheckError,
    check_window_stability,
    pin_foreground_window,
)
from formula_e_agent.control.window_focus import WindowsWindowProbe
from formula_e_agent.perception.running_check import (
    replay_running_samples,
    samples_to_records,
    summarise_running_samples,
    timeline_from_records,
)
from formula_e_agent.perception.running_state import RunningStateTracker

DEFAULT_STALL_MS = 500


def _fail(message: str, code: int = 2) -> int:
    print(f"formula-e-agent: {message}", file=sys.stderr)
    return code


def _in_range(name: str, value: float, low: float, high: float) -> str | None:
    if not low <= value <= high:
        return f"{name} must be between {low:g} and {high:g}."
    return None


def check_window(
    title_contains: str, samples: int, interval_ms: int, start_delay_seconds: float
) -> int:
    problem = (
        _in_range("--samples", samples, 1, 1000)
        or _in_range("--interval-ms", interval_ms, 0, 5000)
        or _in_range("--start-delay-seconds", start_delay_seconds, 0, 60)
    )
    if problem:
        return _fail(problem)
    try:
        probe = WindowsWindowProbe()
    except OSError as error:
        return _fail(f"cannot check the window: {error}")
    if start_delay_seconds:
        print(
            f"formula-e-agent: bring the game window to the foreground; pinning it in "
            f"{start_delay_seconds:g} s. Nothing is clicked or typed.",
            file=sys.stderr,
        )
        time.sleep(start_delay_seconds)
    try:
        identity = pin_foreground_window(probe, title_contains=title_contains)
        report = check_window_stability(
            probe, identity, samples=samples, interval_ns=interval_ms * 1_000_000
        )
    except (WindowCheckError, OSError, ValueError) as error:
        return _fail(f"window check failed: {error}", code=1)
    print(json.dumps({
        "pinned": {
            "process_id": identity.process_id,
            "executable": ntpath.basename(identity.executable_path),
            "title_contains": title_contains.strip(),
        },
        "stability": report.to_dict(),
        "stable": report.stable,
        "warning": (
            "Only the foreground window's process, visibility and title were read. This does not "
            "show that the page inside the window is the game, and it authorizes no input."
        ),
    }, indent=2, allow_nan=False))
    return 0 if report.stable else 1


def check_capture_latency(allow_page_overlay: bool, rounds: int, timeout_ms: int) -> int:
    if not allow_page_overlay:
        return _fail(
            "this check briefly covers the game page with a magenta marker that ignores the "
            "pointer, to time the screencast. Run it on a screen with no race in progress and "
            "add --allow-page-overlay to approve it."
        )
    problem = _in_range("--rounds", rounds, 2, 200) or _in_range("--timeout-ms", timeout_ms, 20, 2000)
    if problem:
        return _fail(problem)
    try:
        with sync_playwright() as playwright:
            with attach_to_game(playwright.chromium) as page:
                measurement, calibration = measure_page_capture_latency(
                    page, rounds=rounds, timeout_ms=timeout_ms
                )
    except (CalibrationError, ValueError) as error:
        return _fail(f"cannot measure capture latency: {error}", code=1)
    print(json.dumps({
        "measurement": measurement.summary(),
        "calibration": {
            key: value for key, value in asdict(calibration).items()
            if key not in {"calibrated_at_ns"}
        },
        "verified": calibration.verified,
        "warning": (
            "The figures measure the page changing to the screencast frame arriving, not "
            "monitor display lag. They belong to this process's clock, so a driving process "
            "must measure its own. A verified result does not authorize driving."
        ),
    }, indent=2, allow_nan=False))
    return 0 if calibration.verified else 1


def _expectation_problem(summary: dict[str, object]) -> bool:
    return summary["expectation_met"] is False or summary["invariant_violations"] != 0


def check_running_state(
    duration_seconds: float, interval_ms: int, stall_ms: int, expect: str | None, output: Path | None
) -> int:
    problem = (
        _in_range("--duration-seconds", duration_seconds, 1, 300)
        or _in_range("--interval-ms", interval_ms, 10, 1000)
        or _in_range("--stall-ms", stall_ms, 50, 5000)
    )
    if problem:
        return _fail(problem)
    if output is not None and output.exists():
        return _fail(f"{output} already exists; choose a new file.")
    tracker = RunningStateTracker(stall_ns=stall_ms * 1_000_000)
    with sync_playwright() as playwright:
        with attach_to_game(playwright.chromium) as page:
            samples = sample_page_running_state(
                page, tracker,
                duration_ns=round(duration_seconds * 1_000_000_000),
                interval_ns=interval_ms * 1_000_000,
            )
    recorded_to = None
    if output is not None:
        try:
            with output.open("x", encoding="utf-8") as handle:
                json.dump(samples_to_records(samples), handle, allow_nan=False)
        except OSError as error:
            return _fail(f"cannot record the samples: {error}")
        recorded_to = str(output)
    summary = summarise_running_samples(samples, stall_ns=stall_ms * 1_000_000, expectation=expect)
    print(json.dumps({
        "summary": summary,
        "recorded_to": recorded_to,
        "warning": (
            "This describes how the tracker classified the visible HUD while you ran or stopped "
            "the game yourself. It does not start a race and authorizes no input."
        ),
    }, indent=2, allow_nan=False))
    return 1 if _expectation_problem(summary) else 0


def replay_running_state(path: Path, stall_ms: int, expect: str | None) -> int:
    problem = _in_range("--stall-ms", stall_ms, 50, 5000)
    if problem:
        return _fail(problem)
    try:
        timeline = timeline_from_records(json.loads(path.read_text(encoding="utf-8")))
        tracker = RunningStateTracker(stall_ns=stall_ms * 1_000_000)
        summary = summarise_running_samples(
            replay_running_samples(timeline, tracker),
            stall_ns=stall_ms * 1_000_000, expectation=expect,
        )
    except (OSError, ValueError) as error:
        return _fail(f"cannot replay running state: {error}")
    print(json.dumps({
        "summary": summary,
        "warning": (
            "A replay re-judges a recording with another stall window. It says nothing about the "
            "live game beyond what was recorded."
        ),
    }, indent=2, allow_nan=False))
    return 1 if _expectation_problem(summary) else 0
