from __future__ import annotations

import math
import random
from collections.abc import Callable
from urllib.parse import urlparse

from playwright.sync_api import CDPSession, Page

from formula_e_agent.clock import now_ns
from formula_e_agent.capture.calibration import (
    CalibrationError,
    LatencyMeasurement,
    PageOverlayStimulus,
    calibrate_from_measurement,
    measure_capture_latency,
)
from formula_e_agent.capture.frame_source import (
    ScreencastObservation,
    ScreencastSource,
    TrackRect,
    ViewportSize,
)
from formula_e_agent.capture.freshness import CaptureLatencyCalibration
from formula_e_agent.perception.hud import HudObservation, read_visible_hud
from formula_e_agent.perception.running_check import RunningSample, collect_running_samples
from formula_e_agent.perception.running_state import RunningStateTracker


def capture_scope(host: str, viewport: ViewportSize) -> str:
    """Name the stream a calibration applies to; a different host or size is a new calibration."""
    return f"{host}|{viewport.width:g}x{viewport.height:g}"


def _visual_viewport(session: CDPSession) -> ViewportSize:
    metrics = session.send("Page.getLayoutMetrics")
    visual = metrics.get("cssVisualViewport") if isinstance(metrics, dict) else None
    if not isinstance(visual, dict):
        raise CalibrationError("The browser did not report its visual viewport.")
    width, height = visual.get("clientWidth"), visual.get("clientHeight")
    if not all(
        isinstance(value, int | float) and not isinstance(value, bool)
        and math.isfinite(value) and value > 0
        for value in (width, height)
    ):
        raise CalibrationError("The browser reported an unusable viewport size.")
    return ViewportSize(width=float(width), height=float(height))


def measure_page_capture_latency(
    page: Page,
    *,
    rounds: int = 40,
    timeout_ms: int = 250,
    settle_ms: int = 300,
    valid_for_s: int = 120,
    jitter_seed: int | None = None,
) -> tuple[LatencyMeasurement, CaptureLatencyCalibration]:
    """Time a harness-made marker through the page's own screencast, then clean up.

    The marker is added to the page and removed again; nothing in the page is read. The
    calibration lives in this process's monotonic clock, so a driving loop must measure its own.
    """
    session = page.context.new_cdp_session(page)
    try:
        viewport = _visual_viewport(session)
        source = ScreencastSource(
            session, viewport=viewport, track=TrackRect(0, 0, viewport.width, viewport.height)
        )
        stimulus = PageOverlayStimulus(page.evaluate)
        jitter = random.Random(jitter_seed)

        def poll() -> ScreencastObservation | None:
            page.wait_for_timeout(1)
            return source.take_latest()

        def pause() -> None:
            page.wait_for_timeout(jitter.randint(40, 120))

        source.start()
        try:
            try:
                stimulus.show(False)
                page.wait_for_timeout(settle_ms)
                source.take_latest()
                measurement = measure_capture_latency(
                    stimulus, poll, rounds=rounds, timeout_ns=timeout_ms * 1_000_000,
                    between_rounds=pause,
                )
            finally:
                stimulus.show(False)
        finally:
            source.stop()
        calibration = calibrate_from_measurement(
            measurement,
            scope=capture_scope(urlparse(page.url).hostname or "unknown", viewport),
            calibrated_at_ns=now_ns(),
            valid_for_ns=valid_for_s * 1_000_000_000,
        )
        return measurement, calibration
    finally:
        session.detach()


def sample_page_running_state(
    page: Page,
    tracker: RunningStateTracker,
    *,
    duration_ns: int,
    interval_ns: int,
    read_hud: Callable[[Page], HudObservation] = read_visible_hud,
) -> list[RunningSample]:
    """Watch the game's visible HUD for a while; this reads text and visibility only."""
    return collect_running_samples(
        lambda: read_hud(page),
        tracker,
        duration_ns=duration_ns,
        interval_ns=interval_ns,
        sleep=lambda seconds: page.wait_for_timeout(seconds * 1000),
    )
