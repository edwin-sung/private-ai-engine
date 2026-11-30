import base64

import cv2
import numpy as np
import pytest

from formula_e_agent.browser import live_checks
from formula_e_agent.capture.calibration import MARKER_BGR, CalibrationError
from formula_e_agent.perception.game_state import GameScreen
from formula_e_agent.perception.hud import HudObservation
from formula_e_agent.perception.running_state import RunningStateTracker


def _png(colour: tuple[int, int, int]) -> str:
    image = np.full((48, 64, 3), colour, dtype=np.uint8)
    return base64.b64encode(cv2.imencode(".png", image)[1].tobytes()).decode()


class FakeSession:
    def __init__(self, page, *, viewport=None):
        self.page = page
        self.handlers: dict[str, object] = {}
        self.sent: list[str] = []
        self.acked = 0
        self.detached = False
        self.viewport = {"clientWidth": 640, "clientHeight": 480} if viewport is None else viewport
        self._frame_id = 0

    def on(self, event, handler):
        self.handlers[event] = handler

    def remove_listener(self, event, handler):
        self.handlers.pop(event, None)

    def send(self, method, params=None):
        self.sent.append(method)
        if method == "Page.getLayoutMetrics":
            return {"cssVisualViewport": self.viewport}
        if method == "Page.screencastFrameAck":
            self.acked += 1
        return {}

    def detach(self):
        self.detached = True

    def emit_frame(self):
        handler = self.handlers.get("Page.screencastFrame")
        if handler is None:
            return
        self._frame_id += 1
        colour = MARKER_BGR if self.page.marker_visible_to_screen else (0, 0, 0)
        handler({
            "sessionId": self._frame_id,
            "data": _png(colour),
            "metadata": {"timestamp": 1.0 + self._frame_id},
        })


class FakePage:
    url = "https://game.agenticengineering.aveva.com/play"

    def __init__(self, *, ignores_overlay=False, viewport=None, fail_on_show=False):
        self.marker = False
        self.ignores_overlay = ignores_overlay
        self.fail_on_show = fail_on_show
        self.evaluated: list[str] = []
        self.waits: list[float] = []
        self.session = FakeSession(self, viewport=viewport)
        self.context = self

    @property
    def marker_visible_to_screen(self):
        return self.marker and not self.ignores_overlay

    def new_cdp_session(self, page):
        return self.session

    def evaluate(self, script):
        self.evaluated.append(script)
        if "createElement" in script:
            if self.fail_on_show:
                raise RuntimeError("page closed")
            self.marker = True
        else:
            self.marker = False

    def wait_for_timeout(self, ms):
        self.waits.append(ms)
        self.session.emit_frame()


def test_measurement_times_a_marker_through_the_screencast_and_cleans_up():
    page = FakePage()

    measurement, calibration = live_checks.measure_page_capture_latency(page, jitter_seed=1)

    assert measurement.timeouts == 0
    assert len(measurement.samples_ms) >= 30
    assert calibration.verified
    assert calibration.scope == "game.agenticengineering.aveva.com|640x480"
    assert not page.marker
    assert "Page.startScreencast" in page.session.sent
    assert page.session.sent[-1] == "Page.stopScreencast"
    assert page.session.acked >= len(measurement.samples_ms)
    assert page.session.detached
    assert page.session.handlers == {}


def test_a_page_that_never_shows_the_marker_gives_an_unverified_calibration():
    page = FakePage(ignores_overlay=True)

    measurement, calibration = live_checks.measure_page_capture_latency(
        page, rounds=40, timeout_ms=20
    )

    assert measurement.timeouts == 1
    assert not calibration.verified
    assert not page.marker
    assert page.session.detached


def test_cleanup_runs_when_the_page_fails_during_measurement():
    page = FakePage(fail_on_show=True)

    with pytest.raises(RuntimeError, match="page closed"):
        live_checks.measure_page_capture_latency(page)

    assert not page.marker
    assert "createElement" not in page.evaluated[-1]
    assert page.session.sent[-1] == "Page.stopScreencast"
    assert page.session.detached


@pytest.mark.parametrize(
    "viewport",
    [
        {},
        {"clientWidth": 0, "clientHeight": 480},
        {"clientWidth": True, "clientHeight": 480},
        {"clientWidth": float("nan"), "clientHeight": 480},
        {"clientWidth": "640", "clientHeight": 480},
    ],
)
def test_an_unusable_viewport_stops_before_any_screencast_starts(viewport):
    page = FakePage(viewport=viewport)

    with pytest.raises(CalibrationError):
        live_checks.measure_page_capture_latency(page)

    assert "Page.startScreencast" not in page.session.sent
    assert page.evaluated == []
    assert page.session.detached


def test_running_state_sampler_waits_through_the_page_in_milliseconds():
    page = FakePage()
    reading = iter(
        HudObservation(
            charge_percent=90.0, power_kw=10.0, velocity_kmh=50.0,
            run_time_seconds=index * 0.1, distance_km=0.1, route_length_km=5.0,
            visible_indicators=(),
        )
        for index in range(1, 10_000)
    )

    samples = live_checks.sample_page_running_state(
        page, RunningStateTracker(), duration_ns=30_000_000, interval_ns=5_000_000,
        read_hud=lambda _page: next(reading),
    )

    assert len(samples) >= 2
    assert samples[0].screen is not GameScreen.RUNNING
    assert len(page.waits) == len(samples) - 1
    assert all(wait == pytest.approx(5.0) for wait in page.waits)
