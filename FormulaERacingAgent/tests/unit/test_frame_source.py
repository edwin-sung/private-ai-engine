import base64
import math

import cv2
import numpy as np
import pytest
from playwright.sync_api import Error as PlaywrightError

from formula_e_agent.capture.frame_source import (
    FrameUnavailableError,
    LatestFrameBuffer,
    ScreencastSource,
    TrackRect,
    ViewportSize,
    crop_track,
)


def test_buffer_returns_only_newest_frame_once():
    buffer = LatestFrameBuffer()
    first = np.full((2, 2, 3), 1, dtype=np.uint8)
    second = np.full((2, 2, 3), 2, dtype=np.uint8)

    buffer.offer(first, captured_at_ns=1_000_000_000)
    buffer.offer(second, captured_at_ns=1_010_000_000)
    second[:] = 9
    snapshot = buffer.take_latest(now_ns=1_050_000_000)

    assert snapshot is not None
    assert np.all(snapshot.image == 2)
    assert snapshot.age_ms == pytest.approx(40)
    assert buffer.take_latest(now_ns=1_060_000_000) is None


def test_buffer_rejects_out_of_order_frames_even_after_consumption():
    buffer = LatestFrameBuffer()
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    assert buffer.offer(image, captured_at_ns=10_000_000_000)
    assert buffer.take_latest(now_ns=10_010_000_000) is not None
    assert not buffer.offer(image, captured_at_ns=9_900_000_000)
    assert buffer.take_latest(now_ns=10_020_000_000) is None


def test_frame_at_exactly_100_milliseconds_is_stale():
    buffer = LatestFrameBuffer()
    buffer.offer(np.zeros((2, 2, 3), dtype=np.uint8), captured_at_ns=10_000_000_000)

    with pytest.raises(FrameUnavailableError):
        buffer.take_latest(now_ns=10_100_000_000)


def test_frame_just_under_100_milliseconds_is_fresh():
    buffer = LatestFrameBuffer()
    buffer.offer(np.zeros((2, 2, 3), dtype=np.uint8), captured_at_ns=10_000_000_000)

    snapshot = buffer.take_latest(now_ns=10_099_999_999)

    assert snapshot is not None
    assert snapshot.age_ms == pytest.approx(99.999999)


@pytest.mark.parametrize("now_ns", [1_100_000_000, 1_200_000_000, 900_000_000, None])
def test_buffer_rejects_stale_or_invalid_frame_age(now_ns):
    buffer = LatestFrameBuffer()
    buffer.offer(np.zeros((2, 2, 3), dtype=np.uint8), captured_at_ns=1_000_000_000)

    with pytest.raises(FrameUnavailableError):
        buffer.take_latest(now_ns=now_ns)
    assert buffer.take_latest(now_ns=1_010_000_000) is None


@pytest.mark.parametrize("captured_at_ns", [math.nan, math.inf, -1, True])
def test_buffer_rejects_invalid_capture_time(captured_at_ns):
    buffer = LatestFrameBuffer()

    with pytest.raises(ValueError):
        buffer.offer(np.zeros((2, 2, 3), dtype=np.uint8), captured_at_ns=captured_at_ns)


def test_crop_maps_viewport_coordinates_to_scaled_frame():
    image = np.arange(60 * 100, dtype=np.uint16).reshape(60, 100)

    crop = crop_track(
        image,
        viewport=ViewportSize(width=200, height=120),
        track=TrackRect(x=20, y=10, width=100, height=60),
    )

    np.testing.assert_array_equal(crop, image[5:35, 10:60])


@pytest.mark.parametrize(
    "track",
    [
        TrackRect(x=-1, y=0, width=50, height=50),
        TrackRect(x=190, y=0, width=20, height=50),
        TrackRect(x=0, y=0, width=0, height=50),
        TrackRect(x=0, y=math.nan, width=50, height=50),
    ],
)
def test_crop_rejects_clipped_or_invalid_track_rectangles(track):
    with pytest.raises(ValueError):
        crop_track(
            np.zeros((60, 100, 3), dtype=np.uint8),
            viewport=ViewportSize(width=200, height=120),
            track=track,
        )


def test_crop_encloses_fractional_canvas_coordinates():
    image = np.arange(60 * 100, dtype=np.uint16).reshape(60, 100)

    crop = crop_track(
        image,
        viewport=ViewportSize(width=200, height=120),
        track=TrackRect(x=1, y=1, width=3, height=3),
    )

    np.testing.assert_array_equal(crop, image[0:2, 0:2])


class FakeCDPSession:
    def __init__(self):
        self.handlers = {}
        self.calls = []
        self.ack_error = False
        self.start_error = False

    def on(self, name, handler):
        self.handlers[name] = handler

    def remove_listener(self, name, handler):
        assert self.handlers[name] == handler
        del self.handlers[name]

    def send(self, name, params=None):
        self.calls.append((name, params))
        if self.start_error and name == "Page.startScreencast":
            raise PlaywrightError("start failed")
        if self.ack_error and name == "Page.screencastFrameAck":
            raise PlaywrightError("connection lost")
        return {}

    def emit(self, name, value):
        self.handlers[name](value)


def frame_event(value, session_id=1, timestamp=100.0, *, width=10, height=6):
    image = np.full((height, width, 3), value, dtype=np.uint8)
    encoded, buffer = cv2.imencode(".png", image)
    assert encoded
    return {
        "data": base64.b64encode(buffer.tobytes()).decode("ascii"),
        "sessionId": session_id,
        "metadata": {"timestamp": timestamp},
    }


@pytest.fixture
def screencast(monkeypatch):
    monkeypatch.setattr("formula_e_agent.capture.frame_source.time.monotonic_ns", lambda: 20_000_000_000)
    session = FakeCDPSession()
    source = ScreencastSource(
        session,
        viewport=ViewportSize(width=20, height=12),
        track=TrackRect(x=2, y=2, width=8, height=6),
    )
    source.start()
    yield source, session
    source.stop()


def test_screencast_acknowledges_frames_and_returns_latest_scaled_crop(screencast):
    source, session = screencast
    session.emit("Page.screencastFrame", frame_event(10, session_id=1, timestamp=99.99))
    session.emit("Page.screencastFrame", frame_event(20, session_id=2, timestamp=100.0))

    snapshot = source.take_latest()

    assert snapshot is not None
    assert snapshot.image.shape == (3, 4, 3)
    assert np.all(snapshot.image == 20)
    assert snapshot.received_at_ns == 20_000_000_000
    assert snapshot.swap_timestamp == 100.0
    assert not hasattr(snapshot, "age_ms")
    assert [params for method, params in session.calls if method.endswith("FrameAck")] == [
        {"sessionId": 1},
        {"sessionId": 2},
    ]
    assert source.take_latest() is None


@pytest.mark.parametrize(
    "event",
    [
        {"data": "invalid base64!", "sessionId": 7, "metadata": {"timestamp": 100.0}},
        {"data": "", "sessionId": 7, "metadata": {}},
        {"data": "", "sessionId": 7, "metadata": {"timestamp": "invalid"}},
    ],
)
def test_screencast_acknowledges_bad_frames_and_fails_closed(screencast, event):
    source, session = screencast
    session.emit("Page.screencastFrame", frame_event(10))
    session.emit("Page.screencastFrame", event)

    with pytest.raises(FrameUnavailableError):
        source.take_latest()
    assert ("Page.screencastFrameAck", {"sessionId": 7}) in session.calls


def test_screencast_reports_acknowledgement_failure(screencast):
    source, session = screencast
    session.ack_error = True
    session.emit("Page.screencastFrame", frame_event(10))

    with pytest.raises(FrameUnavailableError, match="acknowledg"):
        source.take_latest()


@pytest.mark.parametrize(("width", "height"), [(20, 6), (10, 12), (6, 10)])
def test_screencast_rejects_changed_frame_dimensions_and_acknowledges_frame(
    screencast, width, height
):
    source, session = screencast
    session.emit("Page.screencastFrame", frame_event(10))
    session.emit("Page.screencastFrame", frame_event(20, session_id=2, width=width, height=height))

    with pytest.raises(FrameUnavailableError, match="dimensions"):
        source.take_latest()
    assert ("Page.screencastFrameAck", {"sessionId": 2}) in session.calls
    session.emit("Page.screencastFrame", frame_event(30, session_id=3))
    with pytest.raises(FrameUnavailableError, match="dimensions"):
        source.take_latest()
    assert ("Page.screencastFrameAck", {"sessionId": 3}) in session.calls


def test_screencast_rejects_changed_dimensions_after_restart():
    session = FakeCDPSession()
    source = ScreencastSource(
        session,
        viewport=ViewportSize(width=20, height=12),
        track=TrackRect(x=2, y=2, width=8, height=6),
    )
    source.start()
    session.emit("Page.screencastFrame", frame_event(10))
    source.stop()
    source.start()
    session.emit("Page.screencastFrame", frame_event(20, width=20, height=12))

    with pytest.raises(FrameUnavailableError, match="dimensions"):
        source.take_latest()
    source.stop()


def test_screencast_does_not_claim_future_or_missing_swap_time_is_fresh(screencast):
    source, session = screencast
    session.emit("Page.screencastFrame", frame_event(10, timestamp=100.1))
    future = source.take_latest()

    assert future is not None
    assert future.swap_timestamp == 100.1
    assert not hasattr(future, "age_ms")

    event = frame_event(20)
    event["metadata"] = {}
    session.emit("Page.screencastFrame", event)
    missing = source.take_latest()
    assert missing is not None
    assert missing.swap_timestamp is None


def test_screencast_stop_unregisters_listeners_and_stops_capture():
    session = FakeCDPSession()
    source = ScreencastSource(
        session,
        viewport=ViewportSize(width=20, height=12),
        track=TrackRect(x=2, y=2, width=8, height=6),
    )
    source.start()
    source.stop()

    assert ("Page.stopScreencast", None) in session.calls
    assert session.handlers == {}
    with pytest.raises(FrameUnavailableError, match="not running"):
        source.take_latest()


def test_screencast_restart_does_not_return_unread_frame_from_previous_stream():
    class FrameDuringStopSession(FakeCDPSession):
        def send(self, name, params=None):
            if name == "Page.stopScreencast":
                self.emit("Page.screencastFrame", frame_event(20))
            return super().send(name, params)

    session = FrameDuringStopSession()
    source = ScreencastSource(
        session,
        viewport=ViewportSize(width=20, height=12),
        track=TrackRect(x=2, y=2, width=8, height=6),
    )
    source.start()
    session.emit("Page.screencastFrame", frame_event(10))
    source.stop()
    source.start()

    assert source.take_latest() is None
    source.stop()


def test_screencast_disconnect_invalidates_unread_frames(screencast):
    source, session = screencast
    session.emit("Page.screencastFrame", frame_event(10))
    session.emit("close", session)

    with pytest.raises(FrameUnavailableError, match="closed"):
        source.take_latest()


def test_screencast_removes_listeners_when_start_fails():
    session = FakeCDPSession()
    session.start_error = True
    source = ScreencastSource(
        session,
        viewport=ViewportSize(width=20, height=12),
        track=TrackRect(x=2, y=2, width=8, height=6),
    )

    with pytest.raises(PlaywrightError, match="start failed"):
        source.start()
    assert session.handlers == {}
    with pytest.raises(FrameUnavailableError, match="not running"):
        source.take_latest()


def test_screencast_missing_frame_id_is_reported(screencast):
    source, session = screencast
    session.emit("Page.screencastFrame", {"data": "", "metadata": {"timestamp": 100.0}})

    with pytest.raises(FrameUnavailableError, match="session ID"):
        source.take_latest()
