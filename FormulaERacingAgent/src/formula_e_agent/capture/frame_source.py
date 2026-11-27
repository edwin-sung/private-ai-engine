from __future__ import annotations

import base64
import binascii
import math
import time
from dataclasses import dataclass
from numbers import Real
from threading import Lock
from typing import TypeGuard

import cv2
import numpy as np
from numpy.typing import NDArray
from playwright.sync_api import CDPSession, Error as PlaywrightError


class FrameUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class ViewportSize:
    width: float
    height: float


@dataclass(frozen=True)
class TrackRect:
    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class FrameSnapshot:
    image: NDArray[np.generic]
    captured_at_ns: int
    age_ms: float


@dataclass(frozen=True)
class ScreencastObservation:
    """A received image, not evidence that the image is fresh enough for control."""

    image: NDArray[np.generic]
    received_at_ns: int
    swap_timestamp: float | None


def _finite_number(value: object) -> TypeGuard[Real]:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


class LatestFrameBuffer:
    def __init__(self) -> None:
        self._lock = Lock()
        self._latest: tuple[NDArray[np.generic], int] | None = None
        self._last_capture_ns: int | None = None

    def offer(self, image: NDArray[np.generic], *, captured_at_ns: int) -> bool:
        """Accept capture time in the same monotonic clock domain used by take_latest."""
        if type(captured_at_ns) is not int or captured_at_ns < 0:
            raise ValueError("Frame capture time must be a non-negative finite timestamp.")
        if not isinstance(image, np.ndarray) or image.ndim not in (2, 3) or image.size == 0:
            raise ValueError("Frame must be a non-empty image.")
        with self._lock:
            if self._last_capture_ns is not None and captured_at_ns <= self._last_capture_ns:
                return False
            self._latest = (image.copy(), captured_at_ns)
            self._last_capture_ns = captured_at_ns
        return True

    def take_latest(self, *, now_ns: int) -> FrameSnapshot | None:
        with self._lock:
            latest = self._latest
            self._latest = None
        if latest is None:
            return None
        image, captured_at_ns = latest
        if type(now_ns) is not int or now_ns < captured_at_ns:
            raise FrameUnavailableError("Frame age is unavailable or invalid.")
        age_ns = now_ns - captured_at_ns
        if age_ns >= 100_000_000:
            raise FrameUnavailableError("The latest frame is stale.")
        return FrameSnapshot(
            image=image, captured_at_ns=captured_at_ns, age_ms=age_ns / 1_000_000
        )


def crop_track(
    image: NDArray[np.generic],
    *,
    viewport: ViewportSize,
    track: TrackRect,
) -> NDArray[np.generic]:
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("Frame must be a non-empty image.")
    if (
        not all(_finite_number(value) for value in (viewport.width, viewport.height))
        or viewport.width <= 0
        or viewport.height <= 0
    ):
        raise ValueError("Viewport dimensions must be positive finite values.")
    if (
        not all(_finite_number(value) for value in (track.x, track.y, track.width, track.height))
        or track.x < 0
        or track.y < 0
        or track.width <= 0
        or track.height <= 0
        or track.x + track.width > viewport.width
        or track.y + track.height > viewport.height
    ):
        raise ValueError("The track rectangle must be fully visible within the viewport.")

    frame_height, frame_width = image.shape[:2]
    left = math.floor(track.x * frame_width / viewport.width)
    top = math.floor(track.y * frame_height / viewport.height)
    right = math.ceil((track.x + track.width) * frame_width / viewport.width)
    bottom = math.ceil((track.y + track.height) * frame_height / viewport.height)
    return image[top:bottom, left:right]


class ScreencastSource:
    """Provide observation-only CDP frames; callers must pump Playwright events."""

    def __init__(
        self,
        session: CDPSession,
        *,
        viewport: ViewportSize,
        track: TrackRect,
    ) -> None:
        crop_track(np.zeros((1, 1, 3), dtype=np.uint8), viewport=viewport, track=track)
        self._session = session
        self._viewport = viewport
        self._track = track
        self._latest: ScreencastObservation | None = None
        self._failure: FrameUnavailableError | None = None
        self._frame_dimensions: tuple[int, int] | None = None
        self._started = False

    def start(self) -> None:
        if self._started:
            raise RuntimeError("The screencast is already running.")
        if self._failure is not None:
            raise FrameUnavailableError("A failed screencast cannot be restarted.")
        self._session.on("Page.screencastFrame", self._on_frame)
        self._session.on("close", self._on_close)
        self._started = True
        try:
            self._session.send("Page.startScreencast", {"format": "png"})
        except PlaywrightError:
            self._started = False
            self._session.remove_listener("Page.screencastFrame", self._on_frame)
            self._session.remove_listener("close", self._on_close)
            raise

    def stop(self) -> None:
        if not self._started:
            return
        self._started = False
        self._latest = None
        try:
            self._session.send("Page.stopScreencast")
        finally:
            self._session.remove_listener("Page.screencastFrame", self._on_frame)
            self._session.remove_listener("close", self._on_close)

    def take_latest(self) -> ScreencastObservation | None:
        if not self._started:
            raise FrameUnavailableError("The screencast is not running.")
        if self._failure is not None:
            raise self._failure
        latest = self._latest
        self._latest = None
        return latest

    def _on_close(self, _session: CDPSession) -> None:
        if self._started:
            self._failure = FrameUnavailableError("The screencast session closed.")

    def _on_frame(self, event: dict[str, object]) -> None:
        if not isinstance(event, dict):
            self._failure = FrameUnavailableError("The screencast frame is invalid.")
            return
        session_id = event.get("sessionId")
        if type(session_id) is not int or session_id < 0:
            self._failure = FrameUnavailableError("The screencast frame has no valid session ID.")
            return
        try:
            if self._started and self._failure is None:
                self._accept_frame(event)
        except FrameUnavailableError as error:
            self._failure = error
        finally:
            try:
                self._session.send("Page.screencastFrameAck", {"sessionId": session_id})
            except PlaywrightError as error:
                self._failure = FrameUnavailableError(
                    f"Screencast frame acknowledgement failed: {error}"
                )

    def _accept_frame(self, event: dict[str, object]) -> None:
        metadata = event.get("metadata")
        if not isinstance(metadata, dict):
            raise FrameUnavailableError("The screencast frame has no metadata.")
        timestamp = metadata.get("timestamp")
        if timestamp is None:
            swap_timestamp = None
        elif _finite_number(timestamp) and timestamp > 0:
            swap_timestamp = float(timestamp)
        else:
            raise FrameUnavailableError("The screencast frame timestamp is invalid.")
        received_at_ns = time.monotonic_ns()

        data = event.get("data")
        if not isinstance(data, str):
            raise FrameUnavailableError("The screencast frame data is unavailable.")
        try:
            encoded = base64.b64decode(data, validate=True)
            if not encoded:
                raise FrameUnavailableError("The screencast frame data is empty.")
            image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        except (binascii.Error, ValueError, cv2.error) as error:
            raise FrameUnavailableError("The screencast frame could not be decoded.") from error
        if image is None:
            raise FrameUnavailableError("The screencast frame could not be decoded.")
        dimensions = image.shape[:2]
        if self._frame_dimensions is not None and dimensions != self._frame_dimensions:
            raise FrameUnavailableError("The screencast frame dimensions changed.")
        self._frame_dimensions = dimensions
        self._latest = ScreencastObservation(
            image=crop_track(image, viewport=self._viewport, track=self._track),
            received_at_ns=received_at_ns,
            swap_timestamp=swap_timestamp,
        )
