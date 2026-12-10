"""Per-run telemetry: what the agent saw and did each step, for offline review and calibration."""

from __future__ import annotations

import json
import time
from bisect import bisect_right
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

import numpy as np

import config
from strategy import LaneView
from vision_utils import HudState

STATIC_RESOURCES = {"image", "stylesheet", "font", "media", "script", "manifest", "texttrack"}
CONTROL_KEYS = frozenset(config.KEY_BINDINGS.values())


class RunRecorder:
    """Records one run at a time and saves it as `<stamp>.npz` (arrays) plus `<stamp>.json` (HUD, requests).

    Network requests are kept as resource type, method, host and path only: no query strings, headers or
    bodies, so tokens are never written to disk. They show when the game contacts its server during a run.
    """

    def __init__(self, directory: Path = config.TELEMETRY_DIR) -> None:
        self.directory = Path(directory)
        self._started_at: float | None = None
        self._reset_buffers()

    def _reset_buffers(self) -> None:
        self._times: list[float] = []
        self._actions: list[int] = []
        self._captures: list[np.ndarray] = []
        self._features: list[np.ndarray] = []
        self._lanes: list[int] = []
        self._scroll: list[float] = []
        self._dividers: list[tuple[float, float]] = []
        self._hud: list[dict] = []
        self._requests: list[dict] = []
        self._events: list[dict] = []
        self._input_commands: list[tuple[str, float, float, bool]] = []
        self._inputs: dict[str, Any] | None = None

    @property
    def active(self) -> bool:
        return self._started_at is not None

    def start(self) -> None:
        self._reset_buffers()
        self._started_at = time.perf_counter()
        self._stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    def elapsed(self) -> float:
        return 0.0 if self._started_at is None else time.perf_counter() - self._started_at

    def event(self, name: str) -> None:
        if self.active:
            self._events.append({"t": round(self.elapsed(), 3), "event": name})

    def input_command(self, key: str, start_s: float, end_s: float, completed: bool = True) -> None:
        """The recorder-clock interval of an automated key command, not proof of an event's origin."""
        if key not in CONTROL_KEYS:
            raise ValueError("Unsupported game control key.")
        if self.active:
            self._input_commands.append((key, start_s, end_s, completed))

    def record_inputs(self, raw: Mapping[str, Any], offset_s: float, round_trip_s: float) -> None:
        """Align page control events to captures; overlapping automated commands remain ambiguous."""
        events = []
        for event in raw["events"]:
            key, kind = event["key"], event["type"]
            if key not in CONTROL_KEYS or kind not in ("keydown", "keyup"):
                raise ValueError("Unsupported game control event.")
            when = event["t_ms"] / 1000.0 + offset_s
            if when < 0:
                continue
            overlaps = any(
                key == command and start - round_trip_s / 2 <= when <= end + round_trip_s / 2
                for command, start, end, _completed in self._input_commands
            )
            after = bisect_right(self._times, when)
            events.append(
                {
                    "t": round(when, 6),
                    "key": key,
                    "type": kind,
                    "repeat": bool(event["repeat"]),
                    "source": "automation-window" if overlaps else "manual-candidate",
                    "before_look": after - 1 if after else None,
                    "after_look": after if after < len(self._times) else None,
                }
            )
        self._inputs = {
            "status": "truncated" if raw["dropped"] else "recorded",
            "clock_offset_s": round(offset_s, 6),
            "clock_round_trip_s": round(round_trip_s, 6),
            "dropped": raw["dropped"],
            "commands": [
                {"key": key, "start": round(start, 6), "end": round(end, 6), "completed": completed}
                for key, start, end, completed in self._input_commands
            ],
            "events": events,
        }

    def inputs_unavailable(self, reason: str) -> None:
        self._inputs = {"status": "unavailable", "reason": reason}

    def note_request(self, resource_type: str, method: str, url: str) -> None:
        if not self.active or resource_type in STATIC_RESOURCES:
            return
        parts = urlsplit(url)
        self._requests.append(
            {
                "t": round(self.elapsed(), 3),
                "type": resource_type,
                "method": method,
                "host": parts.hostname or "",
                "path": parts.path,
            }
        )

    def record(
        self,
        action: int,
        state: HudState,
        view: LaneView,
        capture: tuple[np.ndarray, float] | None,
    ) -> None:
        if not self.active:
            return
        self._times.append(self.elapsed())
        self._actions.append(int(action))
        if capture is not None:
            rgba = capture[0]
        else:
            width, height = config.LANE_CAPTURE_SIZE
            rgba = np.zeros((height, width, 4), dtype=np.uint8)
        self._captures.append(rgba)
        self._features.append(view.features())
        self._lanes.append(-1 if view.player_lane is None else view.player_lane)
        self._scroll.append(float("nan") if view.scroll_px_s is None else view.scroll_px_s)
        self._dividers.append(view.dividers or (float("nan"), float("nan")))
        self._hud.append(asdict(state))

    def save(self, reason: str, canvas_height: float | None = None, page: dict | None = None) -> Path | None:
        """Write the run; `page` is the browser's own timing entries (--page-diagnostics), kept under "page"."""
        if not self.active:
            return None
        self._started_at = None
        if not self._times:
            return None
        self.directory.mkdir(parents=True, exist_ok=True)
        base = self.directory / self._stamp
        np.savez_compressed(
            base.with_suffix(".npz"),
            t=np.asarray(self._times, dtype=np.float64),
            action=np.asarray(self._actions, dtype=np.int8),
            capture=np.stack(self._captures),
            features=np.stack(self._features),
            player_lane=np.asarray(self._lanes, dtype=np.int8),
            scroll_px_s=np.asarray(self._scroll, dtype=np.float32),
            dividers=np.asarray(self._dividers, dtype=np.float32),
        )
        meta = {
            "reason": reason,
            "canvas_height": canvas_height,
            # Canvas-width fractions the lane capture covers: (0.24, 1.0) compact, about (0.18, 1.0) in larger view.
            "lane_capture_x": list(config.LANE_CAPTURE_X),
            "hud": self._hud,
            "requests": self._requests,
            "events": self._events,
        }
        if page is not None:
            meta["page"] = page
        if self._inputs is not None:
            meta["inputs"] = self._inputs
        base.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        return base.with_suffix(".npz")
