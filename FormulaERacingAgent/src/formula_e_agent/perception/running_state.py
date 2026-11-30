from __future__ import annotations

import math
from dataclasses import replace

from formula_e_agent.perception.game_state import GameScreen
from formula_e_agent.perception.hud import HudObservation


class RunningStateTracker:
    """Recognise a running game only from positive evidence: the HUD run time advancing.

    The stall window is a conservative choice that has not been tested against the live game.
    """

    def __init__(self, *, stall_ns: int = 500_000_000) -> None:
        if type(stall_ns) is not int or stall_ns <= 0:
            raise ValueError("The stall window must be a positive integer number of nanoseconds.")
        self._stall_ns = stall_ns
        self._reset()

    def _reset(self) -> None:
        self._last_ns: int | None = None
        self._anchor: tuple[float, float | None] | None = None
        self._progress_ns: int | None = None

    def observe(self, hud: HudObservation, *, observed_at_ns: int) -> HudObservation:
        if (
            type(observed_at_ns) is not int
            or observed_at_ns < 0
            or (self._last_ns is not None and observed_at_ns <= self._last_ns)
        ):
            self._reset()
            return hud
        self._last_ns = observed_at_ns
        run_time = hud.run_time_seconds
        if (
            hud.screen is not GameScreen.UNKNOWN
            or hud.charge_percent is None
            or hud.velocity_kmh is None
            or not isinstance(run_time, float | int)
            or isinstance(run_time, bool)
            or not math.isfinite(run_time)
        ):
            self._reset()
            return hud
        distance = hud.distance_km
        if distance is not None and not math.isfinite(distance):
            distance = None
        if self._anchor is None:
            self._anchor = (run_time, distance)
        else:
            previous_time, previous_distance = self._anchor
            if run_time < previous_time or (
                distance is not None and previous_distance is not None and distance < previous_distance
            ):
                self._anchor = (run_time, distance)
                self._progress_ns = None
            else:
                self._anchor = (run_time, distance if distance is not None else previous_distance)
                if run_time > previous_time:
                    self._progress_ns = observed_at_ns
        if self._progress_ns is not None and observed_at_ns - self._progress_ns <= self._stall_ns:
            return replace(hud, screen=GameScreen.RUNNING)
        return hud
