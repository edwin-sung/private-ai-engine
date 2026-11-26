from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import Protocol

from formula_e_agent.perception.game_state import GameScreen


@dataclass(frozen=True)
class HudObservation:
    charge_percent: float | None = None
    power_kw: float | None = None
    velocity_kmh: float | None = None
    run_time_seconds: float | None = None
    screen: GameScreen = GameScreen.UNKNOWN
    visible_indicators: tuple[str, ...] | None = None
    distance_km: float | None = None
    route_length_km: float | None = None


class _Locator(Protocol):
    def inner_text(self, *, timeout: float | None = None) -> str: ...

    def is_visible(self) -> bool: ...

    def count(self) -> int: ...

    def nth(self, index: int) -> _Locator: ...


class _VisiblePage(Protocol):
    def locator(self, selector: str) -> _Locator: ...


_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_CHARGE = re.compile(
    rf"^CHARGE\s+({_NUMBER})\s*%\s*/\s*({_NUMBER})\s*KW$",
    re.IGNORECASE,
)
_CHARGE_LABEL = re.compile(r"^CHARGE\b", re.IGNORECASE)
_ROUTE_DISTANCE = re.compile(rf"^({_NUMBER})\s*km$", re.IGNORECASE)
_ROUTE_TOTAL = re.compile(rf"^OF\s+({_NUMBER})\s*km$", re.IGNORECASE)
_ROUTE_TOTAL_LABEL = re.compile(r"^OF\b", re.IGNORECASE)
_INDICATORS = (
    ".is-surge, .is-draft, .is-downhill, .is-integrity, "
    ".is-armed, .is-coast, .is-finish"
)


def _number(text: str, *, maximum: float | None = None) -> float | None:
    value = float(text.replace(",", ""))
    if not math.isfinite(value) or (maximum is not None and value > maximum):
        return None
    return value


def _consistent(values: list[float | None]) -> float | None:
    if not values or values[0] is None or any(value != values[0] for value in values):
        return None
    return values[0]


def _labelled_value(lines: list[str], label: str, unit: str) -> float | None:
    pattern = re.compile(rf"^({_NUMBER})\s*{re.escape(unit)}$", re.IGNORECASE)
    values: list[float | None] = []
    for index, line in enumerate(lines):
        if line.casefold() != label.casefold():
            continue
        match = pattern.fullmatch(lines[index + 1]) if index + 1 < len(lines) else None
        values.append(_number(match.group(1)) if match else None)
    return _consistent(values)


def _route_distances(lines: list[str]) -> tuple[float | None, float | None]:
    labels = {line.casefold() for line in lines}
    if not {"race", "velocity", "run time"}.issubset(labels) or not any(
        _CHARGE.fullmatch(line) for line in lines
    ):
        return None, None
    pairs: list[tuple[float, float]] = []
    for index, line in enumerate(lines):
        if not _ROUTE_TOTAL_LABEL.match(line):
            continue
        total_match = _ROUTE_TOTAL.fullmatch(line)
        distance_match = _ROUTE_DISTANCE.fullmatch(lines[index - 1]) if index else None
        if total_match is None or distance_match is None:
            return None, None
        total = _number(total_match.group(1))
        distance = _number(distance_match.group(1))
        if total is None or total <= 0 or distance is None:
            return None, None
        pairs.append((distance, total))
    if not pairs or any(pair != pairs[0] for pair in pairs):
        return None, None
    return pairs[0]


def parse_visible_hud(text: str) -> HudObservation:
    """Parse evidenced rendered HUD formats without inferring the running state."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    charge_values: list[float | None] = []
    power_values: list[float | None] = []
    for line in lines:
        if not _CHARGE_LABEL.match(line):
            continue
        match = _CHARGE.fullmatch(line)
        charge_values.append(_number(match.group(1), maximum=100) if match else None)
        power_values.append(_number(match.group(2)) if match else None)
    distance, route_length = _route_distances(lines)
    return HudObservation(
        charge_percent=_consistent(charge_values),
        power_kw=_consistent(power_values),
        velocity_kmh=_labelled_value(lines, "VELOCITY", "km/h"),
        run_time_seconds=_labelled_value(lines, "RUN TIME", "s"),
        distance_km=distance,
        route_length_km=route_length,
    )


def read_visible_hud(page: _VisiblePage) -> HudObservation:
    """Read rendered text and visible overlays; unknown states never imply running."""
    observation = parse_visible_hud(page.locator("body").inner_text(timeout=5_000))
    if page.locator("#fc-result").is_visible():
        screen = GameScreen.RESULT
    elif page.locator("#fc-finish").is_visible():
        screen = GameScreen.FINISH
    elif page.locator("#fc-pause").is_visible():
        screen = GameScreen.PAUSED
    else:
        screen = GameScreen.UNKNOWN

    indicators = page.locator(_INDICATORS)
    visible_indicators = tuple(
        text
        for index in range(indicators.count())
        if (item := indicators.nth(index)).is_visible()
        if (text := item.inner_text().strip())
    )
    return replace(observation, screen=screen, visible_indicators=visible_indicators)
