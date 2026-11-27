from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import Literal, Protocol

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


@dataclass(frozen=True)
class ResultTelemetry:
    energy_drawn_kj: float | None = None
    energy_regenerated_kj: float | None = None
    strips_taken: int | None = None
    strips_seen: int | None = None
    best_chain: int | None = None
    hits_taken: int | None = None
    regen_percent: float | None = None
    running_time_seconds: float | None = None
    execution_percent: float | None = None


@dataclass(frozen=True)
class ResultObservation:
    verification: Literal["verified", "pending", "unknown"]
    telemetry: ResultTelemetry
    observed_end_reason: Literal["charge_empty", "ended_after_hit"] | None = None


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
_COUNT = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
_TELEMETRY_LABEL = re.compile(
    r"Surge strips|Best chain|Hits taken|Regen(?!erated)|Running time|Execution",
    re.IGNORECASE,
)
_PACK_LABEL = re.compile(r"\bThe pack drew\b", re.IGNORECASE)
_PACK_VALUES = re.compile(
    rf"The pack drew\s+({_NUMBER})\s*kJ\s+and\s+regenerated\s+({_NUMBER})\s*kJ\.",
    re.IGNORECASE,
)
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


def _result_verification(text: str) -> Literal["verified", "pending", "unknown"]:
    normalized = text.strip().casefold()
    verified = "run verified and saved."
    pending = "verifying..."
    if normalized.startswith(verified) and normalized.count(verified) == 1 and pending not in normalized:
        return "verified"
    if normalized.startswith(pending) and normalized.count(pending) == 1 and verified not in normalized:
        return "pending"
    return "unknown"


def _observed_end_reason(
    text: str, verification: Literal["verified", "pending", "unknown"]
) -> Literal["charge_empty", "ended_after_hit"] | None:
    if verification == "unknown":
        return None
    prefix = (
        "run verified and saved."
        if verification == "verified"
        else "verifying... your previous leaderboard result stays unchanged until acceptance."
    )
    normalized = " ".join(text.casefold().split())
    wrecked_headings = ("wrecked at sea, calais to dover", "wrecked in calais")
    heading = "battery empty in calais"
    detail = "battery empty (0%). the car rolled to a halt."
    remainder = normalized[len(prefix):].lstrip() if normalized.startswith(prefix) else ""
    if (
        normalized.count("battery empty") == 2
        and not any(wrecked in normalized for wrecked in wrecked_headings)
        and remainder.startswith(heading)
        and remainder[len(heading):].lstrip().startswith(detail)
    ):
        return "charge_empty"
    if "battery empty" not in normalized and sum(
        normalized.count(wrecked) for wrecked in wrecked_headings
    ) == 1:
        for heading, detail in (
            (wrecked_headings[0], "collision with floating cargo used your last hit. 0% charge remained."),
            (wrecked_headings[1], "collision with traffic cone used your last hit. 0% charge remained."),
        ):
            if (
                normalized.count(detail) == 1
                and remainder.startswith(heading)
                and remainder[len(heading):].lstrip().startswith(detail)
            ):
                return "ended_after_hit"
    return None


def _integer(text: str) -> int | None:
    try:
        return int(text.replace(",", ""))
    except ValueError:
        return None


def _result_telemetry(text: str) -> ResultTelemetry:
    sections = list(re.finditer(r"Run telemetry", text, re.IGNORECASE))
    if len(sections) != 1:
        return ResultTelemetry()
    section = text[sections[0].end():]
    labels = list(_TELEMETRY_LABEL.finditer(section))
    segments: dict[str, list[str]] = {}
    for index, label in enumerate(labels):
        end = labels[index + 1].start() if index + 1 < len(labels) else len(section)
        segments.setdefault(label.group().casefold(), []).append(section[label.end():end].strip())

    def value(label: str, pattern: str) -> re.Match[str] | None:
        candidates = segments.get(label, [])
        if len(candidates) != 1:
            return None
        return re.fullmatch(pattern, candidates[0], re.IGNORECASE)

    packs = list(_PACK_LABEL.finditer(section))
    pack = _PACK_VALUES.match(section, packs[0].start()) if len(packs) == 1 else None
    drawn = _number(pack.group(1)) if pack else None
    regenerated = _number(pack.group(2)) if pack else None
    strips = value("surge strips", rf"({_COUNT})\s*/\s*({_COUNT})")
    taken = _integer(strips.group(1)) if strips else None
    seen = _integer(strips.group(2)) if strips else None
    if taken is None or seen is None or taken > seen:
        taken = seen = None
    chain = value("best chain", rf"({_COUNT})")
    hits = value("hits taken", rf"({_COUNT})")
    regen = value("regen", rf"({_NUMBER})\s*%")
    running_time = value("running time", rf"({_NUMBER})\s*s")
    execution = value("execution", rf"({_NUMBER})\s*%(?:\s*or\s+press\s+space\s+to\s+retry)?")
    return ResultTelemetry(
        energy_drawn_kj=drawn,
        energy_regenerated_kj=regenerated,
        strips_taken=taken,
        strips_seen=seen,
        best_chain=_integer(chain.group(1)) if chain else None,
        hits_taken=_integer(hits.group(1)) if hits else None,
        regen_percent=_number(regen.group(1)) if regen else None,
        running_time_seconds=_number(running_time.group(1)) if running_time else None,
        execution_percent=_number(execution.group(1)) if execution else None,
    )


def parse_visible_result(text: str) -> ResultObservation:
    """Parse evidenced result-overlay text without inferring unavailable values."""
    verification = _result_verification(text)
    return ResultObservation(
        verification, _result_telemetry(text), _observed_end_reason(text, verification)
    )


def read_visible_result(page: _VisiblePage) -> ResultObservation | None:
    """Read the result only when its overlay is visible."""
    result = page.locator("#fc-result")
    if not result.is_visible():
        return None
    return parse_visible_result(result.inner_text(timeout=5_000))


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
    visible_texts = tuple(
        item.inner_text().strip()
        for index in range(indicators.count())
        if (item := indicators.nth(index)).is_visible()
    )
    visible_indicators = visible_texts if all(visible_texts) else None
    return replace(observation, screen=screen, visible_indicators=visible_indicators)
