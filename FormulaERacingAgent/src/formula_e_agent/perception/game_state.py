from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import StrEnum
from typing import Literal, Protocol
from uuid import uuid4

from formula_e_agent.capture.frame_source import FrameUnavailableError


class GameScreen(StrEnum):
    UNKNOWN = "unknown"
    HOME = "home"
    GARAGE = "garage"
    RUNNING = "running"
    PAUSED = "paused"
    RESULT = "result"
    FINISH = "finish"
    AUTHENTICATION_REQUIRED = "authentication_required"


@dataclass(frozen=True)
class VisibleControl:
    label: str


@dataclass(frozen=True)
class RouteObservation:
    text: str


@dataclass(frozen=True)
class ComponentObservation:
    name: str
    visible_text: str


@dataclass(frozen=True)
class SetupObservation:
    category: str
    option: str


@dataclass(frozen=True)
class GameCatalogue:
    catalogue_id: str
    observed_at: str
    screens: tuple[str, ...]
    controls: tuple[str, ...]
    race_rules: tuple[str, ...]
    car_options: tuple[str, ...]
    game_version: str | None = None
    leaderboard_benchmarks: tuple[dict[str, object], ...] | None = None
    evidence_ref: str | None = None


@dataclass(frozen=True)
class GameObservation:
    screen: GameScreen
    title: str
    controls: tuple[VisibleControl, ...]
    route: tuple[RouteObservation, ...]
    components: tuple[ComponentObservation, ...]
    setup_options: tuple[SetupObservation, ...]
    catalogue: GameCatalogue


@dataclass(frozen=True)
class TrackDetection:
    kind: str
    lane: int
    left_x: float
    right_x: float


@dataclass(frozen=True)
class DetectionFrame:
    """Detections tied to a capture time supplied by the caller."""

    captured_at_ns: int
    width: int
    height: int
    detections: tuple[TrackDetection, ...]


@dataclass(frozen=True)
class MotionEstimate:
    detection: TrackDetection
    previous: TrackDetection | None
    horizontal_speed_px_s: float | None
    seconds_until_front_alignment: float | None
    association_status: Literal["matched", "unmatched", "ambiguous", "unknown"] = "unknown"


def _validate_detection_frame(frame: DetectionFrame) -> None:
    if type(frame.captured_at_ns) is not int or frame.captured_at_ns < 0:
        raise FrameUnavailableError("The capture timestamp is unavailable or invalid.")
    if (
        type(frame.width) is not int
        or type(frame.height) is not int
        or frame.width <= 0
        or frame.height <= 0
    ):
        raise ValueError("Frame dimensions must be positive integers.")
    for item in frame.detections:
        if (
            not isinstance(item.kind, str)
            or not item.kind.strip()
            or type(item.lane) is not int
            or item.lane not in (1, 2, 3)
            or isinstance(item.left_x, bool)
            or isinstance(item.right_x, bool)
            or not isinstance(item.left_x, (int, float))
            or not isinstance(item.right_x, (int, float))
            or not math.isfinite(item.left_x)
            or not math.isfinite(item.right_x)
            or not 0 <= item.left_x < item.right_x <= frame.width
        ):
            raise ValueError("Detection kind, lane or horizontal bounds are invalid.")


def associate_detections(
    previous: DetectionFrame,
    current: DetectionFrame,
    *,
    now_ns: int,
    player_front_x: float,
    max_displacement_px: float,
) -> tuple[MotionEstimate, ...]:
    """Estimate motion from unambiguous detections, not collision or control safety."""
    _validate_detection_frame(previous)
    _validate_detection_frame(current)
    if previous.width != current.width or previous.height != current.height:
        raise FrameUnavailableError("Frame geometry changed between observations.")
    if (
        type(now_ns) is not int
        or not previous.captured_at_ns < current.captured_at_ns <= now_ns
        or now_ns - previous.captured_at_ns >= 100_000_000
    ):
        raise FrameUnavailableError("Frame timestamps are stale, out of order or invalid.")
    if (
        isinstance(player_front_x, bool)
        or not isinstance(player_front_x, (int, float))
        or not math.isfinite(player_front_x)
        or not 0 <= player_front_x <= current.width
    ):
        raise ValueError("Player front position must be within the frame.")
    if (
        isinstance(max_displacement_px, bool)
        or not isinstance(max_displacement_px, (int, float))
        or not math.isfinite(max_displacement_px)
        or max_displacement_px <= 0
    ):
        raise ValueError("Maximum displacement must be positive and finite.")

    candidates = [
        [
            index
            for index, old in enumerate(previous.detections)
            if old.kind == new.kind
            and old.lane == new.lane
            and abs(old.left_x - new.left_x) <= max_displacement_px
        ]
        for new in current.detections
    ]
    previous_candidate_counts = [0] * len(previous.detections)
    for matches in candidates:
        for index in matches:
            previous_candidate_counts[index] += 1
    elapsed_s = (current.captured_at_ns - previous.captured_at_ns) / 1_000_000_000
    results: list[MotionEstimate] = []
    for new, matches in zip(current.detections, candidates):
        if not matches:
            results.append(MotionEstimate(new, None, None, None, "unmatched"))
            continue
        if len(matches) != 1 or previous_candidate_counts[matches[0]] != 1:
            results.append(MotionEstimate(new, None, None, None, "ambiguous"))
            continue
        old = previous.detections[matches[0]]
        speed = (new.left_x - old.left_x) / elapsed_s
        gap = new.left_x - player_front_x
        alignment = gap / -speed if gap > 0 and speed < 0 else None
        results.append(MotionEstimate(new, old, speed, alignment, "matched"))
    return tuple(results)


class _TextLocator(Protocol):
    def inner_text(self, *, timeout: float | None = None) -> str: ...


class _PageLocator(_TextLocator, Protocol):
    def count(self) -> int: ...

    def nth(self, index: int) -> _PageLocator: ...

    def is_visible(self) -> bool: ...


class _SelectedOption(_TextLocator, Protocol):
    def count(self) -> int: ...

    def get_attribute(self, name: str) -> str | None: ...


class _SelectLocator(Protocol):
    def is_visible(self) -> bool: ...

    def locator(self, selector: str) -> _SelectedOption: ...


class _VisiblePage(Protocol):
    def title(self) -> str: ...

    def locator(self, selector: str) -> _PageLocator: ...

    def get_by_label(self, label: str, *, exact: bool) -> _SelectLocator: ...


_SCREEN_LABELS = (
    "Quick start guide",
    "Race",
    "Garage",
    "Performance",
    "Setup",
    "Appearance",
    "Rewards",
    "Leaderboard",
    "Seasons",
    "Crew",
    "Device",
    "Catalog",
    "Help",
    "Run telemetry",
    "Results",
    "Finish",
)
_CONTROL_LABELS = (
    "Start your run",
    "Start",
    "Pause",
    "Resume",
    "Restart run",
)
_GUIDE_CONTROLS = {
    (
        "W or the Up arrow moves you up a lane, S or Down moves you down. "
        "On touch, use the lane buttons."
    ): "W or Up: lane up; S or Down: lane down",
    (
        "Space or the Jump button leaps over an obstacle or a car. "
        "Space also starts a run."
    ): "Space: jump or start a run",
}
_GUIDE_RULES = {
    (
        "Drive as far as you can from Milan to Cambridge. "
        "Your furthest run sets your leaderboard place."
    ): "Furthest run determines leaderboard place",
}
_GUIDE_MECHANICS = (
    (
        "surge strips",
        "Recharge stripsDrive over surge strips to recharge. Hit them in a row to build a chain that boosts each charge."
        "Surge stripOnly collected on the ground. Jumping over one counts as a miss and breaks the chain.",
        (
            "Consecutive surge strips build a chain that boosts charge",
            "Surge strips recharge on the ground; jumping over one breaks the chain",
        ),
    ),
    (
        "slipstream",
        "SlipstreamFollow a car in your lane to catch a tow and use less charge at speed. DRAFTING shows while it works."
        "SlipstreamGet your nose onto the blue strip behind the car. In the last car length behind it there is no tow.",
        (
            "A same-lane tow reduces charge use at speed while DRAFTING shows",
            "No tow is available in the last car length behind a car",
        ),
    ),
)
_OPTION_LABELS = (
    "Power delivery",
    "Balanced",
    "Endurance",
    "Attack",
    "Aerodynamics",
    "Low drag",
    "Tow",
    "Tyres and chassis",
    "Agile",
    "Durable",
    "Pace",
    "Range",
    "Regen",
    "Slipstream",
    "Resilience",
)
_SETUP_OPTIONS = {
    "Power delivery": ("Balanced", "Endurance", "Attack"),
    "Aerodynamics": ("Balanced", "Low drag", "Tow"),
    "Tyres and chassis": ("Balanced", "Agile", "Durable"),
}
_ROUTE_PATTERNS = (
    re.compile(
        r"^(Milan\s+to\s+Cambridge)\s*:?\s*"
        r"([\d,]+(?:\.\d+)?)\s*km$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(Calais|Dover|Cambridge)(\s+stop)?\s*:?\s*"
        r"([\d,]+(?:\.\d+)?)\s*km$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(Route length)\s*:?\s*([\d,]+(?:\.\d+)?)\s*km$",
        re.IGNORECASE,
    ),
)
_HUD_ROUTE_LENGTH = re.compile(
    r"^of\s+((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*km$",
    re.IGNORECASE,
)


def _matching_lines(text: str, labels: tuple[str, ...]) -> tuple[str, ...]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    matched = []
    for label in labels:
        if any(line.casefold() == label.casefold() for line in lines):
            matched.append(label)
    return tuple(matched)


def _route_fact(line: str) -> str | None:
    for pattern in _ROUTE_PATTERNS:
        match = pattern.fullmatch(line)
        if match is not None:
            label = match.group(1)
            if match.lastindex == 3 and match.group(2):
                label += match.group(2)
            distance = match.group(match.lastindex)
            return f"{label}: {distance} km"
    return None


def _hud_route_length(lines: list[str]) -> str | None:
    labels = {line.casefold() for line in lines}
    if not {"race", "velocity", "run time"}.issubset(labels):
        return None
    if not any(re.match(r"^charge\s+\d", line, re.IGNORECASE) for line in lines):
        return None
    distances = {
        match.group(1)
        for line in lines
        if (match := _HUD_ROUTE_LENGTH.fullmatch(line)) is not None
    }
    if len(distances) != 1:
        return None
    return f"Route length: {distances.pop()} km"


def catalogue_from_visible_text(
    text: str,
    *,
    observed_at: str | None = None,
) -> GameCatalogue:
    """Create a catalogue from rendered text, retaining only known game labels."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    screens = _matching_lines(text, _SCREEN_LABELS)
    controls = _matching_lines(text, _CONTROL_LABELS) + tuple(
        _GUIDE_CONTROLS[line] for line in _matching_lines(text, tuple(_GUIDE_CONTROLS))
    )
    race_rules = tuple(
        fact
        for line in lines
        if (fact := _route_fact(line)) is not None
    ) + tuple(
        _GUIDE_RULES[line] for line in _matching_lines(text, tuple(_GUIDE_RULES))
    )
    hud_length = _hud_route_length(lines)
    if hud_length is not None:
        race_rules += (hud_length,)
    car_options = _matching_lines(text, _OPTION_LABELS)

    return GameCatalogue(
        catalogue_id=uuid4().hex,
        observed_at=observed_at or datetime.now(timezone.utc).isoformat(),
        screens=screens,
        controls=controls,
        race_rules=race_rules,
        car_options=car_options,
    )


def combine_catalogues(previous: GameCatalogue, current: GameCatalogue) -> GameCatalogue:
    return replace(
        current,
        screens=tuple(dict.fromkeys((*previous.screens, *current.screens))),
        controls=tuple(dict.fromkeys((*previous.controls, *current.controls))),
        race_rules=tuple(dict.fromkeys((*previous.race_rules, *current.race_rules))),
        car_options=tuple(dict.fromkeys((*previous.car_options, *current.car_options))),
        game_version=current.game_version or previous.game_version,
        leaderboard_benchmarks=(
            current.leaderboard_benchmarks
            if current.leaderboard_benchmarks is not None
            else previous.leaderboard_benchmarks
        ),
    )


def detect_screen(text: str) -> GameScreen:
    normalized = text.casefold()
    if "run verified and saved" in normalized or "run telemetry" in normalized:
        return GameScreen.RESULT
    if "finish" in normalized and "cambridge" in normalized:
        return GameScreen.FINISH
    if "resume" in normalized or "game paused" in normalized:
        return GameScreen.PAUSED
    if "start your run" in normalized or "quick start guide" in normalized:
        return GameScreen.HOME
    if "garage" in normalized:
        return GameScreen.GARAGE
    return GameScreen.UNKNOWN


def _visible_setup_options(
    page: _VisiblePage,
) -> tuple[tuple[SetupObservation, ...], bool]:
    observations: list[SetupObservation] = []
    setup_visible = False
    for category, known_options in _SETUP_OPTIONS.items():
        control = page.get_by_label(category, exact=True)
        if not control.is_visible():
            continue
        setup_visible = True
        selected = control.locator("option:checked")
        if selected.count() != 1:
            continue
        option_label = selected.get_attribute("label")
        option = (
            option_label if option_label is not None else selected.inner_text()
        ).strip()
        if option in known_options:
            observations.append(SetupObservation(category, option))
    return tuple(observations), setup_visible


def _visible_guide_mechanics(page: _VisiblePage) -> tuple[str, ...]:
    screens = page.locator(".fc-guide-screen")
    known = {"".join(text.split()).casefold(): facts for _, text, facts in _GUIDE_MECHANICS}
    facts: list[str] = []
    for index in range(screens.count()):
        screen = screens.nth(index)
        if screen.is_visible():
            text = screen.inner_text(timeout=5_000)
            facts.extend(known.get("".join(text.split()).casefold(), ()))
    return tuple(dict.fromkeys(facts))


def unobserved_guide_mechanics(catalogue: GameCatalogue) -> tuple[str, ...]:
    return tuple(
        name for name, _, facts in _GUIDE_MECHANICS
        if not all(fact in catalogue.race_rules for fact in facts)
    )


def unobserved_setup_categories(catalogue: GameCatalogue) -> tuple[str, ...]:
    return tuple(
        category
        for category in _SETUP_OPTIONS
        if not any(
            fact.startswith(f"{category}: ") for fact in catalogue.car_options
        )
    )


def observe_visible_page(page: _VisiblePage) -> GameObservation:
    """Read visible page text only; never inspect game code or hidden state."""
    title = page.title()
    visible_text = page.locator("body").inner_text(timeout=5_000)
    catalogue = catalogue_from_visible_text(visible_text)
    mechanics = _visible_guide_mechanics(page)
    catalogue = replace(catalogue, race_rules=tuple(dict.fromkeys((*catalogue.race_rules, *mechanics))))
    controls = tuple(VisibleControl(label) for label in catalogue.controls)
    route = tuple(
        RouteObservation(line)
        for line in catalogue.race_rules
        if _route_fact(line) is not None
    )
    options, setup_visible = _visible_setup_options(page)
    if setup_visible:
        option_labels = {
            option for choices in _SETUP_OPTIONS.values() for option in choices
        }
        catalogue = replace(
            catalogue,
            car_options=tuple(
                item for item in catalogue.car_options if item not in option_labels
            ) + tuple(f"{item.category}: {item.option}" for item in options),
        )

    components = tuple(
        ComponentObservation(name=option, visible_text=option)
        for option in ("Pace", "Range", "Regen", "Slipstream", "Resilience")
        if option in catalogue.car_options
    )

    return GameObservation(
        screen=detect_screen(visible_text),
        title=title,
        controls=controls,
        route=route,
        components=components,
        setup_options=options,
        catalogue=catalogue,
    )
