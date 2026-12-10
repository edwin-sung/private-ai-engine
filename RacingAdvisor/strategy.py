"""Driving strategy distilled from reviewed gameplay: lane perception, a rule-based advisor and reward shaping.

Evidence (two recorded runs of the prototype; see README, "Driving strategy"):

* Charge economy separated the best run (about 1,245 km) from the poorer one (about 1,196 km). Charge drains
  at roughly 1.8 %/s while driving; the best run collected about 17 charge strips (chain up to x12) and
  regained about 97 points, the poorer run about 6 strips and 36 points, and ran dry before Calais.
* Drafting time was similar in both runs and does not cancel the drain, so a trail is a small bonus, not the
  main lever. A strip is worth more than a trail, especially when the trail lane is cluttered.
* Lane-change and jump rates were similar in both runs, so the rules below stay conservative: hold a lane,
  avoid reversing straight back, and use a jump only when no neighbouring lane is clear.

Perception reads only the visible canvases: classes come from pixel colour and alpha, never from game state.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Mapping, NamedTuple, Sequence

import numpy as np

import config
from vision_utils import HudState

STAY, MOVE_UP, MOVE_DOWN, JUMP = 0, 1, 2, 3

ZONES = len(config.LOOKAHEAD_EDGES) - 1
# Per lane: obstacle zones, strip zones, trail, obstacle proximity, strip proximity, and obstacle, strip and
# trail levels beside the player's car.
LANE_FEATURES = 2 * ZONES + 6
LANE_FEATURE_COUNT = config.LANE_COUNT * LANE_FEATURES + config.LANE_COUNT + 1

# Pixel classes, measured on the track canvas (un-premultiplied RGBA).
MIN_ALPHA = 20  # fainter pixels are anti-aliasing noise
SOLID_ALPHA = 100  # cones, debris, rival cars (alpha 255); drop shadows are about 80 and are not solid
STRIP_HUE = (90.0, 165.0)  # green charge strips (about 135 degrees in the recorded footage)
STRIP_MIN_VALUE = 0.78
TRAIL_HUE = (170.0, 225.0)  # translucent light-blue drafting trail (RGB 119, 221, 255 at alpha 45)
# The pale "+" icon on a strip (about RGB 160, 192, 176 at alpha 160) is solid enough to look like an obstacle;
# greenish solid cells this close to strip cells are part of the strip.
STRIP_ICON_HUE = (80.0, 175.0)
STRIP_ICON_RADIUS = 2
# The red warning marker (about RGB 240, 106, 102) drawn above each obstacle in the player's lane sits in the
# band of the lane above and would block it. Rival cars are far wider, so only narrow red clusters are markers.
MARKER_HUE = 12.0  # hue within this many degrees of pure red
MARKER_MAX_COLUMNS = 8
SATURATION_CELLS = {"obstacle": 20, "strip": 12, "trail": 120}  # cells that saturate a zone to 1.0
HERE_TRAIL_CELLS = 60  # trail cells beside the player's car that saturate to 1.0
MAX_DIVIDER_THICKNESS = 10
SPRITE_ABOVE_GROUND = 0.85  # lane spacings that cars, cones and trails reach above the lane's ground line
SPRITE_BELOW_GROUND = 0.15  # drop shadows sit just under it
# The player's lane is voted from drop-shadow cells this many lane spacings either side of each ground line.
# Shadows stay on the ground, while floating text and sprites rise into the lane above.
SHADOW_VOTE_SPAN = 0.5


class CellMasks(NamedTuple):
    obstacle: np.ndarray
    strip: np.ndarray
    trail: np.ndarray
    shadow: np.ndarray
    marker: np.ndarray


def _hue_saturation_value(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    top = rgb.max(axis=-1)
    delta = top - rgb.min(axis=-1)
    safe = np.where(delta > 0, delta, 1.0)
    hue = np.where(top == red, ((green - blue) / safe) % 6.0, 0.0)
    hue = np.where(top == green, (blue - red) / safe + 2.0, hue)
    hue = np.where(top == blue, (red - green) / safe + 4.0, hue)
    hue = np.where(delta > 0, hue * 60.0, 0.0)
    saturation = np.where(top > 0, delta / np.where(top > 0, top, 1.0), 0.0)
    return hue, saturation, top


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    padded = np.pad(mask, radius)
    height, width = mask.shape
    grown = np.zeros_like(mask)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            grown |= padded[dy : dy + height, dx : dx + width]
    return grown


def _narrow_groups(mask: np.ndarray, max_columns: int) -> np.ndarray:
    """Cells of `mask` in runs of occupied columns no wider than `max_columns`."""
    narrow = np.zeros_like(mask)
    columns = np.flatnonzero(mask.any(axis=0))
    for group in np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1) if columns.size else ():
        if group[-1] - group[0] < max_columns:
            narrow[:, group[0] : group[-1] + 1] = mask[:, group[0] : group[-1] + 1]
    return narrow


def classify_cells(rgba: np.ndarray) -> CellMasks:
    """Split an RGBA track capture into obstacle, strip, trail, shadow and warning-marker cells."""
    alpha = rgba[..., 3].astype(np.float32)
    hue, saturation, value = _hue_saturation_value(rgba[..., :3].astype(np.float32) / 255.0)
    visible = alpha >= MIN_ALPHA
    # Strips are bright (value 0.7 or more); the dark green "+N% CHARGE" text that floats above the car after a
    # pickup (about RGB 55, 120, 95, at most value 0.72) has the same hue and would read as a strip in the lane above.
    strip = visible & (hue >= STRIP_HUE[0]) & (hue <= STRIP_HUE[1]) & (saturation >= 0.30) & (value >= STRIP_MIN_VALUE)
    icon = (
        (alpha >= SOLID_ALPHA)
        & (hue >= STRIP_ICON_HUE[0])
        & (hue <= STRIP_ICON_HUE[1])
        & (saturation >= 0.05)
        & _dilate(strip, STRIP_ICON_RADIUS)
    )
    strip |= icon
    trail = (
        visible
        & ~strip
        & (alpha < SOLID_ALPHA)
        & (hue >= TRAIL_HUE[0])
        & (hue <= TRAIL_HUE[1])
        & (saturation >= 0.20)
        & (value >= 0.75)
    )
    solid = (alpha >= SOLID_ALPHA) & ~strip
    red = (np.minimum(hue, 360.0 - hue) <= MARKER_HUE) & (saturation >= 0.35) & (value >= 0.85)
    marker = _narrow_groups(solid & red, MARKER_MAX_COLUMNS)
    obstacle = solid & ~marker
    shadow = visible & ~solid & ~strip & ~trail & (value <= 0.2)
    return CellMasks(obstacle, strip, trail, shadow, marker)


def detect_dividers(row_white: np.ndarray | None, row_samples: int) -> tuple[float, float] | None:
    """Find the two white lane-divider rows (canvas pixels) from per-row white-pixel counts."""
    if row_white is None or row_samples <= 0:
        return None
    rows = np.flatnonzero(row_white >= config.DIVIDER_ROW_FRACTION * row_samples)
    if rows.size == 0:
        return None
    breaks = np.flatnonzero(np.diff(rows) > 1) + 1
    clusters = [group for group in np.split(rows, breaks) if group.size <= MAX_DIVIDER_THICKNESS]
    if len(clusters) < 2:
        return None
    upper, lower = float(clusters[-2].mean()), float(clusters[-1].mean())
    spacing = lower - upper
    height = len(row_white)
    if not 0.08 * height <= spacing <= 0.30 * height:
        return None
    return upper, lower


def _ground_lines(dividers: tuple[float, float]) -> tuple[tuple[float, float, float], float]:
    """Ground line of each lane (canvas pixels, midway between dividers) and the lane spacing."""
    upper, lower = dividers
    spacing = lower - upper
    return (upper - spacing / 2, (upper + lower) / 2, lower + spacing / 2), spacing


def _rows(top: float, bottom: float, scale: float, capture_height: int) -> tuple[int, int]:
    return (
        int(np.clip(round(top * scale), 0, capture_height)),
        int(np.clip(round(bottom * scale), 0, capture_height)),
    )


def lane_bands(dividers: tuple[float, float], canvas_height: float, capture_height: int) -> list[tuple[int, int]]:
    """Row ranges (capture pixels) where each lane's entities are drawn.

    Sprites and trails are drawn above their lane's ground line (the midpoint between dividers), so each
    band reaches further above that line than below it. Bands do not overlap.
    """
    grounds, spacing = _ground_lines(dividers)
    scale = capture_height / canvas_height
    return [
        _rows(ground - SPRITE_ABOVE_GROUND * spacing, ground + SPRITE_BELOW_GROUND * spacing, scale, capture_height)
        for ground in grounds
    ]


def shadow_bands(dividers: tuple[float, float], canvas_height: float, capture_height: int) -> list[tuple[int, int]]:
    """Row ranges (capture pixels) around each lane's ground line, where the player's drop shadow falls."""
    grounds, spacing = _ground_lines(dividers)
    scale = capture_height / canvas_height
    span = SHADOW_VOTE_SPAN * spacing
    return [_rows(ground - span, ground + span, scale, capture_height) for ground in grounds]


@dataclass(frozen=True)
class LaneSummary:
    obstacle: tuple[float, ...] = (0.0,) * ZONES
    strip: tuple[float, ...] = (0.0,) * ZONES
    trail: float = 0.0
    obstacle_proximity: float = 0.0
    strip_proximity: float = 0.0
    # Beside the player's car (player-zone columns). In the player's own lane obstacle_here is the car itself.
    obstacle_here: float = 0.0
    strip_here: float = 0.0
    trail_here: float = 0.0
    # Capture pixels from the front of the player's car to the nearest obstacle / strip ahead; None if none.
    obstacle_gap: float | None = None
    strip_gap: float | None = None
    # Visible length (capture pixels) of that nearest obstacle; a jump has to stay up while it passes.
    obstacle_length: float = 0.0
    # (gap, length) of every obstacle in sight ahead, nearest first: cones often come in chains.
    obstacles: tuple[tuple[float, float], ...] = ()
    # Visible length (capture pixels) of the nearest strip ahead; the car rides it until its end has passed.
    strip_length: float = 0.0


@dataclass(frozen=True)
class LaneView:
    """What the car can see of each lane, nearest zone first. Lane 0 is the top lane."""

    lanes: tuple[LaneSummary, ...]
    player_lane: int | None = None
    geometry_ok: bool = False
    dividers: tuple[float, float] | None = None
    scroll_px_s: float | None = None
    # Obstacle and strip cells per column ahead of the player, used to measure scroll speed.
    motion_profile: np.ndarray | None = field(default=None, compare=False, repr=False)

    @classmethod
    def empty(cls) -> "LaneView":
        return cls(lanes=(LaneSummary(),) * config.LANE_COUNT)

    def features(self) -> np.ndarray:
        values: list[float] = []
        for lane in self.lanes:
            values.extend(lane.obstacle)
            values.extend(lane.strip)
            values.extend((lane.trail, lane.obstacle_proximity, lane.strip_proximity))
            values.extend((lane.obstacle_here, lane.strip_here, lane.trail_here))
        values.extend(1.0 if self.player_lane == index else 0.0 for index in range(config.LANE_COUNT))
        values.append(1.0 if self.geometry_ok else 0.0)
        return np.asarray(values, dtype=np.float32)


def _columns(fraction: float, width: int) -> int:
    low, high = config.LANE_CAPTURE_X
    return int(np.clip(round((fraction - low) / (high - low) * width), 0, width))


def _zone_levels(mask: np.ndarray, edges: Sequence[int], saturation: float) -> tuple[float, ...]:
    return tuple(float(min(1.0, mask[:, start:end].sum() / saturation)) for start, end in zip(edges, edges[1:]))


def _first_column(mask: np.ndarray, min_cells: int) -> int | None:
    columns = np.flatnonzero(mask.sum(axis=0) >= min_cells)
    return int(columns[0]) if columns.size else None


def _extent(mask: np.ndarray, start: int | None, max_gap: int = 2) -> float:
    """Columns from `start` to the end of the object beginning there, bridging gaps up to `max_gap` columns."""
    if start is None:
        return 0.0
    occupied = mask.any(axis=0)
    end, gap = start, 0
    for column in range(start + 1, occupied.size):
        if occupied[column]:
            end, gap = column, 0
        else:
            gap += 1
            if gap > max_gap:
                break
    return float(end - start + 1)


def _objects(mask: np.ndarray, min_cells: int, min_length: int = 3) -> list[tuple[int, float]]:
    """Start column and length of every object at least `min_length` columns long, nearest first.

    Cones are 5 to 10 columns long; a shorter blob is a speck of floating text or sparkle, unless it is only
    partly in view at the far edge.
    """
    columns = np.flatnonzero(mask.sum(axis=0) >= min_cells)
    found: list[tuple[int, float]] = []
    position = 0
    while position < columns.size:
        start = int(columns[position])
        length = _extent(mask, start)
        if length >= min_length or start + length + 2 >= mask.shape[1]:
            found.append((start, length))
        position = int(np.searchsorted(columns, start + length))
    return found


def _proximity(mask: np.ndarray, min_cells: int) -> float:
    """1.0 when the nearest cell is at the front edge of the lookahead area, 0.0 when none or at the far edge."""
    column = _first_column(mask, min_cells)
    return float(1.0 - column / mask.shape[1]) if column is not None else 0.0


def _level(mask: np.ndarray, saturation: float) -> float:
    return float(min(1.0, mask.sum() / saturation))


def build_lane_view(
    rgba: np.ndarray,
    row_white: np.ndarray | None,
    row_samples: int,
    canvas_height: float,
    fallback_dividers: tuple[float, float] | None = None,
) -> LaneView:
    height, width = rgba.shape[:2]
    detected = detect_dividers(row_white, row_samples)
    dividers = detected or fallback_dividers
    if dividers is None:
        dividers = tuple(fraction * canvas_height for fraction in config.LANE_FALLBACK_DIVIDERS)
    masks = classify_cells(rgba)
    edges = [_columns(edge, width) for edge in config.LOOKAHEAD_EDGES]
    player_columns = (_columns(config.PLAYER_ZONE_X[0], width), _columns(config.PLAYER_ZONE_X[1], width))
    player_front = player_columns[1]
    # Floating text over the car is solid and coloured like debris, so obstacles are only looked for beyond it.
    text_clear = max(edges[0], _columns(config.TEXT_CLEAR_X, width))
    obstacle_ahead = masks.obstacle.copy()
    obstacle_ahead[:, :text_clear] = False

    summaries = []
    player_scores = []
    bands = lane_bands(dividers, canvas_height, height)
    for (top, bottom), (shadow_top, shadow_bottom) in zip(bands, shadow_bands(dividers, canvas_height, height)):
        rows = slice(top, bottom)
        ahead = rows, slice(edges[0], edges[-1])
        here = rows, slice(*player_columns)
        objects = [
            (float(edges[0] + start - player_front), length) for start, length in _objects(obstacle_ahead[ahead], 2)
        ]
        strip_column = _first_column(masks.strip[ahead], 1)
        summaries.append(
            LaneSummary(
                obstacle=_zone_levels(obstacle_ahead[rows], edges, SATURATION_CELLS["obstacle"]),
                strip=_zone_levels(masks.strip[rows], edges, SATURATION_CELLS["strip"]),
                trail=_level(masks.trail[ahead], SATURATION_CELLS["trail"]),
                obstacle_proximity=_proximity(obstacle_ahead[ahead], 2),
                strip_proximity=_proximity(masks.strip[ahead], 1),
                obstacle_here=_level(masks.obstacle[here], SATURATION_CELLS["obstacle"]),
                strip_here=_level(masks.strip[here], SATURATION_CELLS["strip"]),
                trail_here=_level(masks.trail[here], HERE_TRAIL_CELLS),
                obstacle_gap=objects[0][0] if objects else None,
                strip_gap=None if strip_column is None else float(edges[0] + strip_column - player_front),
                obstacle_length=objects[0][1] if objects else 0.0,
                obstacles=tuple(objects),
                strip_length=_extent(masks.strip[ahead], strip_column),
            )
        )
        player_scores.append(int(masks.shadow[shadow_top:shadow_bottom, slice(*player_columns)].sum()))
    player_lane = int(np.argmax(player_scores)) if max(player_scores) > 0 else None
    road = slice(bands[0][0], bands[-1][1]), slice(text_clear, width)
    return LaneView(
        lanes=tuple(summaries),
        player_lane=player_lane,
        geometry_ok=detected is not None,
        dividers=tuple(float(value) for value in dividers),
        motion_profile=(obstacle_ahead[road] | masks.strip[road]).sum(axis=0).astype(np.float32),
    )


def best_shift(previous: np.ndarray, current: np.ndarray, max_shift: int, min_score: float = 0.7) -> int | None:
    """Leftward shift (columns) that best maps the previous column profile onto the current one."""
    best, best_score = None, min_score
    length = min(len(previous), len(current))
    for shift in range(0, min(max_shift, length - 1) + 1):
        earlier, later = previous[shift:length], current[: length - shift]
        norm = float(np.linalg.norm(earlier) * np.linalg.norm(later))
        if norm == 0.0:
            continue
        score = float(np.dot(earlier, later)) / norm
        if score > best_score:
            best, best_score = shift, score
    return best


class ScrollEstimator:
    """Measures how fast the road scrolls (capture pixels per second) from successive motion profiles.

    The dashed lane markings repeat, so a match one dash further along is easy to make; a sample far above the
    current estimate is only believed once it repeats.
    """

    def __init__(
        self,
        default_px_s: float = config.DEFAULT_SCROLL_PX_S,
        max_px_s: float = 400.0,
        history: int = 9,
        min_signal: float = 20.0,
        jump_ratio: float = 1.6,
        confirm: int = 3,
    ) -> None:
        self.default_px_s = default_px_s
        self.max_px_s = max_px_s
        self.min_signal = min_signal
        self.jump_ratio = jump_ratio
        self.confirm = confirm
        self._samples: deque[float] = deque(maxlen=history)
        self._previous: tuple[np.ndarray, float] | None = None
        self._pending: list[float] = []

    def reset(self) -> None:
        self._samples.clear()
        self._previous = None
        self._pending.clear()

    @property
    def speed(self) -> float:
        return float(np.median(self._samples)) if self._samples else self.default_px_s

    def update(self, profile: np.ndarray | None, now: float) -> float:
        if profile is not None and self._previous is not None:
            previous, then = self._previous
            elapsed = now - then
            if 0.03 <= elapsed <= 0.6 and previous.sum() >= self.min_signal and profile.sum() >= self.min_signal:
                shift = best_shift(previous, profile, int(elapsed * self.max_px_s))
                if shift:
                    self._add(shift / elapsed)
        self._previous = None if profile is None else (profile, now)
        return self.speed

    def _add(self, sample: float) -> None:
        if len(self._samples) >= self.confirm and sample > self.jump_ratio * self.speed:
            self._pending.append(sample)
            if len(self._pending) < self.confirm:
                return
            self._samples.extend(self._pending)
        else:
            self._samples.append(sample)
        self._pending.clear()


class PlayerLaneTracker:
    """Follows the player's lane from its own key presses, letting vision correct it only when it persists.

    Vision alone flickers: drop shadows of nearby cars and floating text pull the vote, and shadows move
    while the car is in the air. Lane keys are dead-reckoned instead; vision sets the starting lane and
    overrides the reckoning only after it has disagreed for `confirm_frames` looks in a row on the ground.
    With `landing_confirm_frames` set, `landing_confirm_frames` looks will do from the landing of a jump until
    `landing_window_s` after it, as lane keys a player sends by hand in the air never reach the reckoning. Looks
    from `landing_lookback_s` before the landing count toward them too, with one look more, though the lane changes
    only on the ground: the car keeps its lane over its last moments in the air, so a hand vault's landing lane is
    read at the first look after it, before the advisor sends a key from the lane the jump left. In 252 jumps of
    manual-vault runs, the last look within 0.3 s of the landing showed the lane the car settled in 249 times; the
    extra look keeps a single stray one over a rival car from being taken with the first look on the ground.
    """

    def __init__(
        self,
        lanes: int = config.LANE_COUNT,
        confirm_frames: int = 5,
        settle_s: float = 0.3,
        airtime_s: float = 0.7,
        landing_confirm_frames: int | None = None,
        landing_window_s: float = 0.6,
        landing_lookback_s: float = 0.0,
    ) -> None:
        self.lanes = lanes
        self.confirm_frames = confirm_frames
        self.settle_s = settle_s
        self.airtime_s = airtime_s
        self.landing_confirm_frames = landing_confirm_frames
        self.landing_window_s = landing_window_s
        self.landing_lookback_s = landing_lookback_s
        self.reset()

    def reset(self) -> None:
        self.lane: int | None = None
        self._ignore_until = -math.inf
        self._landed_at = -math.inf
        self._candidate: int | None = None
        self._count = 0
        self._air_count = 0

    def press(self, action: int, now: float, airtime_s: float | None = None) -> None:
        """Record a key that has just been sent to the game; a jump lands `airtime_s` later (or `self.airtime_s`)."""
        if action == JUMP:
            self._landed_at = now + (self.airtime_s if airtime_s is None else airtime_s)
            self._ignore_until = max(self._ignore_until, self._landed_at)
        elif action in (MOVE_UP, MOVE_DOWN) and self.lane is not None:
            step = -1 if action == MOVE_UP else 1
            self.lane = int(np.clip(self.lane + step, 0, self.lanes - 1))
            self._ignore_until = max(self._ignore_until, now + self.settle_s)
        self._candidate, self._count, self._air_count = None, 0, 0

    def update(self, seen: int | None, now: float) -> int | None:
        """Combine one vision vote with the reckoned lane and return the lane to act on."""
        if self.lane is None:
            self.lane = seen
            return self.lane
        landing = self.landing_confirm_frames is not None and now < self._landed_at + self.landing_window_s
        # The last looks of a flight count toward the landing's confirmation, unless a key since has to settle.
        landing_soon = (
            landing
            and self._landed_at - self.landing_lookback_s <= now < self._landed_at
            and self._ignore_until <= self._landed_at
        )
        if seen is None or (now < self._ignore_until and not landing_soon) or seen == self.lane:
            self._candidate, self._count, self._air_count = None, 0, 0
            return self.lane
        if seen != self._candidate:
            self._candidate, self._count, self._air_count = seen, 0, 0
        self._count += 1
        self._air_count += int(landing_soon)
        needed = self.confirm_frames
        if landing:
            needed = self.landing_confirm_frames + (1 if self._air_count else 0)
        if self._count >= needed and now >= self._ignore_until:
            self.lane, self._candidate, self._count, self._air_count = seen, None, 0, 0
        return self.lane


def lane_debug_image(rgba: np.ndarray, view: LaneView, canvas_height: float) -> np.ndarray:
    """Colour-coded classification (obstacle red, strip green, trail cyan, shadow grey) with lane and zone guides."""
    height, width = rgba.shape[:2]
    masks = classify_cells(rgba)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[masks.shadow] = (90, 90, 90)
    image[masks.trail] = (60, 200, 220)
    image[masks.strip] = (40, 220, 80)
    image[masks.obstacle] = (230, 50, 50)
    image[masks.marker] = (255, 0, 255)
    if view.dividers:
        for top, bottom in lane_bands(view.dividers, canvas_height, height):
            image[min(top, height - 1), :] = (255, 255, 255)
            image[min(bottom, height - 1), :] = (150, 150, 255)
    for edge in [_columns(edge, width) for edge in config.LOOKAHEAD_EDGES[:-1]]:
        image[:, min(edge, width - 1)] = (255, 220, 0)
    return image


# --- Rule-based advisor ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class AdvisorParams:
    near_danger: float = 3.0
    mid_danger: float = 1.5
    far_danger: float = 0.5
    strip_value: float = 4.0
    strip_zone_weights: tuple[float, ...] = (1.0, 0.8, 0.6)
    trail_value: float = 0.8
    pressure_limit: float = 2.0  # total danger across lanes above which trails are ignored
    center_bias: float = 0.15  # the best run hub-and-spoked around the middle lane
    lane_change_cost: float = 0.4  # per lane crossed
    switch_margin: float = 1.0  # score gain needed to leave a safe lane
    min_hold_s: float = 1.5
    reversal_hold_s: float = 2.0
    # Timing in seconds, measured on the first telemetry run: a lane change is complete about 0.2 s after the
    # key; a jump leaves the ground within about 0.1 s and lands about 0.6 s after the key. Hits followed jumps
    # pressed 0.36 s or more before the obstacle arrived, while presses up to 0.38 s ahead cleared small cones.
    key_cooldown_s: float = config.ACTION_COOLDOWN_MS / 1000.0  # the environment's minimum gap between keys
    step_s: float = config.STEP_INTERVAL_MS / 1000.0 + 0.025  # one look-and-act cycle, until measured
    input_latency_s: float = 0.04  # from the look until the key reaches the game
    lane_change_s: float = 0.20  # from key press until the car is in the next lane
    early_dodge_s: float = 1.0  # with nothing holding the car in its lane, leave this long before an obstacle
    late_dodge_margin_s: float = 0.15  # on a strip or in a trail, leave this long before the last safe moment
    # On a strip, leave before the last safe moment when a cone cannot be jumped.
    strip_dodge_margin_s: float = 0.04  # strips-and-trails-only uses at least 0.18 s
    exit_clear_s: float = 0.8  # a neighbouring lane is free when nothing reaches the car there for this long
    better_lane_s: float = 0.5  # failing that, move if the neighbour's obstacle arrives at least this much later
    jump_rise_s: float = 0.10  # the car is high enough to clear an obstacle this soon after the jump key
    airborne_s: float = 0.58  # and is back on the ground this soon after it at cruising speed, about 400 km/h
    # At other speeds it lands air_base_s + air_kmh_s / (km/h) after the key, up to air_max_s (see air_time_s):
    # fitted to 664 jumps at 300-445 km/h (residual SD 0.01 s; medians 0.68 s at 300-350 km/h, 0.60 s at 380-390,
    # 0.58 s at 400-410, 0.56 s at 410-420, 0.55 s at 420-430 and 0.54 s at 430-440), and 0.93 s at 200-232 km/h.
    air_base_s: float = 0.093
    air_kmh_s: float = 195.5
    air_max_s: float = 0.94
    # The car comes down low enough to hit a cone still under it this long before the landing: of 2920 jumps
    # over a cone, the only 2 hits had the cone clear the rear of the car within about 0.01 s of the landing (at
    # 424-435 km/h), and one at 435 km/h (022359Z) 0.03 s before it, against none of the 1200 or so clearing it
    # 0.06 s or more before.
    land_clear_s: float = 0.05
    # A jump over the first of a chain of cones, timed within the step, reaches the game this much inside the
    # late bound, for jitter in when the key is sent.
    chain_margin_s: float = 0.02
    rejump_s: float = 0.55  # but the game drops a jump key sent sooner than this after the last one,
    # or before the car is about to land: keys 0.60-0.65 s after the last at 218 km/h were all dropped. Of 816
    # pairs of jump keys 0.40-0.70 s apart at 300 km/h and over, those 0.58-0.61 s apart at 376-407 km/h were
    # taken, and keys sent while the car was still 7-11 px up were held until it landed.
    rejump_margin_s: float = -0.02
    max_jump_length_px: float = 18.0  # cones are 5-10 px long; rival cars, about 28 px, are never jumped
    # With no way round, the car is put in the air as an obstacle too long to jump arrives. If set, it stays on the
    # ground for one this long or longer instead: the 37-38 px ferry boat at Calais did no harm to a car on the
    # ground (no hit in 25 passes), but every jump over it (5 of 5) came down on the crate behind it. Rival cars are
    # 26-29 px.
    ground_long_px: float | None = None
    strip_hold_level: float = 0.15  # strip level beside the car that means it is on a strip
    trail_hold_level: float = 0.3  # trail level beside the car that means it is drafting
    # Prefer safe rival-car trails throughout the route over jumping cones in an open lane.
    trail_phase_fraction: float = 1.0
    early_trail_value: float = 2.8
    trail_min_s: float = 1.0  # join a trail only if its rival car is at least this far off
    trail_exit_s: float = 0.9  # leave by the first free lane once the rival is this close
    # The HUD shows drafting only behind a rival car within about 130 px, which it closes in about 1.0 s.
    draft_reach_s: float = 1.0
    # On the way to a strip, draft a trail a single lane change from the strip lane only if that gives at least
    # this long of drafting before the late switch onto the strip.
    detour_draft_s: float = 0.3
    strip_reach_s: float = 3.0  # chase a strip in another lane only if it arrives within this time
    # A guess at the next strip's lane holds the last lane this long. Moves onto a strip in sight are timed
    # against the obstacles on the way instead, and need no hold.
    strip_switch_hold_s: float = 0.3
    # Leaving a trail for a strip, the lane change lines the car up this long before the strip reaches it.
    strip_late_switch_s: float = 0.08
    # The same for a switch out of a rival's trail, if set. The owner's finishing runs left a trail about 0.13 s
    # later than the advisor's runs did, so more drafting; negative lines the car up after the strip's front, down
    # to -strip_late_entry_s.
    trail_late_switch_s: float | None = None
    # Pickups were still full (green "+N% CHARGE" text) for cars lined up in a strip's lane 0.1-0.25 s after its
    # front had reached them, as long as they then stayed until its end had passed. A switch that can only make
    # it late, such as one across two lanes through a gap in the middle one, may line up this late.
    strip_late_entry_s: float = 0.10
    # A key that takes the car off a strip (a jump or lane change) must not reach the game sooner than this after
    # the end of the strip has passed the front of the car, or it clips the strip (no green pickup text).
    strip_clear_s: float = 0.10
    # ...and not before the strip's end has passed this far beyond it either: strip_clear_s at racing speed (160
    # px/s), but slow strips after the start take longer to pass (run 203437Z clipped one at 77-85 px/s).
    strip_clear_px: float = 16.0
    # The obstacle after a strip is jumped with the key reaching the game this long before it reaches the car,
    # or later to let the strip pass first, but never later than min_jump_lead_s: keys 0.05-0.075 s ahead of a
    # cone landed on it 62% of the time.
    strip_jump_lead_s: float = 0.10
    min_jump_lead_s: float = 0.08
    early_post_strip_jump: bool = False
    # How long a strip already beside the car, whose length is out of sight, still takes to pass it.
    strip_pass_s: float = 0.25
    # Collisions during a lane change, from 2688 isolated lane changes over 99 runs: obstacles in the lane being
    # left hit only if they reached the car before about leave_lane_s after the key reached the game. From 8472
    # isolated lane changes over 279 runs, those beside a cone in the lane being entered hit 1.1% of the time if it
    # had cleared the car within 0.05 s after the key reached the game, about the rate with nothing there, but
    # 2.5% at 0.05-0.075 s, 4.5% at 0.075-0.10 s and 14% at 0.10-0.125 s. With plan_margin_s, a cone has to clear
    # 0.05 s after the key.
    leave_lane_s: float = 0.03
    enter_lane_s: float = 0.07
    plan_margin_s: float = 0.02  # spare time kept around every obstacle when timing lane changes onto a strip
    # In strip_trail_only, a strip plan has the car out of its lane at least this long before the next obstacle
    # there (owner decision, 8 Dec 2026): ferry runs 234714Z and 234536Z left about 0.05 s before a cone and hit it.
    strip_exit_margin_s: float = 0.10
    # In strip_trail_only, a lane key is not sent while the lane being entered has an obstacle beside the car from
    # entering it until this long after the lane change ends (runs 084949Z, 085401Z hit cones that way). Longer
    # refuses the move-then-jump onto the opening strip, whose cone comes about 0.3 s after the key (runs 102917Z,
    # 103059Z, 103203Z missed it at 0.2 s).
    lane_land_clear_s: float = 0.05
    # Leaving a lane whose nearest obstacle is a rival car being drafted, be out of it this much sooner: its
    # closing speed is measured, not known, and two runs (012248Z, 012529Z) held on behind one until a look
    # before the deadline, then found it too late to leave when the next look read it nearer than it was.
    rival_exit_margin_s: float = 0.15
    # The same margin when leaving the trail of a rival car for a strip, if set. This margin, not
    # trail_late_switch_s, times most of those switches (key about 0.27 s before the rival reaches the car, in 137
    # of 301 drafting exits over 33 runs), and the owner's finishing runs left about 0.13 s later.
    trail_rival_margin_s: float | None = None
    # Where an obstacle bounds the send times that work for a move onto a strip, send it this much further in.
    plan_edge_s: float = 0.03
    # The second key of a planned move across two lanes follows the first this soon rather than a whole key
    # cooldown later: an Agile lane change takes about 133 ms, and the game took lane keys 0.2 s apart in the air.
    sequence_gap_s: float = 0.18
    # Vaulting: crossing over a rival car in the air as it passes in a neighbouring lane earns +0.2% charge
    # ("VAULTED"). The game takes lane keys while the car is in the air, which lands 0.53-0.55 s after the jump
    # key reaches the game at 418 km/h, and later the slower the car (air_time_s). The key into the rival's
    # lane follows vault_lane_key_s after the jump key and the key back vault_return_s after it, so the car is
    # over the rival's lane from about 0.22 s until 0.43 s after the jump key reaches the game; the jump is timed
    # for the rival to clear the car vault_target_s (+/- vault_window_s) after that.
    vault: bool = True
    vault_lane_key_s: float = 0.12
    vault_return_s: float = 0.40
    vault_target_s: float = 0.33
    vault_window_s: float = 0.05
    vault_min_kmh: float = 200.0  # the slowest jumps measured; lane keys are quickest early, while still slow
    vault_land_s: float = 0.50  # earliest landing after the jump key reaches the game, at cruising speed
    vault_clear_s: float = 0.5  # the car's own lane stays clear this long after the latest landing
    # Should a lane key be lost in the air, the car lands in the rival's lane or the one beyond its own: it must
    # not land on anything there either.
    vault_stray_s: float = 0.25
    # Unset, a vault needs no strip in sight at all, which strips nearly always rule out: no vault appears in any of
    # the 669 runs saved by 2 Dec 2026. If set, only a strip in the way of the vault rules it out: one in any lane
    # that is still beside the car when the jump key reaches the game or reaches the car before this long after the
    # latest landing.
    vault_strip_margin_s: float | None = None
    # Air vault, the owner's: a jump made anyway (nearly always over a cone) with a rival car in a neighbouring lane
    # beside the car while it can be over that lane crosses over the rival in the air and back, landing in its own
    # lane (owner's run B at 6.80 s: Space, Down 0.06 s later, Up 0.47 s after the Space, VAULTED +0.2% as the
    # rival dropped behind at about the landing). The key into the rival's lane goes vault_lane_key_s after the
    # jump key and the key back vault_back_s before the landing, so the car is out of the rival's lane
    # leave_lane_s after it reaches the game with time to spare. The rival has to be beside the car for at least
    # vault_overlap_s while the car is over its lane, and clear it no later than vault_pass_s after the latest
    # landing. The rival itself does not rule the vault out by being beside the car at the landing; anything else
    # does, as for every vault, and so does a strip the car could no longer ride in full once the key back has gone
    # out. Off, a jump made anyway vaults only a rival clearing the car vault_target_s after it, with no strip in
    # sight (vault_strip_margin_s): never in the 669 runs saved by 2 Dec 2026.
    air_vault: bool = True
    vault_back_s: float = 0.16
    vault_overlap_s: float = 0.05
    vault_pass_s: float = 0.3
    # Side vault, if set: with nothing else to do, jump without any lane key so that a rival car passing in a
    # neighbouring lane stops overlapping the car this long after the landing, give or take side_vault_window_s
    # (such a jump's key goes out on time or late, never early). In the owner's three finishing runs, 20 of 25
    # VAULTED popups had no lane key in the air, and passes 0.5-0.7 s after the jump key (about -0.04 to +0.16 s
    # after the landing at 440 km/h) had a popup 4 times in 4; earlier ones 1 time in 12. The car's own lane stays
    # clear, no strip in it is jumped over, and a strip the car is lining up for is still reached by moves made
    # after the landing. A jump over a cone that the car has to make anyway is timed the same way, within its
    # window of clean jumps less side_vault_margin_s at each end. Replaying 8 runs, a jump made only to vault was
    # never possible (an obstacle in the car's own lane needed seeing to 111 times in 134, or a cone reached it at
    # about the landing), while a rival car passed at about the landing of 30 of 367 cone jumps in 7 runs.
    side_vault_s: float | None = None
    side_vault_window_s: float = 0.10
    side_vault_margin_s: float = 0.03
    # Opening vaults, if set (with side_vault_s): until the HUD run time passes this, the car stays in its lane
    # and jumps a cone there that it would otherwise dodge, if the jump can be timed for a rival car passing in a
    # neighbouring lane as with a side vault, with no strip in the lane jumped. The owner vaulted the first rival car in
    # all three of his runs (jumping at 6.7-6.8 s) and the second in two (at 12.0-12.2 s); replaying 20 runs of 3 Dec
    # 2026, a dodge of a cone left the car's lane before a side vault for the first car came due in 4, and in 1 the
    # rival car was no longer held as one by the time its jump was due.
    opening_vault_s: float | None = None
    # How long after the last lane change the car may join a rival's trail beside it, if set, instead of
    # min_hold_s, and without the wait before moving back the way it came (reversal_hold_s). Replaying 7 runs, those
    # holds stood in the way of 9 rival cars 0.6-3 s ahead in a lane beside the car with no strip in sight; the
    # owner drafted about twice as many trails per run as the advisor, each about as long. With steady_lanes, a
    # safe trail appearing after an automatic move to the middle does not wait for this optional hold.
    trail_join_hold_s: float | None = None
    # Manual vault, if set: a player at the keyboard sends a vault's lane keys in the air by hand (into the lane of a
    # rival car beside the car and back) during the advisor's jumps, so the advisor sends no vault keys of its own (no
    # air vault or keyed vault), only the jumps; it still steers onto a strip from the air. The environment reads
    # where the car landed off the camera (see PlayerLaneTracker.landing_confirm_frames). Replaying 5 runs, the air
    # vaults and vaults left out 8 of 23 lane keys in the air; the other 15 were air steers.
    manual_vault: bool = False
    manual_trail_assist: bool = False
    quick_strip_keys: bool = False
    quick_trail_crossing: bool = False
    single_strip_vault: bool = False
    # Automatic double-trail experiment, from about Calais (auto_trail_from_km, an approximation from the HUD
    # distance): the single post-strip vault also runs there (vaulting into the rival pair's lane), and a trail is
    # held through the entry landing, then jumped about one measured front-car length behind its rear.
    # auto_trail_jump_lead_s shifts that target earlier (positive) or later (negative), never below half rise,
    # with one arrow auto_vault_gap_s after the jump into a neighbour clear at the landing.
    auto_double_trail: bool = False
    auto_trail_from_km: float = 1239.0
    auto_trail_jump_lead_s: float = -0.03
    # Shared jump-to-arrow target for single post-strip vaults and automatic trail exits.
    auto_vault_gap_s: float = 0.05
    quick_cross_gap_s: float = 0.1
    quick_vault_gap_s: float = 0.107
    # Cones down the line, if set: each obstacle in sight ahead in a lane short enough to jump (a cone or debris, not
    # a rival car) lowers the lane's score by this much, on top of the zone danger, which is capped per zone and
    # weighs those far ahead least (far_danger). A dodge then picks the lane with fewer of them, a trail is
    # joined where fewest come, and with nothing else to do the car moves to a free neighbour with fewer of them
    # that scores switch_margin better.
    ahead_cone_cost: float | None = None
    # How many lane changes away a rival car's trail is still drafted. At 1, only trails beside the car are joined,
    # and on the way to a strip only one beside the strip's lane. At 2, the car also steps into a free middle lane
    # toward a trail in the far edge lane, and drafts a trail two lane changes from the strip on the way to it,
    # crossing both lanes as late as still lines it up for the strip.
    trail_reach_lanes: int = 1
    # Trail over a cone, if set: drafting a rival car's trail with a strip coming in another lane, the car leaves the
    # trail before a cone in it unless told otherwise, and then waits in the strip's lane. With this, it jumps the
    # cone at the last safe moment instead and stays in the trail, if a late switch from there (in the air or once
    # landed) still lines it up for the same strip in full, at least detour_draft_s later than leaving before it.
    trail_cone_jump: bool = False
    # Committed timed jumps, if set: a timed jump (off a strip, over a cone in a trail, after a hop or a landing)
    # whose key is due less than this after the earliest one is timed from this look through press_delay_s, rather
    # than left to a later look whenever that is at least 1.5 steps away. The game hitches at the same places on the
    # course (about 902 and 1,371 km), so the look after such a wait can come 0.17-0.24 s later off a stale frame: in
    # 20 runs of 3 Dec 2026, 3 of 446 waits were followed by such a look, and 2 of those ended on the cone (055808Z,
    # 060015Z), while two looks in a row put the cone within 0.013 s of each other (standard deviation).
    strip_jump_commit_s: float | None = None
    # Cornered exit, if set: with a rival car (too long to jump, shorter than ground_long_px) coming in the car's own
    # lane, no neighbour free and no strip plan that leaves the rival rival_exit_margin_s to spare, the car hops into
    # a neighbouring lane ahead of a cone there, at the last look that still can, unless it can get into that lane
    # behind the cone with that margin to spare instead. The jump over the cone follows the lane key by at least
    # sequence_gap_s, aimed at the middle of the window of clean jumps, after any strip there has passed. A squeeze
    # into a lane only to jump what comes next there (see _evade) likewise jumps sequence_gap_s after its lane key
    # rather than after the key cooldown. In 20 runs of 3 Dec 2026, 3 hits came of a rival car reading 0.14 s closer
    # than a look earlier, at 903 km in 055700Z and 060403Z, where the strip plan left it 0.11 s and a hop at the look
    # before had 0.07 s to spare and landed before the strip, and after a trail detour in 062245Z, where the squeeze
    # was 0.03 s too late.
    cornered_exit: bool = False
    # How far the clock less the HUD's run time may stray from its usual offset before the advisor takes it for a
    # freeze of the game and plans by the game's time instead (see StrategyAdvisor._game_clock). Between looks it
    # strays under 0.01 s nine times in ten (53,031 looks of 110 runs), but the game pauses 0.15-0.19 s at about 901
    # km and 1,274-1,295 km in most runs (5 manual runs of 10 Dec 2026), which a tolerance of 0.25 s never caught.
    freeze_tolerance_s: float = 0.06
    # Air vault landing far, if set (an experiment, the owner's suggestion of 4 Dec 2026): an air vault is made where
    # either the car's own lane or the rival's lane is clear to land in, and at the key back the car lands in
    # whichever of the two has its next obstacle further away, staying over the rival's lane to land in front of it
    # where that lane is the clearer.
    vault_land_far: bool = False
    # Air trail, if set (an experiment, the owner's of 4 Dec 2026): in the air with no strip in reach, the car steers
    # into a neighbouring lane with a rival car's trail, landing clear of everything before that rival, if that drafts
    # at least air_trail_min_s and leaves at least lane_change_s on the ground to get out of its way. Only one-lane
    # moves are taken (the owner's of 4 Dec 2026); drafting carries on through jumps in the trail. From the ferry on,
    # rivals come in pairs about 1.1 s apart in one lane, the second level with a cone in both other lanes, and the
    # trail of the second mostly lies empty (runs 225109Z, 225331Z, 224626Z: about 5 pairs a run, none drafted).
    # Landing there drafts it and puts the car next to the rival at the cones, where the jump it needs anyway can
    # air vault it: the move is taken only if a neighbouring lane lets the car hop out before the rival (clear, clear
    # behind what is in it, or with a cone it can still jump). From the landing on, that hop is tried at every look,
    # before the rival is close enough for the other rules (which in the batch of 4 Dec 2026, 231154Z-233307Z, left
    # it too late and jumped the rival), and follows the air key by sequence_gap_s rather than key_cooldown_s.
    air_trail: bool = False
    air_trail_min_s: float = 0.3
    # Attempt a short sideways vault immediately after a confirmed full strip pickup.
    strip_vault: bool = False
    # Jump from a recently joined air trail and leave it in the air before the rival.
    trail_jump_exit: bool = False
    # Trail stay, if set: drafting a rival car's trail with a cone or debris coming next in it and no strip to line up
    # for, the car stays in the trail and jumps it, aimed at the middle of the window of clean jumps, rather than
    # leave the trail before it, as the owner does. Where the trail lane is clear from the landing for a last-moment
    # dodge, the car lands in it; where a rival car (or another obstacle) follows the cone too closely for that, as
    # debris in a rival's trail mostly does, it leaves the trail in the air instead, at the latest time that is out of
    # the lane rival_exit_margin_s (trail_rival_margin_s, if set) before it, into a neighbour clear from then until
    # exit_clear_s after the landing. The HUD keeps showing drafting in the air (86 of 86 looks within 0.2 s after
    # the 47 trail cone jumps of 3 Dec 2026). In 20 runs of that day, 89 lane keys left a trail before a cone: 21
    # crossings of the middle lane about 0.53 s before it, and 57 strip plans about 0.14 s before it, with the next
    # obstacle 0.18-0.34 s behind the cone in almost all of them. Replayed over those runs with it set, the car jumped
    # 80 cones from a trail, landing in it after 68 and leaving it in the air after 12, and stayed in the trail lane
    # 0.42 s longer per jump on average; the lane keys leaving a trail with a cone next other than for a strip fell
    # from 23 to 7, while strip plans, which come first, still left it 52 times. The one landing that overlapped
    # what the jump cleared (by 0.05 s, at 900 km in 061120Z) came over the game hitch there, where the live car
    # jumped the same cone 0.03 s sooner without a hit.
    trail_stay_jump: bool = False
    # Prefer a safely planned jump in the current lane to an early dodge when no strip needs a switch. Optional
    # trail joins use the normal hold and reversal protection; unseen strips and cone counts alone cause no move.
    # Strip plans, necessary dodges and their timed crossings are unchanged.
    steady_lanes: bool = False
    # Autoplay for strips and trails only, with the player doing every vault and the double-car trail by hand: no
    # vault, air vault, post-strip rival jump or double-trail logic; join a trail's lane without the lane hold so it
    # is drafted from as far back as possible, and draft a rival car's trail until the last safe dodge when a
    # neighbour is projected clear for it. After any key from the player the advisor sends nothing until the jump
    # (or lane change) it started is over.
    strip_trail_only: bool = False
    # In strip_trail_only, leaving a trail for a strip one lane away lines the car up this long before the strip, and
    # one two lanes away is left as soon as the move works: last-moment exits met a cone at the strip's front and lost
    # the strip to the jump over it (10 of 80 runs on 8 Dec 2026).
    strip_trail_exit_lead_s: float = 0.4
    # In strip_trail_only, a jump to stay in the car's lane over a cone is made only if nothing follows it there for
    # this long after landing: a lane change and second jump straight after one hit 24 of 37 times that day.
    trail_stay_clear_s: float = 1.0
    # In strip_trail_only, if set: from this HUD distance (about Calais) a jump off a strip that has a rival car
    # passing beside it also vaults the car (one arrow auto_vault_gap_s after the jump into the rival's lane, and a
    # safe return as with single_strip_vault), never with another strip in sight. The ferry resets charge at about
    # 1,239 km, so a vault before it gains nothing.
    strip_vault_from_km: float | None = None
    # Riskier strip_vault_from_km vaults for a fuzzy search of the vault window. If set, a strip in sight blocks the
    # vault only if it arrives (after the jump, for the car's own lane) no later than this long after landing.
    strip_vault_strip_clear_s: float | None = None
    # The rival may reach the car's side up to this long after the arrow does (the car is in the air above it).
    strip_vault_enter_slack_s: float = 0.0
    # If set, the rival must still be ahead of the car at the jump, reaching its side at least this long after it
    # (a jump and vault over a car slightly ahead rather than exactly alongside).
    strip_vault_min_lead_s: float | None = None
    # If set, replaces land_clear_s for these vaults: how long before landing the rival must have passed.
    strip_vault_land_clear_s: float | None = None
    # In strip_trail_only, if set: up to this HUD distance a post-strip jump with a rival car passing beside it also
    # vaults the car as strip_vault_from_km does (with its window), from the start rather than after 14 s. The 5
    # manual runs of 10 Dec 2026 vaulted the post-strip jumps at about 1, 3 and 25-27 km every time.
    strip_vault_opening_km: float | None = None
    # How many opening vaults are made at most: the first three, as in those manual runs.
    strip_vault_opening_count: int = 3
    # If set, a second-leg (strip_vault_from_km) vault goes only into a rival pair's lane, over its rear car with
    # the front car entering that lane within this long after the rear car has passed, and stays there to draft
    # the front car (no return key). From the ferry on, the manual runs did this off a strip, drafted between the
    # cars about 0.5 s, then jumped and steered out over the front car (auto_double_trail).
    strip_vault_pair_gap_s: float | None = None

# Mission objective: collect every strip, draft as much as possible, avoid hits.
MISSION_WEIGHTS = {"strip_pickups": 10.0, "drafting_s": 3.0, "hits": -10.0}


def air_time_s(params: AdvisorParams, kmh: float | None) -> float:
    """How long after its key a jump lands at `kmh`: sooner the faster the car, airborne_s if the speed is
    unknown."""
    if not kmh or kmh <= 0:
        return params.airborne_s
    return min(params.air_max_s, params.air_base_s + params.air_kmh_s / kmh)


def mission_score(metrics: Mapping[str, int | float]) -> float:
    return round(sum(weight * float(metrics.get(name, 0)) for name, weight in MISSION_WEIGHTS.items()), 2)


def adapt_advisor_params(params: AdvisorParams, metrics: Mapping[str, int | float]) -> AdvisorParams:
    """Make a bounded, per-run adjustment toward the mission: every strip, most drafting, fewest hits."""
    pickups = metrics.get("strip_pickups", 0)
    drafting_s = metrics.get("drafting_s", 0.0)
    hits = metrics.get("hits", 0)
    capture = metrics.get("strip_capture_pct")
    missed_strips = capture < 85.0 if capture is not None else pickups < 8

    strip_delta = 0.05 if missed_strips else 0.0
    strip_value = min(5.0, max(3.0, params.strip_value + strip_delta))
    strip_reach_s = min(3.5, max(2.5, params.strip_reach_s + strip_delta * 0.4))
    # Chasing strips more eagerly must not cost hits: back off the eagerness when hits pile up.
    hold_delta = 0.05 if hits >= 3 else -0.02 if missed_strips else 0.0
    # Missed strips may mean the last-moment switch out of a trail was cut too fine.
    late_delta = 0.01 if missed_strips else -0.005

    if drafting_s < 2.5:
        trail_delta = 0.05
        join_delta = exit_delta = -0.02
    else:
        trail_delta = join_delta = exit_delta = 0.0

    return bound_advisor_params(
        replace(
            params,
            strip_value=strip_value,
            strip_reach_s=strip_reach_s,
            strip_switch_hold_s=params.strip_switch_hold_s + hold_delta,
            strip_late_switch_s=params.strip_late_switch_s + late_delta,
            early_trail_value=params.early_trail_value + trail_delta,
            trail_min_s=params.trail_min_s + join_delta,
            trail_exit_s=params.trail_exit_s + exit_delta,
        )
    )


def bound_advisor_params(params: AdvisorParams) -> AdvisorParams:
    """Keep tuned parameters within bounds that measured timings say are safe."""

    def bound(value: float, low: float, high: float) -> float:
        return min(high, max(low, value))

    strip_value = bound(params.strip_value, 3.0, 5.0)
    return replace(
        params,
        strip_value=strip_value,
        strip_reach_s=bound(params.strip_reach_s, 2.5, 3.5),
        # A long hold after a move blocks the next strip; a late switch out of a trail must still line up early
        # enough for a full pickup.
        strip_switch_hold_s=bound(params.strip_switch_hold_s, 0.2, 0.5),
        strip_late_switch_s=bound(params.strip_late_switch_s, 0.05, 0.15),
        trail_late_switch_s=None
        if params.trail_late_switch_s is None
        else bound(params.trail_late_switch_s, -params.strip_late_entry_s, 0.15),
        # From none, as for a cone, up to the margin every other exit from a rival car keeps.
        trail_rival_margin_s=None
        if params.trail_rival_margin_s is None
        else bound(params.trail_rival_margin_s, 0.0, params.rival_exit_margin_s),
        # From above the rival cars (26-29 px), which are jumped as a last resort, to well beyond the boat.
        ground_long_px=None if params.ground_long_px is None else bound(params.ground_long_px, 30.0, 60.0),
        # From the landing itself to long enough for the strip planner's lane change to still make a strip.
        vault_strip_margin_s=None
        if params.vault_strip_margin_s is None
        else bound(params.vault_strip_margin_s, 0.0, 0.5),
        # Around the owner's popups: passes from just before the landing to about 0.2 s after it.
        side_vault_s=None if params.side_vault_s is None else bound(params.side_vault_s, -0.05, 0.2),
        # Up to about the owner's second vault, well before the trail phase ends.
        opening_vault_s=None if params.opening_vault_s is None else bound(params.opening_vault_s, 0.0, 30.0),
        # From a single step of the advisor's looks up to the hold every other optional move keeps.
        trail_join_hold_s=None
        if params.trail_join_hold_s is None
        else bound(params.trail_join_hold_s, 0.3, params.min_hold_s),
        # Up to about the danger of a cone in the middle zone (mid_danger), per cone.
        ahead_cone_cost=None if params.ahead_cone_cost is None else bound(params.ahead_cone_cost, 0.0, 1.5),
        # The road has three lanes.
        trail_reach_lanes=int(bound(params.trail_reach_lanes, 1, 2)),
        # Below 1.5 steps it changes nothing; above half a second the key waits on reads that far ahead.
        strip_jump_commit_s=None
        if params.strip_jump_commit_s is None
        else bound(params.strip_jump_commit_s, 0.0, 0.5),
        # Kept below the strip value so a reachable strip always outranks a trail.
        early_trail_value=bound(params.early_trail_value, 1.5, strip_value - 0.5),
        trail_min_s=bound(params.trail_min_s, 0.8, 1.5),
        trail_exit_s=bound(params.trail_exit_s, 0.6, 1.2),
    )


# Length of the player's car in capture pixels: an obstacle is beside it until it has passed the rear.
PLAYER_LENGTH_PX = float(
    _columns(config.PLAYER_ZONE_X[1], config.LANE_CAPTURE_SIZE[0])
    - _columns(config.PLAYER_ZONE_X[0], config.LANE_CAPTURE_SIZE[0])
)
FERRY_START_KM = 1199.0
FERRY_END_KM = 1239.0
FERRY_AIR_CROSS_MARGIN_S = 0.15


def lane_danger(lane: LaneSummary, params: AdvisorParams = AdvisorParams()) -> float:
    weights = (params.near_danger, params.mid_danger, params.far_danger)
    return sum(weight * level for weight, level in zip(weights, lane.obstacle))


def time_to(gap: float | None, scroll_px_s: float | None) -> float:
    """Seconds until something `gap` capture pixels ahead reaches the front of the car."""
    if gap is None:
        return math.inf
    return max(0.0, gap) / (scroll_px_s or config.DEFAULT_SCROLL_PX_S)


def on_strip(view: LaneView, params: AdvisorParams = AdvisorParams()) -> bool:
    lane = view.player_lane
    return lane is not None and view.lanes[lane].strip_here >= params.strip_hold_level


def in_trail(view: LaneView, state: HudState | None, params: AdvisorParams = AdvisorParams()) -> bool:
    lane = view.player_lane
    trail_here = lane is not None and view.lanes[lane].trail_here >= params.trail_hold_level
    return bool(state is not None and state.drafting) or trail_here


def strip_within_reach(lane: LaneSummary, scroll_px_s: float | None, earliest_s: float, latest_s: float) -> bool:
    return lane.strip_here > 0.0 or earliest_s <= time_to(lane.strip_gap, scroll_px_s) <= latest_s


Window = tuple[float, float]  # (enter, leave): when an obstacle reaches the front of the car and clears its rear

# Send times for moves onto a strip are tried this far apart.
PLAN_TICK_S = 0.01


def _overlaps(windows: Sequence[Window], start: float, end: float) -> bool:
    return any(enter < end and leave > start for enter, leave in windows)


class _Sighting(NamedTuple):
    front: float  # gap to the front of the car
    rear: float  # gap at which it clears the rear of the car
    ratio: float  # closing speed as a fraction of the road's scroll speed
    measured: bool = False  # the closing speed comes from at least two looks, not a guess

    def moved(self, distance: float) -> _Sighting:
        return self._replace(front=self.front - distance, rear=self.rear - distance)

    @property
    def length(self) -> float:
        return self.rear - self.front - PLAYER_LENGTH_PX


class ObstacleTracker:
    """Remembers, per lane, when obstacles will be beside the player's car and how fast they close in.

    Cones and debris close at the road's scroll speed, but rival cars drive, so they close more slowly (the
    first telemetry run measured about 105 px/s for a rival against about 160 px/s for debris). Obstacles
    nearer than TEXT_CLEAR_X are not looked for, so the last sighting of each is kept until it has passed.
    """

    def __init__(
        self,
        lanes: int = config.LANE_COUNT,
        history: int = 3,
        min_closing_fraction: float = 0.25,
        hide_gap_px: float = 45.0,
        gap_tolerance_px: float = 3.0,
        appear_gap_px: float = 20.0,
        long_px: float = 18.0,
        rival_ratio: float = 0.8,
        pull_aside_px: float = 12.0,
        near_slack_px: float = 8.0,
    ) -> None:
        self.lanes = lanes
        self.history = history
        self.min_closing_fraction = min_closing_fraction
        self.hide_gap_px = hide_gap_px
        self.gap_tolerance_px = gap_tolerance_px
        self.appear_gap_px = appear_gap_px
        self.long_px = long_px
        self.rival_ratio = rival_ratio
        self.pull_aside_px = pull_aside_px
        self.near_slack_px = near_slack_px
        self.reset()

    def reset(self) -> None:
        self._scroll = config.DEFAULT_SCROLL_PX_S
        self._time = 0.0
        self._last: list[tuple[float, float] | None] = [None] * self.lanes
        self._samples: list[deque[float]] = [deque(maxlen=self.history) for _ in range(self.lanes)]
        # Per lane, as of the latest update: the nearest obstacle ahead and those passing the car. Out-of-sight
        # obstacles are moved on with the road's speed, which keeps them right while the car accelerates.
        self._ahead: list[_Sighting | None] = [None] * self.lanes
        self._passing: list[list[_Sighting]] = [[] for _ in range(self.lanes)]
        # The obstacles in sight behind the nearest one, as last seen: cones close at the road's speed, rival
        # cars at about rival_ratio of it.
        self._behind: list[list[_Sighting]] = [[] for _ in range(self.lanes)]

    def closing_speed(self, lane: int) -> float:
        samples = self._samples[lane]
        if len(samples) < 2:
            return self._scroll
        return float(np.clip(np.median(samples), self.min_closing_fraction * self._scroll, 1.5 * self._scroll))

    def update(self, view: LaneView, now: float) -> None:
        scroll = view.scroll_px_s or config.DEFAULT_SCROLL_PX_S
        elapsed_s = max(0.0, now - self._time)
        self._scroll, self._time = scroll, now
        for index, lane in enumerate(view.lanes):
            # Those seen behind the nearest obstacle last look, where the road has brought them since.
            seen_behind = [entry.moved(entry.ratio * scroll * elapsed_s) for entry in self._behind[index]]
            self._behind[index] = [
                _Sighting(gap, gap + length + PLAYER_LENGTH_PX, 1.0 if length <= self.long_px else self.rival_ratio)
                for gap, length in lane.obstacles[1:]
            ]
            passing = [entry.moved(entry.ratio * scroll * elapsed_s) for entry in self._passing[index]]
            gap = lane.obstacle_gap
            last = self._last[index]
            ahead = self._ahead[index]
            expected = None if last is None or ahead is None else last[0] - ahead.ratio * scroll * (now - last[1])
            # The nearest one in sight is the one seen behind the obstacle followed so far if it is where that one
            # is now and not where the followed one could be. Run 025540Z: cones 14 and 36 px ahead, then one 18 px
            # ahead was taken for the floating text and the second cone lost. 408 such hand-offs near the car in
            # 279 runs were lost or taken for the followed obstacle closing slowly. Only near the car, where the
            # hand-off keeps the followed one as passing: farther ahead, the followed one would be dropped, and a
            # rival car followed there is often seen twice (375 near-matches in the same runs).
            successor = (
                gap is not None
                and expected is not None
                and last is not None
                and last[0] <= self.hide_gap_px
                and abs(expected - gap) > self.near_slack_px
                and any(abs(entry.front - gap) <= self.near_slack_px for entry in seen_behind)
            )
            # A step within the gap tolerance is the same obstacle however slow the road: run 125747Z, the road
            # crawling at the start, a cone 2 px nearer at 8 px/s was taken for another and its ghost blocked the lane.
            continuing = (
                not successor
                and last is not None
                and gap is not None
                and gap <= last[0] + self.gap_tolerance_px
                and last[0] - gap <= max(2.0 * scroll * max(now - last[1], 1e-6), self.gap_tolerance_px)
            )
            if continuing and gap < self.appear_gap_px and expected is not None:
                # Nearer than the obstacle followed could have come since: the floating text in front of the car
                # (runs 012248Z and 012529Z, drafting close behind a rival car), not the rival.
                continuing = gap >= expected - self.near_slack_px
            # One seen behind that should now be out of sight right in front of the car or beside it is passing it.
            # Not one that should still be in sight farther ahead: 36 of 91 lost there in 279 runs were seen again.
            for entry in seen_behind:
                if (
                    entry.front < self.appear_gap_px
                    and entry.rear > 0.0
                    and not any(abs(other - entry.front) <= self.near_slack_px for other, _length in lane.obstacles)
                    and not self._pulled_aside(view, index, entry.front, entry.length)
                ):
                    passing.append(entry)
            if gap is not None and gap < self.appear_gap_px and not continuing and not successor:
                # Obstacles come into view far ahead and close in; one that appears right beside the floating
                # text is the text or its sparkle. Keep following whatever it hides, moved on with the road.
                self._passing[index] = [entry for entry in passing if entry.rear > 0.0]
                ahead = self._ahead[index]
                if ahead is not None and ahead.rear - ahead.ratio * scroll * elapsed_s > 0.0:
                    moved = ahead.moved(ahead.ratio * scroll * elapsed_s)
                    self._ahead[index] = moved
                    self._last[index] = (moved.front, now)
                else:
                    self._ahead[index] = self._last[index] = None
                continue
            if last is not None:
                last_gap, last_time = last
                elapsed = now - last_time
                rate = (last_gap - gap) / elapsed if gap is not None and elapsed > 0 else math.inf
                jumped = gap is not None and rate > 2.0 * scroll and last_gap - gap > self.gap_tolerance_px
                if successor or gap is None or gap > last_gap + self.gap_tolerance_px or jumped:
                    # The obstacle followed so far is no longer the nearest one in sight.
                    self._samples[index].clear()
                    ahead = self._ahead[index]
                    if ahead is not None:
                        moved = ahead.moved(ahead.ratio * scroll * elapsed)
                        # A look gap can carry an obstacle last seen beyond hide_gap_px out of sight beside the car.
                        hidden = last_gap <= self.hide_gap_px or (
                            elapsed <= 0.6 and moved.front <= self.hide_gap_px
                        )
                        if hidden and not self._pulled_aside(view, index, moved.front, ahead.length):
                            passing.append(moved)
                elif 0.03 <= elapsed <= 0.6:
                    self._samples[index].append(max(0.0, rate))
            self._passing[index] = [entry for entry in passing if entry.rear > 0.0]
            if gap is None:
                self._ahead[index] = self._last[index] = None
                continue
            ratio = self.closing_speed(index) / scroll
            measured = len(self._samples[index]) >= 2
            self._ahead[index] = _Sighting(gap, gap + lane.obstacle_length + PLAYER_LENGTH_PX, ratio, measured)
            self._last[index] = (gap, now)

    def _pulled_aside(self, view: LaneView, lane: int, gap: float, length: float) -> bool:
        """A rival car lost from sight near the car with one as long at about its gap in a lane beside it has
        changed lanes, rather than gone behind the floating text (18 of 19 such losses in 72 runs)."""
        if length <= self.long_px:
            return False
        return any(
            other > self.long_px and abs(other_gap - gap) <= self.pull_aside_px
            for side in (lane - 1, lane + 1)
            if 0 <= side < len(view.lanes)
            for other_gap, other in view.lanes[side].obstacles
        )

    def windows(self, lane: int) -> list[Window]:
        ahead = self._ahead[lane]
        entries = self._passing[lane] + ([ahead] if ahead is not None else []) + self._behind[lane]
        return [self._window(entry) for entry in entries]

    def rivals(self, lane: int) -> list[Window]:
        """Windows of the rival cars passing the car or nearest ahead in `lane` whose closing speed was measured."""
        ahead = self._ahead[lane]
        entries = self._passing[lane] + ([ahead] if ahead is not None else [])
        return [self._window(entry) for entry in entries if entry.measured and entry.length > self.long_px]

    def next_long_arrival(self, lane: int, when: float) -> float:
        """The front of the next long obstacle that has not passed the car by `when`."""
        ahead = self._ahead[lane]
        entries = self._passing[lane] + ([ahead] if ahead is not None else []) + self._behind[lane]
        windows = (self._window(entry) for entry in entries if entry.length > self.long_px)
        return min((enter for enter, leave in windows if leave > when), default=math.inf)

    def long_windows(self, lane: int) -> list[Window]:
        ahead = self._ahead[lane]
        entries = self._passing[lane] + ([ahead] if ahead is not None else []) + self._behind[lane]
        return [self._window(entry) for entry in entries if entry.length > self.long_px]

    def unmeasured_rival(self, lane: int) -> Window | None:
        """The window of the nearest obstacle ahead in `lane` if it is long enough to be a rival car but its closing
        speed is not measured yet; taken to close at the road's speed until then, it comes no sooner than that."""
        ahead = self._ahead[lane]
        if ahead is None or ahead.measured or ahead.length <= self.long_px:
            return None
        return self._window(ahead)

    def _window(self, entry: _Sighting) -> Window:
        speed = entry.ratio * self._scroll
        return self._time + entry.front / speed, self._time + entry.rear / speed

    def until(self, lane: int, when: float) -> float:
        """Seconds from `when` until an obstacle reaches the front of the car in `lane`; 0 while one is beside it."""
        return min((max(0.0, enter - when) for enter, leave in self.windows(lane) if leave > when), default=math.inf)

    def next_arrival(self, lane: int, when: float) -> float:
        """Seconds from `when` until the next obstacle not yet beside the car reaches its front in `lane`."""
        return min((enter - when for enter, _leave in self.windows(lane) if enter > when), default=math.inf)

    def blocked(self, lane: int, start: float, end: float) -> bool:
        """True if an obstacle is beside the car in `lane` at any moment between `start` and `end`."""
        return any(enter < end and leave > start for enter, leave in self.windows(lane))

    def pass_time(self, lane: int) -> float:
        """Seconds the nearest obstacle ahead in `lane` takes to pass the car from its front to its rear."""
        ahead = self._ahead[lane]
        return 0.0 if ahead is None else (ahead.rear - ahead.front) / (ahead.ratio * self._scroll)

    def length(self, lane: int) -> float:
        """Length in pixels of the nearest obstacle ahead in `lane`; 0 if there is none."""
        ahead = self._ahead[lane]
        return 0.0 if ahead is None else ahead.length


class _ManualTrail(NamedTuple):
    home: int
    target: int
    clears_at: float
    entered: bool = False
    first_jump_at: float | None = None


class StrategyAdvisor:
    """Chooses an action from the lane view using the strategy rules below.

    1. Strips come first. Line up for the soonest strip in sight that the car can ride in full, even from a
       trail beside it. Moves are timed against when obstacles are beside the car in every lane on the way:
       a lane change clears the lane being left about leave_lane_s after its key reaches the game, and is hit
       in the lane being entered by anything still beside the car about enter_lane_s after it. A move across
       two lanes goes through a gap in the middle lane, with the second key sequence_gap_s after the first.
       Cones before a strip in its lane are jumped, landing before the strip, when that beats dodging them.
    2. Ride a strip until its end has passed the car (strip_clear_s), even when its timing comes only from
       earlier looks, and only then jump or change lane. Jump the cone after a strip at the last safe moment,
       timing the key within the step; that jump may follow the lane key onto the strip by sequence_gap_s.
    3. From a rival car's trail, switch to a strip as late as still lines the car up just before it (later still
       from a trail in the middle lane on the way across two lanes). On the way to a strip a single lane change
       from a trail beside its lane, draft that trail first when that gives at least detour_draft_s of drafting
       before the late switch; a strip two lane changes from the trail, or a trail mostly beside the strip, comes
       first. With no strip to line up for, join a safe trail and draft it until the last safe moment.
       With trail_reach_lanes 2, a trail two lane changes from the strip is drafted on the way to it as well, and
       a car in an edge lane with no trail beside it steps into a free middle lane toward one in the far edge lane.
       With trail_cone_jump, a cone in the trail before such a late switch is jumped at the last safe moment rather
       than left for the strip's lane early, if the switch from the landing still lines the car up for the strip.
       With trail_stay_jump and no strip to line up for, a cone coming next in the trail is jumped from it rather
       than left: the car lands in the trail if that leaves room for a last-moment dodge, or else leaves it in the
       air for a neighbour clear past the landing.
    4. Leave a lane before reaching an obstacle, moving to a free neighbour. On a strip, lined up for one, or in
       a trail, leave only at the last safe moment (with trail_stay_jump, a trail only for what cannot be jumped).
       Behind an obstacle too long to jump (a rival car), leave early whatever the lane holds. Prefer a lane
       change to a jump; when no neighbour is free, cross the middle lane
       to the far edge lane if there is time, or else jump at the look nearest the middle of the window in which
       the car is in the air as the obstacle arrives and lands after it has passed. A cone too close for an
       ordinary dodge is jumped, unless a move onto a strip still takes the car out of the lane in time.
       With cornered_exit, a car cornered behind a rival car hops into a neighbouring lane ahead of a cone there
       at the last look that still can, jumping the cone at least sequence_gap_s after the lane key; a timed jump
       is timed from this look when its key is due within strip_jump_commit_s, if set.
       With steady_lanes, use the trail-stay jump planner in any lane before an early dodge or two-lane crossing
       when no strip needs a switch; necessary escapes still use the ordinary rules.
    5. With nothing else to do, move toward the lane where the next strip most likely appears. With
       ahead_cone_cost set, every cone in sight ahead in a lane counts against it whenever lanes are compared, a
       trail is joined where fewest come, and failing all else the car moves to a free neighbour with fewer of
       them that scores switch_margin better, never away from the lane where the next strip most likely appears.
       With steady_lanes, omit moves for unseen predicted strips or cone counts alone and move to the middle if
       no plan takes priority. A safe trail appearing after that move can be joined without an extra optional hold.
    6. Failing that, vault a rival car as it passes in a neighbouring lane: jump, cross over it in the air and
       back, landing in the car's own lane. Only above vault_min_kmh, never downhill (a jump cuts the downhill
       recharge short) or with a strip in sight (with vault_strip_margin_s set, a strip only rules out the vaults
       it is in the way of), and only where the car lands clear even if a lane key is lost in the air. A jump
       made anyway, to clear an obstacle, vaults a rival car beside the car in the air as well (air_vault): a lane
       key into the rival's lane soon after the jump key and one back before the landing, unless that costs a
       strip the car could ride.
       With side_vault_s set, first try a side vault: jump without a lane key, timed for a rival car passing in
       a neighbouring lane to stop overlapping the car just after the landing, as the owner's VAULTED popups came.
       The car's own lane has to stay clear, no strip in it may be jumped, and a strip being lined up for has to
       stay within reach of moves made after the landing. A cone jump that has to be made anyway is timed for
       such a pass too, within its window of clean jumps. With opening_vault_s as well, early in the run a cone
       the car would dodge is jumped instead if that jump can be timed for such a pass.
    7. Press nothing while a lane change is still under way or the car is in the air, other than a vault's keys.
       With manual_vault, a player sends a vault's keys by hand and the advisor only steers onto strips in the air.

    Never jump while riding a strip, including as a last resort. After full pickup, attempt an immediate jump
    if the usual lead is unavailable but at least half the rise time remains. Otherwise escape into a clear
    neighbour when possible; stay grounded rather than clipping the strip even if a hit cannot be avoided.
    """

    def __init__(self, params: AdvisorParams = AdvisorParams()) -> None:
        self.params = params
        self.obstacles = ObstacleTracker()
        self.reset()

    def reset(self) -> None:
        self.obstacles.reset()
        # Why each post-strip vault chance was taken or not, counted per run (see _single_post_strip_vault).
        self.vault_checks: dict[str, int] = {}
        self._opening_vaults = 0
        self._last_move_at: float | None = None
        self._last_center_at: float | None = None
        self._last_direction = 0
        self._last_key_at: float | None = None
        self._last_jump_at: float | None = None
        self._pending: tuple[int, float] | None = None
        self._transit: tuple[int, float] | None = None  # (far lane, when the crossing started)
        self._last_act_at: float | None = None
        self._intervals: deque[float] = deque(maxlen=9)
        self._strip_beside: tuple[bool, ...] = ()
        self._last_strip_lane: int | None = None
        self._last_strip_at: float | None = None
        self._strip_seen = False  # a strip has been in sight this run
        # Per lane, [front, end, looks]: when each strip in sight reaches the front of the car and when its end
        # passes it, kept while the strip passes beside the car, where it is hard to see.
        self._strip_times: list[list[list[float]]] = [[] for _ in range(config.LANE_COUNT)]
        self._rival_jump_strip: tuple[int, list[float]] | None = None
        # Scroll speed at the last look, which sets how long a strip takes to clear the car.
        self._strip_scroll = config.DEFAULT_SCROLL_PX_S
        # The rest of a crossing of the middle lane onto a strip: (middle lane, strip lane, when to send the key).
        self._crossing: tuple[int, int, float] | None = None
        # A vault under way: (home lane, rival's lane, when the jump key is sent, lane keys sent since, when to send
        # the key back, and for an air vault when the car is out of the rival's lane: see _vault_safe).
        self._vault: tuple[int, int, float, int, float, float | None] | None = None
        self._strip_vault_jump: float | None = None
        self._side_jump = False  # the key decided at this look is a side vault's jump (see _side_vault)
        self._opening_cone: float | None = None  # when the cone an opening vault keeps the car in its lane for arrives
        # A hop under way (see _hop_exit): (lane moved into, when its key was sent), until its jump key is sent.
        self._hop: tuple[int, float] | None = None
        # The lane and rival car of the last air trail, for the hop out of it (see _air_trail).
        self._air_trailed: tuple[int, float] | None = None
        self._air_trail_after_strip = False
        self._last_pickup: tuple[int, float] | None = None
        self._manual_trail: _ManualTrail | None = None
        self._manual_jump_until: float | None = None
        self._manual_yield_until: float | None = None
        self._step_s = self.params.step_s
        self._manual_strip_after: float | None = None
        self._saw_downhill = False
        self._downhill_finished = False
        # A trail stay jump that leaves the trail in the air (see _trail_stay): (trail lane, lane to move into, when
        # to send the key, when the jump key was sent); and the trail lane and when the cone a trail stay holds the
        # car in it for arrives.
        self._trail_exit: tuple[int, int, float, float] | None = None
        self._trail_exit_strict = False
        self._trail_held: tuple[int, float] | None = None
        self._trail_cone_exit: tuple[int, float] | None = None
        self._state: HudState | None = None  # the HUD last read
        # The game clock (see _game_clock): the usual clock less run time, the game's lag behind it in a freeze, the
        # run time last read and the time last planned by.
        self._lag_base: float | None = None
        self._stall_s = 0.0
        self._last_run_s: float | None = None
        self._clock_at: float | None = None
        self._current_lane: int | None = None
        self._kmh: float | None = None  # the speed last read off the HUD, which sets how long a jump lasts
        self.press_delay_s = 0.0
        self.key_gap_s: float | None = None
        self.observation_delay_s: float | None = None
        self._manual_actions: Sequence[int] = ()
        self.fast_actions: tuple[int, ...] = ()
        self.fast_gap_s = 0.005
        self.fast_jump_gap_s: float | None = None
        self._before_action: tuple[float | None, float | None] = (None, None)
        self.note: str | None = None
        if not hasattr(self, "strip_transitions"):
            # Counts of (strip lane -> next strip lane), seeded from 258 recorded runs and updated as strips pass.
            self.strip_transitions = [[22.0, 45.0, 33.0], [67.0, 13.0, 20.0], [25.0, 75.0, 0.0]]

    def _note_strips(self, view: LaneView, now: float) -> None:
        beside = tuple(lane.strip_here >= self.params.strip_hold_level for lane in view.lanes)
        if any(beside) or any(lane.strip_gap is not None for lane in view.lanes):
            self._strip_seen = True
        before = self._strip_beside or (False,) * len(beside)
        for index, (is_on, was_on) in enumerate(zip(beside, before)):
            if not is_on or was_on:
                continue
            same = index == self._last_strip_lane and self._last_strip_at is not None and now - self._last_strip_at < 0.8
            if self._last_strip_lane is not None and not same and len(self.strip_transitions) == len(beside):
                self.strip_transitions[self._last_strip_lane][index] += 1.0
            self._last_strip_lane, self._last_strip_at = index, now
        self._strip_beside = beside

    def _note_strip_times(self, view: LaneView, now: float) -> None:
        """Remember when each strip in sight reaches the car and when its end has passed the front of the car."""
        self._strip_scroll = view.scroll_px_s or config.DEFAULT_SCROLL_PX_S
        clear = self._strip_clear_s()
        while len(self._strip_times) < len(view.lanes):
            self._strip_times.append([])
        for index, lane in enumerate(view.lanes):
            seen: list[float] | None = None
            if lane.strip_gap is not None:
                front = now + time_to(lane.strip_gap, view.scroll_px_s)
                end = front + self._ride(lane, view.scroll_px_s)
                # The strip in sight is the nearest one ahead, so any other still due well after now is this one
                # as well, timed at an older scroll speed: while the car speeds up, each look times it earlier.
                due = [entry for entry in self._strip_times[index] if entry[0] > now + 0.15]
                seen = next((entry for entry in self._strip_times[index] if abs(entry[1] - end) < 0.15), None)
                if seen is None and due:
                    seen = min(due, key=lambda entry: abs(entry[1] - end))
                    seen[0] = front
                if seen is None:
                    seen = [front, end, 0.0]
                    self._strip_times[index].append(seen)
                stale = {id(entry) for entry in due if entry is not seen}
                self._strip_times[index] = [entry for entry in self._strip_times[index] if id(entry) not in stale]
                # Once its front has passed the near edge of the view, the strip only seems to arrive later.
                seen[:] = [min(seen[0], front) if seen[2] else front, end, seen[2] + 1.0]
            # A strip seen only once and gone at the next look was not one.
            self._strip_times[index] = sorted(
                entry
                for entry in self._strip_times[index]
                if now <= entry[1] + clear + 0.5 and (entry[2] >= 2.0 or entry is seen)
            )

    def predicted_strip_lane(self) -> int | None:
        """The lane closest on average to where the next strip will appear, given the last one."""
        if self._last_strip_lane is None:
            return None
        counts = self.strip_transitions[self._last_strip_lane]
        lanes = range(len(counts))
        return min(lanes, key=lambda lane: (sum(c * abs(lane - k) for k, c in enumerate(counts)), abs(lane - 1)))

    def act(
        self, view: LaneView, state: HudState | None, now: float, manual_actions: Sequence[int] = ()
    ) -> int:
        # How long after this look the environment should send the key, to time it within a step; the shorter
        # gap it may keep after the previous key for a key of a planned sequence; and a note for the telemetry.
        self.press_delay_s = 0.0
        self.key_gap_s = None
        self.observation_delay_s = None
        self.note = None
        self._side_jump = False
        self.fast_actions = ()
        self.fast_gap_s = 0.005
        self.fast_jump_gap_s = None
        self._manual_actions = manual_actions
        if manual_actions:
            self._last_center_at = None
        now = self._game_clock(state, now)
        only = self.params.strip_trail_only
        if (self.params.manual_trail_assist or only) and manual_actions:
            self._last_key_at = now
            if JUMP in manual_actions:
                self._last_jump_at = now
            if any(action in (MOVE_UP, MOVE_DOWN) for action in manual_actions):
                self._pending = self._crossing = self._vault = None
        if only and manual_actions:
            # The player's vault is a jump and lane keys in the air: keep out of the way until it has landed.
            params = self.params
            lasts = params.lane_change_s
            if self._last_jump_at is not None:
                lasts = max(lasts, self._last_jump_at + self._air_s() - now)
            self._manual_yield_until = max(self._manual_yield_until or now, now + lasts + params.rival_exit_margin_s)
            self._pending = self._crossing = self._transit = None
            moves = [action for action in manual_actions if action in (MOVE_UP, MOVE_DOWN)]
            if moves:
                # Optional moves such as centering hold off the player's lane choice as they would their own.
                self._last_move_at = now
                self._last_direction = -1 if moves[-1] == MOVE_UP else 1
        self._before_action = (self._last_key_at, self._last_jump_at)
        self._hold_jumps = False
        self._strip_jump_due = math.inf
        action = self._decide(view, state, now)
        if action == JUMP and self._hold_jumps and self._strip_jump_clash(now):
            # A strip in sight in another lane: a jump that would still be in the air or re-arming when the jump
            # over the obstacle after that strip, in its lane, is due is not sent.
            self._last_key_at, self._last_jump_at = self._before_action
            self.press_delay_s = 0.0
            self.note = "strip lane: jump held"
            action = STAY
        if (
            action == JUMP
            and self._vault is None
            and self._trail_exit is None
            and not self._side_jump
            and not self.params.manual_vault
            and not only
        ):
            self._vault_on_jump(view, state, now)
        return action

    def cancel_manual_overlap(self) -> None:
        """Discard an unsent plan after a manual key arrived while it was waiting."""
        trail = self._manual_trail
        if (
            trail is not None and trail.first_jump_at is not None
            and trail.first_jump_at == self._last_jump_at and trail.first_jump_at != self._before_action[1]
        ):
            self._manual_trail = trail._replace(first_jump_at=None)
        self._last_key_at, self._last_jump_at = self._before_action
        self._last_center_at = None
        self._pending = self._crossing = self._vault = self._transit = self._trail_exit = None
        self._manual_jump_until = None

    def _game_clock(self, state: HudState | None, now: float) -> float:
        """The time the advisor plans by: `now`, less however far the game has fallen behind the clock in a freeze.

        The game sometimes freezes for most of a second and then catches up (run 223510Z at 119.5 s: 0.79 s went by
        while the HUD's run time moved 0.12 s, then 0.37 s in the next 0.13 s). Hits followed within half a second
        in 5 of the 9 freezes of the 40 runs of 4 Dec 2026, as obstacles out of sight, strips and the car's own jump
        were all moved on by the clock rather than by the game. While the clock less the run time stays within
        freeze_tolerance_s of its usual offset, which follows slow drift, the clock is kept as it is."""
        run = None if state is None else state.run_time_s
        # A run time the same as at the last look tells nothing (20 of 9,715 looks of 4 Dec 2026); even in a freeze
        # it moved on 0.04-0.29 s.
        if run is not None and run != self._last_run_s:
            lag = now - run
            if self._lag_base is None or (self._last_run_s is not None and run < self._last_run_s - 1.0):
                self._lag_base, self._stall_s = lag, 0.0
            else:
                excess = lag - self._lag_base
                tolerance = self.params.freeze_tolerance_s
                if excess > tolerance:
                    self._stall_s = excess
                elif excess < -tolerance:
                    self._lag_base, self._stall_s = lag, 0.0
                else:
                    self._lag_base += 0.1 * excess
                    self._stall_s = 0.0
            self._last_run_s = run
        clock = now - self._stall_s
        if self._clock_at is not None:
            clock = max(clock, self._clock_at)
        self._clock_at = clock
        return clock

    def _decide(self, view: LaneView, state: HudState | None, now: float) -> int:
        params = self.params
        if state is not None:
            if state.downhill:
                self._saw_downhill = True
            elif self._saw_downhill:
                self._downhill_finished = True
        if (
            state is not None and self._state is not None and view.player_lane is not None
            and state.chain > self._state.chain
        ):
            self._last_pickup = (view.player_lane, now)
        self._state = state
        if state is not None and state.velocity_kmh:
            self._kmh = state.velocity_kmh
        self.obstacles.update(view, now)
        self._note_strips(view, now)
        self._note_strip_times(view, now)
        step_s = self._step_interval(now)
        self._step_s = step_s
        current = view.player_lane
        self._current_lane = current
        if current is None:
            return STAY
        only = params.strip_trail_only
        strip_jump = self._strip_lane_jump(view, current, now, step_s) if only else None
        if strip_jump == JUMP:
            return JUMP
        self._hold_jumps = strip_jump is not None
        if only and self._manual_yield_until is not None:
            if now < self._manual_yield_until:
                self.note = "player's keys"
                return self._yield_jump(current, now, step_s)
            self._manual_yield_until = None
        if params.manual_trail_assist and not only:
            assist = self._manual_trail_action(view, current, now, step_s)
            if assist is not None:
                return assist
        strip_focus = self._manual_strip_after is not None
        if (
            params.early_post_strip_jump and params.manual_vault and not params.single_strip_vault
            and not strip_focus and not only
        ):
            jump = self._post_strip_rival_jump(view, current, now, step_s)
            if jump is not None:
                return jump
        if params.auto_double_trail and not strip_focus:
            auto = self._auto_trail_jump(view, state, current, now, step_s)
            if auto is not None:
                return auto
        crossing = self._cross(current, now, step_s)
        if crossing is not None:
            return crossing
        hop = self._hop_jump(current, now, step_s)
        if hop is not None:
            return hop
        air = self._air_key(current, now, step_s)
        if air is not None:
            return air
        out = self._trail_air_exit(view, current, now, step_s)
        if out is not None:
            return out
        if self._busy(current, now):
            steer = self._air_steer(view, current, now, step_s)
            if steer is not None:
                return steer
            trail = None if strip_focus or only else self._air_trail(view, current, now, step_s)
            if trail is not None:
                return trail
            return self._landing_jump(view, current, now, step_s)
        lanes = view.lanes
        speed = view.scroll_px_s
        wait = self._wait(now)
        press = now + wait + params.input_latency_s
        until = [self.obstacles.until(index, press) for index in range(len(lanes))]
        # One already beside the car without a hit is being cleared; plan for the one after it.
        until[current] = self.obstacles.next_arrival(current, press)
        danger = [lane_danger(lane, params) for lane in lanes]
        trail_phase = not strip_focus and self._trail_phase(state)
        trails_matter = not strip_focus and (trail_phase or sum(danger) < params.pressure_limit)
        scores = [
            self._score(index, current, lanes[index], danger[index], trails_matter, trail_phase)
            for index in range(len(lanes))
        ]
        neighbours = [index for index in (current - 1, current + 1) if 0 <= index < len(lanes)]
        # A free neighbour stays clear for as long as the car looks ahead to dodge, so it is not left again at
        # once. Failing that, one whose obstacle comes clearly later still buys time.
        early = params.lane_change_s + params.early_dodge_s + step_s
        clear_for = max(params.exit_clear_s, early)
        free = [index for index in neighbours if not self.obstacles.blocked(index, press, press + clear_for)]
        later = [
            index
            for index in neighbours
            if not self.obstacles.blocked(index, press, press + params.exit_clear_s)
            and until[index] >= until[current] + params.better_lane_s
            and (self._short(index) or not self._short(current))  # never trade a cone for a rival car
        ]
        # A strip ahead in the car's lane that it can ride in full from where it is, jumping any cones before it.
        lined_up = self._strip_ahead(current, lanes[current], speed, now, press)
        coming = lined_up and time_to(lanes[current].strip_gap, speed) > wait + params.input_latency_s
        # A key that takes the car off the strip it is on waits until the strip has passed.
        clear_at = self._strip_clear_at(current, press, press)
        start = wait if clear_at is None else max(wait, clear_at - params.input_latency_s - now)
        riding = on_strip(view, params) or lined_up or clear_at is not None
        if not strip_focus and self._quick_cross_enabled(state) and not riding and self._transit is None:
            quick_trail = self._quick_trail_strip(view, state, current, now, step_s)
            if quick_trail is not None:
                return quick_trail
        if params.strip_vault and not strip_focus and not riding and self._transit is None and not only:
            action = self._post_strip_vault(view, state, current, now, step_s)
            if action is not None:
                return action
        # Lined up behind a rival's trail: draft it until the last safe moment as well.
        drafting = not strip_focus and (
            in_trail(view, state, params) or (trails_matter and lanes[current].trail >= params.trail_hold_level)
        )
        holding = riding or drafting
        # Holding on until the last moment only pays when a jump is the fallback; a rival car is too long to
        # jump, and landing between two cones in a chain leaves no time for the second.
        jumpable = self._jumpable(current, press)

        if self._transit is not None and now - self._transit[1] > params.key_cooldown_s + 3 * step_s:
            self._transit = None

        # The next look is a step away, so act on this one if waiting for it would be too late.
        late = holding and jumpable
        margin = params.late_dodge_margin_s if late else params.early_dodge_s
        if riding and not jumpable:
            # Stay on the strip to its end and dodge at the last moment, if a neighbour stays clear for it.
            strip_margin = max(params.strip_dodge_margin_s, 0.18) if only else params.strip_dodge_margin_s
            settle = params.lane_change_s + strip_margin + step_s
            arrive = press + max(0.0, until[current] - settle)
            if any(not self.obstacles.blocked(index, arrive, arrive + settle + params.exit_clear_s) for index in neighbours):
                margin = strip_margin
        horizon = params.lane_change_s + margin + step_s
        # Strips and trails only: a rival car's trail is drafted until the last safe dodge into a neighbour
        # projected clear for it then, as on a strip; boxed in, it is left as early as before.
        late_draft = False
        if only and drafting and not riding and not jumpable:
            late_margin = params.late_dodge_margin_s + params.rival_exit_margin_s
            late_horizon = params.lane_change_s + late_margin + step_s
            exit_press = press + max(0.0, until[current] - late_horizon)
            if any(not self.obstacles.blocked(index, exit_press, exit_press + clear_for) for index in neighbours):
                late_draft = True
                horizon = late_horizon
        trails: list[int] = []
        if trail_phase:
            trails = [
                index
                for index in neighbours
                if max(lanes[index].trail, lanes[index].trail_here) >= params.trail_hold_level
                and until[index] >= params.lane_change_s + params.trail_min_s
                and not self._two_lane_exit(index, lanes, speed)
            ]
        # On the way to a strip, draft a trail beside its lane first if a late switch back still lines the car up.
        detour = None
        if (
            not strip_focus and trail_phase and not drafting and not on_strip(view, params)
            and clear_at is None and self._transit is None
        ):
            detour = self._trail_detour(current, lanes, speed, now, wait, press, until)
        # Drafting with a cone in the trail before a strip in another lane: jump the cone and switch late instead.
        hold_jump = (
            params.trail_cone_jump
            and not strip_focus
            and drafting
            and self._short(current)
            and not riding
            and self._transit is None
            and self._trail_cone_jump(current, lanes, speed, now, wait, start, until)
        )
        # A jump off a strip may follow a lane key by sequence_gap_s, as the lane change ends: onto a short strip with
        # a cone close behind it, the key cooldown would hold the jump back until too late (run 025351Z).
        quick = self._wait(now, params.sequence_gap_s)
        quick_press = now + quick + params.input_latency_s
        lead = self.obstacles.next_arrival(current, quick_press)
        jump_off = riding and self._short(current) and self._jumpable(current, quick_press)
        trailed = self._air_trailed
        if trailed is not None and now >= trailed[1]:
            self._air_trailed = trailed = None
        if trailed is not None and trailed[0] == current and params.cornered_exit and not riding:
            if params.trail_jump_exit and self._air_trail_after_strip and self._transit is None and not only:
                action = self._rival_trail_jump(view, current, now, step_s, scores)
                if action is not None:
                    return action
            # Out of an air trail, the hop over a cone beside its rival car is due before the rival is close enough
            # for the rules below (see _air_trail); it follows the air keys by sequence_gap_s.
            hop = self._hop_exit(current, until, None, now, self._wait(now, params.sequence_gap_s), step_s, scores)
            if hop is not None:
                self._air_trailed = None
                self.key_gap_s = params.sequence_gap_s
                return hop
        if until[current] <= horizon or (jump_off and lead <= horizon):
            strip_jump_blocked = False
            if detour is not None:
                return self._move(current, detour, now, wait)
            if jump_off:
                # Ride the strip to its end and jump the obstacle after it at the last safe moment; a cone before
                # a strip the car is lined up for is jumped as well.
                clear = self._strip_clear_at(current, quick_press, quick_press + lead)
                known_end = not on_strip(view, params) or clear is not None
                if known_end and (clear is None or clear <= quick_press + lead - params.jump_rise_s / 2 + 1e-9):
                    action = self._jump_after_strip(lead, now, quick, step_s, clear)
                    blocked = action == STAY and self.note == "strip hold: jump blocked"
                    if action == JUMP and self.press_delay_s < wait:
                        self.key_gap_s = params.sequence_gap_s
                    if action == JUMP and not strip_focus and not only:
                        if params.single_strip_vault:
                            self._single_post_strip_vault(view, state, current, now, clear)
                        elif params.quick_strip_keys:
                            self._quick_post_strip_vault(view, state, current, now)
                    elif action == JUMP and only and (
                        params.strip_vault_from_km is not None or params.strip_vault_opening_km is not None
                    ):
                        self._single_post_strip_vault(view, state, current, now, clear)
                    if not blocked:
                        return action
                    # Blocked after all (the clearance or the obstacle's own length leaves too little rise time):
                    # escape as for a strip whose end is too close, below, rather than holding into the obstacle.
                    self.note = "strip hold: jump blocked, escape"
                if only and riding and self._short(current) and self._jumpable(current, quick_press):
                    escape_horizon = params.lane_change_s + params.late_dodge_margin_s + step_s
                    if not any(
                        not self.obstacles.blocked(index, press, press + escape_horizon) for index in neighbours
                    ):
                        action = self._jump_after_strip(lead, now, quick, step_s, None, emergency=True)
                        if action == JUMP:
                            self.note = "strip emergency jump"
                            return action
                strip_jump_blocked = True
                if until[current] > params.lane_change_s + params.strip_dodge_margin_s + step_s:
                    return STAY
            if hold_jump:
                # Stay in the trail over the cone; the strip plan switches late from there, in the air or landed.
                action = self._jump_after_strip(until[current], now, wait, step_s, None)
                if action == JUMP and self._last_jump_at is not None:
                    self._trail_cone_exit = (current, self._last_jump_at)
                    self.note = "trail cone jump"
                return action
            plan = self._strip_plan(current, lanes, speed, now, start, latest=drafting)
            held = self._trail_held is not None and self._trail_held[0] == current and self._trail_held[1] > now
            stay_jump = params.steady_lanes or (params.trail_stay_jump and (drafting or held))
            if plan is None and stay_jump and not riding:
                # The same landing and escape checks let steady lanes jump outside a trail as well.
                stay = self._trail_stay(current, until, now, wait, step_s, scores)
                if stay is not None:
                    return stay
            if until[current] < params.lane_change_s and self._short(current):
                # Too late for an ordinary dodge, but the car is out of its lane leave_lane_s after a key reaches
                # the game: a strip plan that leaves in time with its key due before the next look still beats
                # jumping, which leaves no time for the strip. Otherwise only a jump clears the cone now.
                if plan is not None and plan[0] < step_s:
                    return self._follow(plan, current, now, wait, step_s, trails)
                sides = neighbours if strip_jump_blocked else []
                return self._evade(current, until[current], sides, until, press, now, wait, step_s, scores)
            if self._transit is not None:
                # The second key of a crossing to the far edge lane follows the first by sequence_gap_s.
                target = self._transit[0]
                seq_wait = self._wait(now, params.sequence_gap_s)
                seq_press = now + seq_wait + params.input_latency_s
                settle = params.lane_change_s + params.late_dodge_margin_s + step_s
                if abs(target - current) == 1 and not self.obstacles.blocked(target, seq_press, seq_press + settle):
                    self._transit = None
                    self.key_gap_s = params.sequence_gap_s
                    return self._move(current, target, now, seq_wait)
            deferred = plan is not None and plan[0] >= step_s
            if params.cornered_exit and (deferred or (plan is None and not (free or later))):
                # Cornered behind a rival car: hop over a cone beside it while that is still possible.
                hop = self._hop_exit(current, until, plan, now, wait, step_s, scores)
                if hop is not None:
                    return hop
            if plan is not None:
                # Moving onto a strip both clears this obstacle and collects the strip; the plan leaves in time.
                return self._follow(plan, current, now, wait, step_s, trails)
            opening = None if riding or strip_focus or only else self._opening_vault(
                current, until, press, now, wait, step_s, scores
            )
            if opening is not None:
                return opening
            if free or later:
                target = max(free or later, key=lambda index: scores[index])
                # Off a strip, the car is out of its lane leave_lane_s after the key: wait for the strip to pass
                # when that still leaves strip_exit_margin_s before the obstacle (run 132025Z clipped the strip).
                if clear_at is not None and start > wait and (
                    now + start + params.input_latency_s + params.leave_lane_s + params.strip_exit_margin_s
                    <= press + until[current]
                ):
                    return STAY if start >= step_s else self._move(current, target, now, wait, delay=start)
                return self._move(current, target, now, wait)
            far = self._through_middle(current, len(lanes), press, step_s)
            if far is not None:
                self._transit = (far, now)
                return self._move(current, (current + far) // 2, now, wait)
            return self._evade(current, until[current], neighbours, until, press, now, wait, step_s, scores)

        if detour is not None:
            return self._move(current, detour, now, wait)
        side = None if strip_focus or only else self._side_vault(view, state, current, now, wait, start, step_s)
        if side is not None:
            return side
        if coming:
            return STAY
        # Strips come first, even over a trail beside them: line up for the next one the car can ride in full,
        # and from a trail, as late as still lines it up just before the strip.
        plan = self._strip_plan(current, lanes, speed, now, start, latest=drafting)
        if plan is not None and not hold_jump:
            return self._follow(plan, current, now, wait, step_s, trails)
        if riding:
            return STAY
        if strip_focus:
            self.note = "manual trail: next strip"
            return STAY
        if drafting:
            # A rival car is too long to jump: take the first safe way out of its trail before it is cornered.
            if not jumpable and until[current] <= params.trail_exit_s and free and not late_draft:
                return self._move(current, max(free, key=lambda index: scores[index]), now, wait)
            return STAY
        cone_trail = self._trail_cone_entry(current, lanes, speed, now, wait, press, step_s, scores)
        if cone_trail is not None:
            return self._move(current, cone_trail, now, wait)
        # Then draft behind a rival car in a neighbouring lane while it is still a while off; counting the cones
        # ahead, the one in the lane that scores best.
        if params.ahead_cone_cost is not None:
            trail = max(trails, key=lambda index: scores[index]) if trails else None
        else:
            trail = max(trails, key=lambda index: max(lanes[index].trail, lanes[index].trail_here)) if trails else None
        hold = None if params.steady_lanes and not params.quick_trail_crossing else params.trail_join_hold_s
        if trail is not None:
            centered = (
                params.steady_lanes
                and current == len(lanes) // 2
                and self._last_center_at is not None
                and self._last_center_at == self._last_move_at
            )
            if centered or (
                self._may_switch(current, trail, now, 0.0, reversal=False) if only
                else self._may_switch(current, trail, now, hold, reversal=hold is None)
            ):
                return self._move(current, trail, now, wait)
        elif trail_phase:
            # A trail in the far edge lane: step into the middle lane first, to join it from there.
            middle = self._far_trail_step(current, lanes, until, press)
            if middle is not None and self._two_lane_exit(2 - current, lanes, speed):
                middle = None
            if middle is not None and (
                only or self._may_switch(current, middle, now, hold, reversal=hold is None)
            ):
                return self._move(current, middle, now, wait)
        if only:
            # No middle-lane preference: hold the lane, and the trail's lane once in it, until a strip calls.
            return STAY
        if params.steady_lanes:
            middle = len(lanes) // 2
            if trail is None and current != middle:
                step = current + (1 if middle > current else -1)
                if step in free and self._may_switch(current, step, now):
                    action = self._move(current, step, now, wait)
                    self._last_center_at = self._last_move_at
                    return action
            if only:
                return STAY
            return self._vault_start(view, state, current, now, wait, step_s)
        # Nothing in sight: move toward where the next strip most likely appears, as strips are seen only ~1.3 s
        # ahead. Not while a trail is on offer, and only into a lane that stays free.
        predicted = self.predicted_strip_lane()
        if trail is None and predicted is not None and predicted != current and not lanes[current].trail_here:
            step = current + (1 if predicted > current else -1)
            if step in free and until[step] >= params.strip_reach_s:
                return self._strip_move(current, step, now, wait)
        clearer = self._clearer_lane(current, lanes, free, scores, predicted)
        if clearer is not None and self._may_switch(current, clearer, now):
            return self._move(current, clearer, now, wait)
        if only:
            return STAY
        return self._vault_start(view, state, current, now, wait, step_s)

    def _strip_move(self, current: int, step: int, now: float, wait: float) -> int:
        if not self._may_switch(current, step, now, self.params.strip_switch_hold_s, reversal=False):
            return STAY
        return self._move(current, step, now, wait)

    def _ride(self, lane: LaneSummary, speed: float | None) -> float:
        """Seconds from the front of the nearest strip ahead in `lane` reaching the car until its end does."""
        if lane.strip_length:
            return lane.strip_length / (speed or config.DEFAULT_SCROLL_PX_S)
        return self.params.strip_pass_s

    def _strip_clear_s(self, scroll: float | None = None) -> float:
        """How long after a strip's end has passed the front of the car a key may take the car off it."""
        params = self.params
        return max(params.strip_clear_s, params.strip_clear_px / (scroll or self._strip_scroll))

    def _strip_clear_at(self, lane: int, start: float, by: float) -> float | None:
        """When a key may take the car off the strips in `lane` that reach it before `by` and are still beside it
        at `start` without clipping them; None if there are none."""
        clear = self._strip_clear_s()
        times = self._strip_times[lane] if lane < len(self._strip_times) else []
        return max((end + clear for front, end, _ in times if front < by and end + clear > start), default=None)

    def _strip_ahead(self, current: int, lane: LaneSummary, speed: float | None, now: float, press: float) -> bool:
        """A strip in the car's lane arrives soon, and the car can ride it in full from where it is."""
        arrives = time_to(lane.strip_gap, speed)
        if arrives > self.params.strip_reach_s:
            return False
        scroll = speed or config.DEFAULT_SCROLL_PX_S
        windows = sorted(self.obstacles.windows(current))
        ends = now + arrives + self._ride(lane, speed)
        return self._rideable(current, windows, now, press, now + arrives, ends, scroll, here=True) is not None

    def _rideable(
        self,
        lane: int,
        windows: Sequence[Window],
        entry: float,
        jump_from: float,
        arrives: float,
        ends: float,
        scroll: float,
        here: bool = False,
    ) -> int | None:
        """How many jumps it takes to ride the strip in `lane` from `arrives` to `ends` in full; None if it can't be.

        The car is in the lane from `entry` (already, if `here`) and may jump from `jump_from`. Cones before the
        strip are jumped strip_jump_lead_s ahead of them (min_jump_lead_s at the latest), landing before the
        strip arrives. The obstacle after the strip has to be short enough to jump once the strip has passed (with
        jump_rise_s / 2 still left before it, or with a lane beside it clear to escape into), or arrive late enough
        to dodge after it.
        """
        params = self.params
        air = self._air_s()
        clear_s = air - params.input_latency_s - params.land_clear_s - params.jump_rise_s
        short_s = min((params.max_jump_length_px + PLAYER_LENGTH_PX) / scroll, clear_s)
        jumps = 0
        for enter, leave in windows:
            if leave <= entry or (here and enter <= entry):
                continue  # gone before the car is in the lane, or already beside it
            if enter < entry:
                return None  # beside the car as it arrives in the lane
            short = leave - enter <= short_s + 0.01
            if enter >= arrives:
                key = ends + self._strip_clear_s(scroll)
                # A cone too close after the strip cannot be jumped without clipping it (see _jump_after_strip);
                # it then needs a lane beside to escape into.
                if here or (short and (key <= enter - params.jump_rise_s / 2 + 1e-9 or self._dodge_after(lane, key))):
                    return jumps
                if enter < key + params.leave_lane_s + params.plan_margin_s or not self._dodge_after(lane, key):
                    return None
                return jumps
            jump = max(jump_from, enter - params.strip_jump_lead_s)
            if not short or jump > enter - params.min_jump_lead_s or jump + air > arrives:
                return None
            jumps += 1
            jump_from = jump + air
        return jumps

    def _dodge_after(self, lane: int, key: float) -> bool:
        """A lane beside `lane` stays clear for a while after a lane change whose key reaches the game at `key`."""
        params = self.params
        start, end = key + params.enter_lane_s - params.plan_margin_s, key + params.exit_clear_s
        return any(
            not self.obstacles.blocked(side, start, end) for side in (lane - 1, lane + 1) if 0 <= side < self.obstacles.lanes
        )

    def _strip_plan(
        self,
        current: int,
        lanes: tuple[LaneSummary, ...],
        speed: float | None,
        now: float,
        start: float,
        latest: bool,
        air: bool = False,
        exit_by: float | None = None,
        sequence_gap_s: float | None = None,
    ) -> tuple[float, int, int] | None:
        """(delay before sending the first key, lane it moves to, strip lane) for the soonest strip in another lane
        that the car can ride in full; None if there is none.

        Moves are timed against the obstacles in every lane on the way: the car is out of a lane leave_lane_s
        after the key reaches the game and in the next one enter_lane_s after it, and a second key follows
        sequence_gap_s after the first. Of the send times from `start` on that work, those needing the fewest jumps
        win, then the earliest, or with `latest`, the last that still lines the car up strip_late_switch_s
        (trail_late_switch_s, if set) before the strip. With `latest`, a rival car in the lane being left is
        allowed trail_rival_margin_s, if set, rather than rival_exit_margin_s.

        With `air`, the car is in the air from its last jump: the jump clears whatever has gone from beside it, in
        any lane, land_clear_s before it lands, so keys may move it over that; it has to be out of its own lane
        before it lands beside anything there; it can jump again only once the game has re-armed the jump; and it
        rides no strip that reaches it before or as it lands. `exit_by`, if set, is the latest time it may be out
        of its current lane.
        """
        params = self.params
        scroll = speed or config.DEFAULT_SCROLL_PX_S
        latency, cooldown, margin = params.input_latency_s, params.key_cooldown_s, params.plan_margin_s
        gap = params.sequence_gap_s if sequence_gap_s is None else sequence_gap_s
        windows = [sorted(self.obstacles.windows(index)) for index in range(len(lanes))]
        # The car has to be out of its lane before the next obstacle there reaches it.
        exit_margin = max(margin, params.strip_exit_margin_s) if params.strip_trail_only else margin
        sent = now + latency
        low = rearmed = land = -math.inf
        if air and self._last_jump_at is not None:
            low = self._landing_low()
            land = self._last_jump_at + self._air_s()
            windows = [[(enter, leave) for enter, leave in lane if leave > low] for lane in windows]
            ahead = min((enter for enter, _leave in windows[current]), default=math.inf)
            leave_by = max(ahead, low) - params.leave_lane_s - exit_margin
            rearmed = self._last_jump_at + self._rejump_s() + latency
        else:
            leave_by = sent + self.obstacles.next_arrival(current, sent) - params.leave_lane_s - exit_margin
        if self.obstacles.length(current) > self.obstacles.long_px:
            rival = params.trail_rival_margin_s if latest and params.trail_rival_margin_s is not None else None
            leave_by -= params.rival_exit_margin_s if rival is None else rival
        if exit_by is not None:
            leave_by = min(leave_by, exit_by - params.leave_lane_s - margin)
        best: tuple[float, float, int, int] | None = None
        for index, lane in enumerate(lanes):
            if index == current or time_to(lane.strip_gap, speed) > params.strip_reach_s:
                continue
            arrives = now + time_to(lane.strip_gap, speed)
            if arrives <= land:
                continue  # the car is still in the air as the strip reaches it
            ends = arrives + self._ride(lane, speed)
            moves = abs(index - current)
            step = current + (1 if index > current else -1)
            # From sending the first key until the car is lined up in the strip's lane.
            extra_settle = (
                (moves - 1) * self._quick_cross_extra(sequence_gap_s) if sequence_gap_s is not None else 0.0
            )
            line_up = latency + (moves - 1) * gap + params.lane_change_s + extra_settle
            late_entry = 0.0 if self._quick_cross_enabled(self._state) else params.strip_late_entry_s
            last = arrives + late_entry - line_up - now
            runs: list[list[float]] = []  # [jumps, first delay, last delay] of consecutive workable delays
            for tick in range(math.floor((last - start) / PLAN_TICK_S + 1e-6) + 1 if last >= start else 0):
                delay = start + tick * PLAN_TICK_S
                first = now + delay + latency
                if first > leave_by:
                    break
                final = first + (moves - 1) * gap
                if moves > 1 and air and self._ferry_air_crossing(first):
                    crossing_start = first + params.enter_lane_s - margin
                    crossing_end = final + params.leave_lane_s + margin + extra_settle
                    target_entry = final + params.enter_lane_s - margin + extra_settle
                    if (
                        self._ferry_long_blocked(step, crossing_start, crossing_end)
                        or self._ferry_long_blocked(index, target_entry, max(target_entry, land))
                    ):
                        continue
                crossing = (
                    max(first + params.enter_lane_s - margin, low),
                    final + params.leave_lane_s + margin + extra_settle,
                )
                if moves > 1 and crossing[0] < crossing[1] and _overlaps(windows[step], *crossing):
                    continue
                entry = final + params.enter_lane_s - margin + extra_settle
                jumps = self._rideable(
                    index, windows[index], entry, max(final + cooldown + extra_settle, rearmed), arrives, ends, scroll
                )
                if jumps is None:
                    continue
                if runs and runs[-1][0] == jumps and delay - runs[-1][2] < 1.5 * PLAN_TICK_S:
                    runs[-1][2] = delay
                else:
                    runs.append([jumps, delay, delay])
            if runs and (best is None or arrives < best[0]):
                late = params.strip_late_switch_s if params.trail_late_switch_s is None else params.trail_late_switch_s
                if params.strip_trail_only:
                    late = params.strip_trail_exit_lead_s
                prefer = arrives - late - line_up - now if latest and not (params.strip_trail_only and moves > 1) else None
                best = (arrives, self._pick_delay(runs, start, prefer), step, index)
        return None if best is None else best[1:]

    def _ferry_air_crossing(self, when: float) -> bool:
        state = self._state
        return (
            state is not None and state.distance_km is not None
            and FERRY_START_KM <= state.distance_km < FERRY_END_KM
            and self._last_jump_at is not None and self._last_jump_at <= when < self._last_jump_at + self._air_s()
        )

    def _ferry_long_blocked(self, lane: int, start: float, end: float) -> bool:
        return _overlaps(
            self.obstacles.long_windows(lane),
            start - FERRY_AIR_CROSS_MARGIN_S,
            end + FERRY_AIR_CROSS_MARGIN_S,
        )

    def _pick_delay(self, runs: list[list[float]], start: float, prefer: float | None) -> float:
        """The send delay to use from runs of workable ones: among those needing the fewest jumps, the last up to
        `prefer` if given, else the first, kept plan_edge_s inside a run where an obstacle bounds it."""
        edge = self.params.plan_edge_s
        fewest = min(run[0] for run in runs)
        spans = [(first, last) for jumps, first, last in runs if jumps == fewest]
        if prefer is not None:
            before = [(first, last) for first, last in spans if first <= prefer]
            if before:
                first, last = before[-1]
                return prefer if last >= prefer else last - min((last - first) / 2, edge)
        first, last = spans[0]
        return first if first <= start else first + min((last - first) / 2, edge)

    def _quick_first_leg(self, state: HudState | None) -> bool:
        return (
            self._downhill_finished and state is not None and not state.downhill
            and state.distance_km is not None and state.distance_km < 1200
        )

    def _quick_cross_enabled(self, state: HudState | None) -> bool:
        return (
            (self.params.quick_strip_keys or self.params.quick_trail_crossing)
            and state is not None and not state.downhill
            and state.distance_km is not None and state.distance_km < 1200
        )

    def _quick_cross_extra(self, gap: float) -> float:
        step = max(self.params.step_s, float(np.median(self._intervals)) if self._intervals else 0.0)
        return max(self.params.lane_change_s, 0.3 + 2 * step + self.params.input_latency_s - gap)

    def _quick_trail_strip(
        self, view: LaneView, state: HudState | None, current: int, now: float, step_s: float
    ) -> int | None:
        if not self._quick_cross_enabled(state) or current not in (0, 2):
            return None
        lane = view.lanes[current]
        if not (in_trail(view, state, self.params) or max(lane.trail, lane.trail_here) >= self.params.trail_hold_level):
            return None
        far = 2 - current
        if view.lanes[far].strip_gap is None:
            return None
        wait = self._wait(now)
        gap = self.params.quick_cross_gap_s
        plan = self._strip_plan(current, view.lanes, view.scroll_px_s, now, wait, latest=True, sequence_gap_s=gap)
        if plan is None or plan[2] != far:
            return None
        delay, middle, _ = plan
        if delay >= step_s:
            self.note = "quick trail: holding for full strip"
            return STAY
        action = self._move(current, middle, now, wait, delay)
        self.fast_actions = (action,)
        self.fast_gap_s = gap
        self._pending = (far, now + max(wait, delay) + gap)
        self._last_key_at = now + max(wait, delay) + gap
        self.note = "quick trail: full strip crossing"
        return action

    def _quick_post_strip_vault(self, view: LaneView, state: HudState | None, home: int, now: float) -> None:
        pickup, jump = self._last_pickup, self._last_jump_at
        if (
            not self._quick_first_leg(state) or pickup is None or pickup[0] != home
            or now - pickup[1] > 2.0 or jump is None
        ):
            return
        reach = jump + self.params.input_latency_s
        for rival in (home - 1, home + 1):
            if not 0 <= rival < self.obstacles.lanes:
                continue
            if any(enter <= reach + self._air_s() and leave > reach for enter, leave in self.obstacles.rivals(rival)):
                outward = MOVE_UP if rival < home else MOVE_DOWN
                self.fast_actions = (outward, MOVE_DOWN if outward == MOVE_UP else MOVE_UP)
                self.fast_gap_s = self.params.quick_vault_gap_s
                self._last_key_at = jump + 0.005 + self.fast_gap_s
                self.note = f"quick post-strip vault {rival}"
                return

    def _single_post_strip_vault(
        self, view: LaneView, state: HudState | None, home: int, now: float, clear_at: float | None
    ) -> None:
        jump = self._last_jump_at
        km = None if state is None else state.distance_km
        from_km = self.params.strip_vault_from_km if self.params.strip_trail_only else None
        opening_km = self.params.strip_vault_opening_km if self.params.strip_trail_only else None
        opening = (
            opening_km is not None and km is not None and km <= opening_km
            and self._opening_vaults < self.params.strip_vault_opening_count
        )
        windowed = from_km is not None or opening_km is not None
        strip_clear = self.params.strip_vault_strip_clear_s if windowed else None
        if windowed:
            leg = km is not None and (opening or (from_km is not None and km >= from_km))
            if not leg:
                return
            self._count_vault_check("considered")
            # A vault steers away from a strip in sight, and a missed strip ends the run.
            if strip_clear is None and any(
                lane.strip_gap is not None and (index != home or now + time_to(lane.strip_gap, view.scroll_px_s) > jump)
                for index, lane in enumerate(view.lanes)
            ):
                self._count_vault_check("strip in sight")
                return
        else:
            leg = km is not None and (km < 1239 or self._auto_trail_on(state))
        if (
            state is None or state.run_time_s is None or (state.run_time_s < 14.0 and not opening)
            or not leg
            or jump is None or clear_at is None or clear_at > jump + self.params.input_latency_s
        ):
            self._count_vault_check("jump timing")
            return
        reach = jump + self.params.auto_vault_gap_s + self.params.input_latency_s
        land = jump + self._air_s()
        land_clear = self.params.land_clear_s
        enter_slack = 0.0
        earliest = -math.inf
        if windowed:
            enter_slack = self.params.strip_vault_enter_slack_s
            if self.params.strip_vault_land_clear_s is not None:
                land_clear = self.params.strip_vault_land_clear_s
            if self.params.strip_vault_min_lead_s is not None:
                earliest = jump + self.params.strip_vault_min_lead_s
        low = land - land_clear
        if strip_clear is not None and any(
            lane.strip_gap is not None
            and (index != home or now + time_to(lane.strip_gap, view.scroll_px_s) > jump)
            and now + time_to(lane.strip_gap, view.scroll_px_s) <= land + strip_clear
            for index, lane in enumerate(view.lanes)
        ):
            self._count_vault_check("strip too close")
            return
        reason = "no rival beside"
        for rival in (home - 1, home + 1):
            if not 0 <= rival < len(view.lanes):
                continue
            lane = view.lanes[rival]
            if lane.strip_here >= self.params.strip_hold_level or (
                lane.strip_gap is not None and now + time_to(lane.strip_gap, view.scroll_px_s) <= land
            ):
                reason = "strip on rival lane"
                continue
            target_window = next(
                (
                    (enter, leave)
                    for enter, leave in self.obstacles.rivals(rival)
                    if earliest <= enter <= reach + enter_slack and reach < leave
                ),
                None,
            )
            if target_window is None:
                continue
            beyond = None
            if target_window[1] > low:
                # The manual opening vault crosses the rival's lane twice in the air and lands one lane beyond it.
                beyond = rival + (rival - home)
                second_reach = jump + 2 * self.params.auto_vault_gap_s + self.params.input_latency_s
                if (
                    not opening
                    or not 0 <= beyond < len(view.lanes)
                    or second_reach + self.params.lane_change_s > low
                ):
                    reason = "rival lane blocked at landing"
                    continue
                if self.obstacles.blocked(beyond, low, land + self.params.plan_margin_s):
                    reason = "exit lane blocked at landing"
                    continue
            elif self.obstacles.blocked(rival, low, land + self.params.plan_margin_s):
                reason = "rival lane blocked at landing"
                continue
            pair = self.params.strip_vault_pair_gap_s if not opening else None
            if pair is not None and not any(
                land < enter <= low + pair for enter, _ in self.obstacles.rivals(rival)
            ):
                reason = "no rival pair"
                continue
            self._count_vault_check("sent")
            if opening:
                self._opening_vaults += 1
            outward = MOVE_UP if rival < home else MOVE_DOWN
            self.fast_actions = (outward,)
            self.fast_gap_s = self.params.auto_vault_gap_s
            self._last_key_at = self._last_move_at = jump + self.fast_gap_s
            self._last_direction = rival - home
            self._pending = (rival, self._last_move_at)
            self.note = f"single post-strip vault {rival}"
            if beyond is not None:
                self.fast_actions = (outward, outward)
                self.fast_jump_gap_s = self.params.auto_vault_gap_s
                self._last_key_at = self._last_move_at = jump + 2 * self.params.auto_vault_gap_s
                self._last_direction = rival - home
                self._pending = (beyond, self._last_move_at)
                self.note = f"post-strip vault beyond rival lane {beyond}"
                return
            back = jump + 2 * self.fast_gap_s
            back_reach = back + self.params.input_latency_s
            home_strip = view.lanes[home].strip_gap
            strip_arrival = now + time_to(home_strip, view.scroll_px_s)
            ready = jump + self._rejump_s() + self.params.step_s + self.params.input_latency_s + self.params.jump_rise_s
            home_arrival = land + self.obstacles.next_arrival(home, land)
            target_arrival = land + self.obstacles.next_arrival(rival, land)
            if (
                pair is None
                and home_arrival > target_arrival + 1e-9
                and home_arrival >= ready
                and back_reach + self.params.lane_change_s <= low
                and not (jump + self.params.input_latency_s < strip_arrival <= land)
                and self._vault_safe(home, rival, jump, now, before=False, over_until=back_reach + self.params.leave_lane_s)
            ):
                self.fast_actions = (outward, MOVE_DOWN if outward == MOVE_UP else MOVE_UP)
                self.fast_jump_gap_s = self.fast_gap_s
                self._last_key_at = self._last_move_at = back
                self._last_direction = home - rival
                self._pending = (home, back)
                self.note = f"post-strip vault return {home} via {rival}"
            return
        self._count_vault_check(reason)

    def _count_vault_check(self, reason: str) -> None:
        self.vault_checks[reason] = self.vault_checks.get(reason, 0) + 1

    def _auto_trail_on(self, state: HudState | None) -> bool:
        params = self.params
        return (
            params.auto_double_trail and state is not None and state.distance_km is not None
            and state.distance_km >= params.auto_trail_from_km
        )

    def _auto_trail_jump(
        self, view: LaneView, state: HudState | None, current: int, now: float, step_s: float
    ) -> int | None:
        """Hold the entry landing and draft to one front-car length, then jump and steer out."""
        params = self.params
        if not self._auto_trail_on(state):
            return None
        if any(item is not None for item in (self._crossing, self._vault, self._transit, self._trail_exit)):
            return None
        lane = view.lanes[current]
        if not (in_trail(view, state, params) or max(lane.trail, lane.trail_here) >= params.trail_hold_level):
            return None
        # Strips and trails only: a strip in sight is no bar if it comes strip_vault_strip_clear_s after landing.
        strip_clear = params.strip_vault_strip_clear_s if params.strip_trail_only else None
        if lane.strip_here >= params.strip_hold_level or (
            strip_clear is None and any(item.strip_gap is not None for item in view.lanes)
        ):
            return None
        rivals = [(enter, leave) for enter, leave in self.obstacles.rivals(current) if enter > now]
        if not rivals:
            return None
        rival, clears = min(rivals)
        if now + self.obstacles.next_arrival(current, now) < rival - 1e-6:
            return None
        if self._busy(current, now):
            if (
                self._last_jump_at is not None
                and (self._pending is None or self._pending[0] == current)
                and rival > self._last_jump_at + self._air_s() + params.plan_margin_s
            ):
                self.note = "auto trail: entry landing"
                return STAY
            return None
        latency, rise = params.input_latency_s, params.jump_rise_s
        car_length_s = clears - rival - PLAYER_LENGTH_PX / self.obstacles.closing_speed(current)
        jump = rival - latency - max(rise, car_length_s) - params.auto_trail_jump_lead_s
        earliest = now + self._wait(now)
        if self._last_jump_at is not None:
            earliest = max(earliest, self._last_jump_at + self._rejump_s())
        jump = max(jump, earliest)
        risen = rise + max(min(params.auto_trail_jump_lead_s, 0.0), -rise / 2)
        if jump + latency + risen > rival + 1e-9:
            return None
        if jump - now >= step_s:
            self.note = "auto trail: drafting"
            return STAY
        land = jump + self._air_s()
        if strip_clear is not None and any(
            item.strip_gap is not None and now + time_to(item.strip_gap, view.scroll_px_s) <= land + strip_clear
            for item in view.lanes
        ):
            return None
        key = jump + params.auto_vault_gap_s + latency
        blocked = tuple(index for index, item in enumerate(view.lanes) if item.obstacle_here > 0)
        later = [self.obstacles.next_arrival(index, land) for index in range(len(view.lanes))]
        out = self._trail_way_out(current, key, key, land - params.land_clear_s, land, later, exclude=blocked)
        if out is None:
            return None
        self.press_delay_s = jump - now
        action = self._jump(now, self.press_delay_s)
        if action == JUMP and self._last_jump_at is not None:
            side = out[1]
            self.fast_actions = (MOVE_UP if side < current else MOVE_DOWN,)
            self.fast_gap_s = params.auto_vault_gap_s
            self._last_key_at = self._last_move_at = self._last_jump_at + params.auto_vault_gap_s
            self._last_direction = side - current
            self._pending = (side, self._last_move_at)
            self.note = f"auto trail vault out {side}"
        return action

    def _trail_detour(
        self,
        current: int,
        lanes: tuple[LaneSummary, ...],
        speed: float | None,
        now: float,
        wait: float,
        press: float,
        until: list[float],
    ) -> int | None:
        """The first step toward a rival's trail to draft on the way to the soonest strip; None if none.

        The inbound crossing and trail entry must be clear. A cone in the trail may be jumped if trail_cone_jump
        can plan a safe jump and late return to the whole strip. A two-lane trail uses a planned crossing through
        the middle lane in both directions. The car must gain at least detour_draft_s of drafting, and the strip
        must be within trail_reach_lanes of the trail.
        """
        params = self.params
        margin = params.plan_margin_s
        if self.obstacles.blocked(current, press, press + params.leave_lane_s + margin):
            return None
        arrivals = [time_to(lane.strip_gap, speed) for lane in lanes]
        soonest = min(range(len(lanes)), key=lambda index: arrivals[index])
        if arrivals[soonest] > params.strip_reach_s:
            return None
        best, most = None, 0.0
        for side in range(len(lanes)):
            moves = abs(side - current)
            if not 1 <= moves <= params.trail_reach_lanes or side == soonest or abs(side - soonest) > params.trail_reach_lanes:
                continue
            if max(lanes[side].trail, lanes[side].trail_here) < params.trail_hold_level:
                continue
            step = current + (1 if side > current else -1)
            final = press + (moves - 1) * params.sequence_gap_s
            if moves > 1 and self.obstacles.blocked(
                step, press + params.enter_lane_s - margin, final + params.leave_lane_s + margin
            ):
                continue
            entry = final + params.enter_lane_s
            after_entry = wait + (moves - 1) * params.sequence_gap_s + params.key_cooldown_s
            if self._short(side):
                if (
                    not params.trail_cone_jump
                    or lanes[side].strip_here >= params.strip_hold_level
                    or not math.isfinite(until[side])
                ):
                    continue
                if self._last_jump_at is not None:
                    after_entry = max(after_entry, self._last_jump_at + self._rejump_s() - now)
                jump_press = now + after_entry + params.input_latency_s
                lead = self.obstacles.next_arrival(side, jump_press)
                if not math.isfinite(lead) or lead < params.strip_jump_lead_s:
                    continue
                projected_until = until.copy()
                projected_until[side] = lead
                cone_plan = self._trail_cone_plan(side, lanes, speed, now, after_entry, after_entry, projected_until)
                if cone_plan is None:
                    continue
                jump, plan = cone_plan
                jump_reaches = jump + params.input_latency_s
                if (
                    self.obstacles.blocked(side, entry - margin, jump_reaches + params.jump_rise_s - 1e-9)
                    or self._strip_clear_at(side, entry, jump_reaches) is not None
                ):
                    continue
            else:
                plan = self._strip_plan(
                    side, lanes, speed, now, after_entry, latest=True,
                    sequence_gap_s=(
                        params.quick_cross_gap_s if self._quick_cross_enabled(self._state)
                        and abs(side - soonest) == 2 else None
                    ),
                )
            if plan is None or plan[2] != soonest:
                continue
            return_moves = abs(side - soonest)
            lined_up = (
                now + plan[0] + params.input_latency_s
                + (return_moves - 1) * (
                    params.quick_cross_gap_s if self._quick_cross_enabled(self._state)
                    and not self._short(side) else params.sequence_gap_s
                )
                + params.lane_change_s
            )
            if self._quick_cross_enabled(self._state) and not self._short(side):
                lined_up += (return_moves - 1) * self._quick_cross_extra(params.quick_cross_gap_s)
            if lined_up > now + arrivals[soonest]:
                continue
            leave = now + plan[0] + params.input_latency_s + params.leave_lane_s
            if not self._short(side) and self.obstacles.blocked(side, entry - margin, leave + margin):
                continue
            drafting = leave - max(entry, press + until[side] - params.draft_reach_s)
            minimum = (
                0.0 if self._quick_cross_enabled(self._state)
                and abs(side - soonest) == 2 else params.detour_draft_s
            )
            if drafting >= max(most, minimum) and drafting > 0.0:
                best, most = side, drafting
        if best is None:
            return None
        step = current + (1 if best > current else -1)
        if step != best:
            self._crossing = (step, best, now + wait + params.sequence_gap_s)
        return step

    def _trail_cone_jump(
        self,
        current: int,
        lanes: tuple[LaneSummary, ...],
        speed: float | None,
        now: float,
        wait: float,
        start: float,
        until: list[float],
    ) -> bool:
        """With trail_cone_jump, whether to jump the cone coming next in the trail the car is drafting, at the last
        safe moment as after a strip, rather than leave the trail before it for the soonest strip in another lane.

        Only if a strip plan from that jump, with lane keys in the air from sequence_gap_s after the jump key (see
        _strip_plan),         still lines the car up in full for a strip, the same one it would leave the trail for
        otherwise if there is one, and sends its first key later; and if the trail lane is
        clear from the landing until the car is out of it with rival_exit_margin_s (trail_rival_margin_s, if set)
        to spare.
        """
        return self._trail_cone_plan(current, lanes, speed, now, wait, start, until) is not None

    def _trail_cone_plan(
        self,
        current: int,
        lanes: tuple[LaneSummary, ...],
        speed: float | None,
        now: float,
        wait: float,
        start: float,
        until: list[float],
    ) -> tuple[float, tuple[float, int, int]] | None:
        """A cone jump and late strip plan, or None if they cannot both be made safely."""
        params = self.params
        lead = until[current]
        if not math.isfinite(lead) or not self._short(current):
            return None
        early = self._strip_plan(current, lanes, speed, now, start, latest=True)
        jump_at = now + wait + max(0.0, min(lead - params.strip_jump_lead_s, lead - params.min_jump_lead_s))
        last_jump = self._last_jump_at
        if last_jump is not None:
            jump_at = max(jump_at, last_jump + self._rejump_s())
        if jump_at + params.input_latency_s > now + wait + params.input_latency_s + lead - params.min_jump_lead_s:
            return None
        self._last_jump_at = jump_at
        try:
            first_key = max(start, jump_at + params.sequence_gap_s - now)
            exit_by = self._trail_cone_exit_by(current, jump_at)
            held = self._strip_plan(current, lanes, speed, now, first_key, latest=True, air=True, exit_by=exit_by)
            low = self._landing_low()
        finally:
            self._last_jump_at = last_jump
        if held is None:
            return None
        if early is not None and (held[2] != early[2] or held[0] <= early[0] + 1e-9):
            return None
        rival = params.rival_exit_margin_s if params.trail_rival_margin_s is None else params.trail_rival_margin_s
        out = now + held[0] + params.input_latency_s + params.leave_lane_s + params.plan_margin_s
        if out >= low and self.obstacles.blocked(current, low, out + rival):
            return None
        return jump_at, held

    def _trail_cone_exit_by(self, lane: int, jump_at: float) -> float:
        """The latest safe exit from a cone's trail before the following obstacle or rival."""
        following = self._trail_following(lane, self._landing_low())
        rival = self.obstacles.next_long_arrival(lane, jump_at + self.params.input_latency_s)
        return min(following, rival) - self._trail_spare()

    def _trail_cone_entry(
        self, current: int, lanes: tuple[LaneSummary, ...], speed: float | None,
        now: float, wait: float, press: float, step_s: float, scores: list[float],
    ) -> int | None:
        """Join a visible cone-blocked trail when no strip is in sight and its jump has a safe landing or exit."""
        params = self.params
        if not (params.trail_stay_jump or params.steady_lanes) or not self._trail_phase(self._state):
            return None
        if any(time_to(lane.strip_gap, speed) <= params.strip_reach_s for lane in lanes):
            return None
        margin = params.plan_margin_s
        if self.obstacles.blocked(current, press, press + params.leave_lane_s + margin):
            return None
        candidates: list[tuple[float, int, int]] = []
        for side, lane in enumerate(lanes):
            moves = abs(side - current)
            level = max(lane.trail, lane.trail_here)
            if not 1 <= moves <= params.trail_reach_lanes or level < params.trail_hold_level:
                continue
            if not self._short(side) or lane.strip_here >= params.strip_hold_level:
                continue
            if self._two_lane_exit(side, lanes, speed):
                continue
            step = current + (1 if side > current else -1)
            final = press + (moves - 1) * params.sequence_gap_s
            if moves > 1 and self.obstacles.blocked(
                step, press + params.enter_lane_s - margin, final + params.leave_lane_s + margin
            ):
                continue
            entry = final + params.enter_lane_s
            after_entry = wait + (moves - 1) * params.sequence_gap_s + params.key_cooldown_s
            lead = self.obstacles.next_arrival(side, now + after_entry + params.input_latency_s)
            plan = self._trail_stay_plan(side, lead, now, after_entry, step_s, scores)
            if plan is None:
                continue
            jump, _, _ = plan
            reaches = jump + params.input_latency_s
            if (
                self.obstacles.blocked(side, entry - margin, reaches + params.jump_rise_s - 1e-9)
                or self._strip_clear_at(side, entry, reaches) is not None
            ):
                continue
            candidates.append((level, -moves, side))
        if not candidates:
            return None
        _, _, side = max(candidates)
        step = current + (1 if side > current else -1)
        if step != side:
            self._crossing = (step, side, now + wait + params.sequence_gap_s)
        return step

    def _follow(
        self, plan: tuple[float, int, int], current: int, now: float, wait: float, step_s: float, trails: list[int]
    ) -> int:
        """Send the first key of a strip plan if it is due before the next look."""
        delay, step, index = plan
        if delay >= step_s:
            return STAY
        if step != index and step not in trails:
            # A trail in the middle lane is drafted on the way instead, and the rest planned again from there.
            self._crossing = (step, index, now + delay + self.params.sequence_gap_s)
        return self._move(current, step, now, wait, delay)

    def _cross(self, current: int, now: float, step_s: float) -> int | None:
        """The second key of a crossing of the middle lane onto a strip, or STAY until it is due; None without one.

        The crossing is dropped, leaving the car to the other rules, if the lane it moves to is no longer clear to
        land in. Once the car is in the middle lane, the second key is its earliest way out: dropping the crossing
        because an obstacle there now seems to come a little sooner would hold the car in front of it for the
        whole key cooldown (run 025324Z).
        """
        if self._crossing is None:
            return None
        params = self.params
        latency, margin, gap = params.input_latency_s, params.plan_margin_s, params.sequence_gap_s
        middle, target, due = self._crossing
        wait = self._wait(now, gap)
        delay = max(wait, due - now)
        if current == middle and now <= due + step_s:
            second = now + delay + latency
            # In the air, only what is still beside the car once it has landed counts.
            landing = max(second + params.enter_lane_s - margin, self._landing_low())
            ferry_blocked = self._ferry_air_crossing(second) and self._ferry_long_blocked(
                target, second + params.enter_lane_s - margin, self._landing_low() + params.land_clear_s
            )
            if not ferry_blocked and not self.obstacles.blocked(target, landing, landing):
                if delay >= step_s:
                    return STAY
                self._crossing = None
                self.key_gap_s = gap
                return self._move(middle, target, now, wait, delay)
        self._crossing = None
        return None

    def _trail_phase(self, state: HudState | None) -> bool:
        """Whether the race is still in the route segment where safe drafting is favoured."""
        if state is None or state.distance_km is None or not state.route_km:
            return False
        if self.params.strip_trail_only and not self._strip_seen:
            # Chasing a trail before the first strip is in sight left the car two lanes from it, boxed in (20 of 80).
            return False
        return state.distance_km < self.params.trail_phase_fraction * state.route_km

    def _evade(
        self,
        current: int,
        lead: float,
        neighbours: list[int],
        until: list[float],
        press: float,
        now: float,
        wait: float,
        step_s: float,
        scores: list[float],
    ) -> int:
        """No neighbour is free: jump over the obstacle, or squeeze past one too long to jump."""
        params = self.params
        if lead < params.jump_rise_s / 2:
            return STAY  # far too late to leave the ground; a jump now would only break the chain
        latest = self._latest_lead(current)
        # Leave room after the lane change to jump whatever is coming in the new lane.
        room = params.lane_change_s + params.jump_rise_s + params.input_latency_s + step_s
        escape = [
            index
            for index in neighbours
            if not self.obstacles.blocked(index, press, press + room)
            and (
                (
                    self._short(index)
                    and until[index] + step_s / 2 >= until[current] + params.lane_change_s + params.jump_rise_s
                )
                or until[index] >= room + params.lane_change_s + params.early_dodge_s
            )
        ]
        if escape:
            return self._move(current, max(escape, key=lambda index: scores[index]), now, wait)
        if self._jumpable(current, press):
            timed = self._vault_timed_jump(current, lead, latest, now, wait, step_s)
            if timed is not None:
                return timed
            if self._jump_now(lead, latest, step_s):
                return self._jump(now, wait)
            # A game hitch can make the next look come too late: send a key due soon from this look, delayed
            # within it to reach the game in the middle of the window.
            commit = params.strip_jump_commit_s
            delay = lead - (params.jump_rise_s + latest) / 2
            if commit is None or not 0.0 < delay < commit:
                return STAY
            self.press_delay_s = wait + delay
            return self._jump(now, self.press_delay_s)
        if lead <= params.lane_change_s + params.late_dodge_margin_s + step_s:
            # Squeeze into a lane only to jump what comes next there: a rival car in it cannot be jumped, and the
            # jump key cannot follow the lane key until the key cooldown has passed, or with cornered_exit and a rival
            # car in the way, sequence_gap_s (see _hop_jump).
            cornered = params.cornered_exit and self._rival_next(current, press)
            follow = params.sequence_gap_s if cornered else params.key_cooldown_s
            jump_from = follow + params.jump_rise_s
            escape = [
                index
                for index in neighbours
                if not self.obstacles.blocked(index, press, press + params.lane_change_s)
                and ((self._short(index) and until[index] >= jump_from) or until[index] >= room)
            ]
            if escape and cornered:
                target = max(escape, key=lambda index: scores[index])
                action = self._move(current, target, now, wait)
                if until[target] < room:
                    self._hop = self._pending
                return action
        if escape:
            return self._move(current, max(escape, key=lambda index: scores[index]), now, wait)
        if self._short(current):
            return self._chain_jump(lead, latest, now, wait, step_s)
        if params.ground_long_px is not None and self.obstacles.length(current) >= params.ground_long_px:
            return STAY
        # Nothing clears it: at least be in the air as it arrives.
        return self._jump(now, wait) if lead - step_s < params.jump_rise_s else STAY

    def _hop_exit(
        self,
        current: int,
        until: list[float],
        plan: tuple[float, int, int] | None,
        now: float,
        wait: float,
        step_s: float,
        scores: list[float],
    ) -> int | None:
        """With cornered_exit and a rival car too long to jump coming in the car's own lane: the key into a
        neighbouring lane ahead of a cone there, jumped sequence_gap_s later at the earliest (see _hop_jump); None
        while waiting for the next look is still safe.

        Not if the strip plan, if any, leaves the rival rival_exit_margin_s to spare, or the car can move into a
        neighbouring lane behind what is in it with that much to spare. A hop needs the car out of its own lane with
        that margin, its new lane clear from when the car is in it until the cone, the jump key in time for the cone,
        and a clear landing; and it is taken only at the last look that can still make it.
        """
        params = self.params
        latency, margin, spare = params.input_latency_s, params.plan_margin_s, params.rival_exit_margin_s
        press = now + wait + latency
        if not self._rival_next(current, press) or not math.isfinite(until[current]):
            return None
        rival = press + until[current]
        if plan is not None and now + max(wait, plan[0]) + latency + params.leave_lane_s + margin + spare <= rival:
            return None
        if press + params.leave_lane_s + margin + spare > rival:
            return None
        earliest = press + params.sequence_gap_s
        if self._last_jump_at is not None:
            earliest = max(earliest, self._last_jump_at + self._rejump_s() + latency)
        next_earliest = max(earliest, now + step_s + latency + params.sequence_gap_s)
        entry = press + params.enter_lane_s - margin
        options = []
        for lane in (current - 1, current + 1):
            if not 0 <= lane < self.obstacles.lanes:
                continue
            windows = sorted((enter, leave) for enter, leave in self.obstacles.windows(lane) if leave > entry)
            if not windows:
                return None  # nothing in the way of moving there
            arrive, leave = windows[0]
            if leave - params.enter_lane_s + margin + params.leave_lane_s + margin + spare <= rival:
                return None  # in behind it instead, with time to spare
            if arrive <= entry or not self._short(lane):
                continue
            if arrive - earliest < params.min_jump_lead_s or arrive - next_earliest >= params.min_jump_lead_s:
                continue  # too late already, or the next look still makes it
            if self._jumpable(lane, earliest):
                options.append(lane)
        if not options:
            return None
        action = self._move(current, max(options, key=lambda index: scores[index]), now, wait)
        self._hop = self._pending
        self.note = "hop exit"
        return action

    def _hop_jump(self, current: int, now: float, step_s: float) -> int | None:
        """The jump key of a hop (see _hop_exit) or a squeeze (see _evade) into a lane with a cone coming, from
        sequence_gap_s after the lane key on, reaching the game in the middle of the window of clean jumps over the
        cone (see _jump_now) if it can and any strip before the cone has passed, or STAY until it is due; None
        without one. It is dropped, leaving the cone to the other rules, once the car is not in that lane or the key
        cooldown has passed."""
        if self._hop is None:
            return None
        params = self.params
        lane, keyed_at = self._hop
        if current != lane or now >= keyed_at + params.key_cooldown_s:
            self._hop = None
            return None
        wait = self._wait(now, params.sequence_gap_s)
        press = now + wait + params.input_latency_s
        lead = self.obstacles.next_arrival(lane, press)
        # Aim for the middle of the window of clean jumps, as _jump_now does, to land sooner, but ride a strip in
        # the way to its end first.
        middle = max(params.jump_rise_s, (params.jump_rise_s + self._latest_lead(lane)) / 2)
        clear = self._strip_clear_at(lane, press, press + lead)
        action = self._jump_after_strip(lead, now, wait, step_s, clear, before_s=middle)
        if action == JUMP:
            self._hop = None
            self.key_gap_s = params.sequence_gap_s
            self.note = "hop jump"
        return action

    def _trail_stay(
        self, current: int, until: list[float], now: float, wait: float, step_s: float, scores: list[float]
    ) -> int | None:
        """Stay over a cone or debris with no strip to line up for, in a trail with trail_stay_jump or in any lane
        with steady_lanes: jump with the key reaching the game in the middle of the window of clean jumps (see
        _hop_jump), or STAY until that key is due; None to leave it to the other rules.

        The car lands in the trail if the trail lane is clear from the landing for a last-moment dodge with the rival
        margin to spare and, if something arrives there within early_dodge_s of that, a neighbour is clear for such a
        dodge. Otherwise it leaves the trail in the air (see _trail_way_out), its lane key reaching the game
        sequence_gap_s after the jump key at the soonest and the car out of the lane before what follows the cone with
        the rival margin to spare. A jump that lands in the trail early in the run is timed for an opening vault
        instead where one can be (see _opening_vault).
        """
        params = self.params
        latency = params.input_latency_s
        lead = until[current]
        press = now + wait + latency
        plan = self._trail_stay_plan(current, lead, now, wait, step_s, scores)
        if plan is None:
            return self._trail_stay_dropped(now)
        jump, middle, way_out = plan
        if way_out is None and params.opening_vault_s is not None:
            opening = self._opening_vault(current, until, press, now, wait, step_s, scores)
            if opening is not None:
                return opening
        self._trail_held = (current, press + lead)
        action = self._jump_after_strip(lead, now, wait, step_s, None, before_s=middle)
        if action != JUMP:
            return action
        self._trail_held = None
        self._transit = None
        if way_out is None:
            self.note = "trail stay jump"
        else:
            key, side = way_out
            jump_at = self._last_jump_at if self._last_jump_at is not None else jump
            self._trail_exit = (current, side, key - latency, jump_at)
            self.note = f"trail stay jump, out {side}"
        return action

    def _trail_stay_plan(
        self, current: int, lead: float, now: float, wait: float, step_s: float, scores: list[float],
    ) -> tuple[float, float, tuple[float, int] | None] | None:
        """Plan a cone jump that can land in the trail or escape it before the following obstacle."""
        params = self.params
        latency = params.input_latency_s
        press = now + wait + latency
        if not math.isfinite(lead) or lead < params.min_jump_lead_s or not self._short(current):
            return None
        rise = params.jump_rise_s
        middle = max(rise, (rise + self._latest_lead(current)) / 2)
        jump = now + wait + max(0.0, min(lead - middle, lead - params.min_jump_lead_s))
        if self._last_jump_at is not None:
            jump = max(jump, self._last_jump_at + self._rejump_s())
        if jump + latency > press + lead - params.min_jump_lead_s + 1e-9:
            return None
        land = jump + self._air_s()
        low = land - params.land_clear_s
        following = min(
            self._trail_following(current, low),
            self.obstacles.next_long_arrival(current, jump + latency),
        )
        spare = self._trail_spare()
        lands = following >= land + params.lane_change_s + params.late_dodge_margin_s + step_s + spare
        if params.strip_trail_only and (not lands or following < land + params.trail_stay_clear_s):
            return None  # leave the lane or jump by the other rules rather than land into a second dodge
        if lands and following < land + params.lane_change_s + params.early_dodge_s + step_s:
            last = following - spare - params.leave_lane_s - params.plan_margin_s - params.late_dodge_margin_s
            lands = self._trail_way_out(current, land + latency + step_s, last, low, land, scores) is not None
        way_out = None
        if not lands:
            first = jump + latency + params.sequence_gap_s
            last = min(following - spare - params.leave_lane_s - params.plan_margin_s, land - params.plan_margin_s)
            way_out = self._trail_way_out(current, first, last, low, land, scores)
            if way_out is None:
                return None
        return jump, middle, way_out

    def _trail_stay_dropped(self, now: float) -> None:
        """None, noting a trail stay given up before its jump: the other rules take over."""
        if self._trail_held is not None and self._trail_held[1] > now:
            self.note = "trail stay dropped"
        self._trail_held = None
        return None

    def _post_strip_rival_jump(self, view: LaneView, current: int, now: float, step_s: float) -> int | None:
        """Offer a manual vault jump after a measured strip, without sending a lane key."""
        params = self.params
        lane = view.lanes[current]
        if lane.strip_gap is not None and lane.strip_length > 0:
            entries = self._strip_times[current]
            end = now + time_to(lane.strip_gap, view.scroll_px_s) + self._ride(lane, view.scroll_px_s)
            entry = min(entries, key=lambda item: abs(item[1] - end), default=None)
            if entry is not None and (lane.strip_here >= params.strip_hold_level or entry[0] <= now):
                self._rival_jump_strip = (current, entry)
        tracked = self._rival_jump_strip
        if tracked is None or tracked[0] != current or not any(item is tracked[1] for item in self._strip_times[current]):
            self._rival_jump_strip = None
            return None
        if self._manual_trail is not None:
            return None
        if self._manual_actions or any(item is not None for item in (self._crossing, self._vault, self._transit, self._trail_exit)):
            return None
        if self._busy(current, now):
            return None
        clear = tracked[1][1] + self._strip_clear_s()
        jump = max(now + self._wait(now, params.sequence_gap_s), clear + 0.005 - params.input_latency_s)
        if self._last_jump_at is not None:
            jump = max(jump, self._last_jump_at + self._rejump_s())
        if jump + params.input_latency_s > clear + 0.15 or jump - now >= 1.5 * step_s:
            return None
        reach, land = jump + params.input_latency_s, jump + self._air_s()
        side = next((
            index for index in (current - 1, current + 1)
            if 0 <= index < len(view.lanes)
            and any(enter <= land and leave > reach for enter, leave in self.obstacles.long_windows(index))
        ), None)
        if side is None or not self._side_vault_safe(view, current, now, jump - now, jump, step_s):
            return None
        self.press_delay_s = jump - now
        action = self._jump(now, self.press_delay_s)
        if action == JUMP:
            self.key_gap_s = params.sequence_gap_s
            self.note = f"post-strip rival jump {side}"
            if params.manual_trail_assist:
                self._manual_jump_until = jump + self._air_s() + params.plan_margin_s
        return action

    def _manual_trail_action(self, view: LaneView, current: int, now: float, step_s: float) -> int | None:
        """Jump the first strip's obstacle; leave the double-trail maneuver to the player."""
        params = self.params
        pickup = self._last_pickup
        if self._manual_jump_until is not None:
            if now < self._manual_jump_until:
                self.note = "manual trail: player exit"
                return STAY
            self._manual_jump_until = None
        if self._manual_strip_after is not None:
            if pickup is None or pickup[1] <= self._manual_strip_after:
                return None
            self._manual_strip_after = None
        trail = self._manual_trail
        if trail is None:
            own = view.lanes[current]
            home = current if own.strip_gap is not None or own.strip_here >= params.strip_hold_level else None
            if home is None and pickup is not None and 0 <= now - pickup[1] <= 2.0:
                home = pickup[0]
            if home is None or any(
                item is not None for item in (self._crossing, self._vault, self._transit, self._trail_exit, self._hop)
            ):
                return None
            candidates = (current,) if abs(current - home) == 1 else (home - 1, home + 1)
            for target in candidates:
                if not 0 <= target < len(view.lanes) or abs(target - home) != 1:
                    continue
                lane = view.lanes[target]
                if max(lane.trail, lane.trail_here) < params.trail_hold_level:
                    continue
                windows = sorted(window for window in self.obstacles.long_windows(target) if window[1] > now)
                if len(windows) < 2:
                    continue
                if windows[1][0] <= now:
                    continue
                self._manual_trail = trail = _ManualTrail(home, target, windows[1][1])
                self._air_trailed = self._trail_held = self._trail_cone_exit = None
                self._rival_jump_strip = None
                self._last_center_at = None
                break
        if trail is None:
            return None
        into_trail = MOVE_UP if trail.target < trail.home else MOVE_DOWN
        if current == trail.target or into_trail in self._manual_actions:
            self._manual_trail = trail = trail._replace(entered=True)
        if trail.entered and (current == trail.target or self._busy(current, now)):
            self.note = "manual trail: player control"
            return STAY
        if not trail.entered and current == trail.home and (now < trail.clears_at or self._busy(current, now)):
            if trail.first_jump_at is None and not self._manual_actions and not self._busy(current, now):
                normal_wait = self._wait(now)
                wait = self._wait(now, params.sequence_gap_s)
                press = now + wait + params.input_latency_s
                lead = self.obstacles.next_arrival(current, press)
                clear = self._strip_clear_at(current, press, press + lead)
                recent_strip = any(
                    front <= press and 0 <= press - (end + self._strip_clear_s()) <= 0.5
                    for front, end, _ in self._strip_times[current]
                )
                recent_pickup = pickup is not None and pickup[0] == current and 0 <= now - pickup[1] <= 2.0
                known_end = clear is not None or (
                    not on_strip(view, params) and (recent_strip or recent_pickup)
                )
                horizon = params.lane_change_s + params.late_dodge_margin_s + step_s
                if (
                    known_end and math.isfinite(lead) and lead <= horizon
                    and self._short(current) and self._jumpable(current, press)
                    and (clear is None or clear <= press + lead - params.jump_rise_s / 2 + 1e-9)
                ):
                    action = self._jump_after_strip(lead, now, wait, step_s, clear)
                    if action == JUMP:
                        if self.press_delay_s < normal_wait:
                            self.key_gap_s = params.sequence_gap_s
                        self._manual_trail = trail._replace(first_jump_at=self._last_jump_at)
                        self.note = "manual trail: first obstacle jump"
                        return action
            self.note = "manual trail wait"
            return STAY
        self._manual_trail = None
        self._manual_strip_after = now
        self.note = "manual trail: next strip"
        return None

    def _rival_trail_jump(
        self, view: LaneView, lane: int, now: float, step_s: float, scores: list[float],
    ) -> int | None:
        """Jump from a joined trail and leave it in the air before the measured rival arrives."""
        params = self.params
        if any(
            item.strip_here >= params.strip_hold_level
            or (item.strip_gap is not None and time_to(item.strip_gap, view.scroll_px_s) <= self._air_s() + params.exit_clear_s)
            for item in view.lanes
        ):
            return None
        if not self._rival_next(lane, now):
            return None
        rivals = [enter for enter, _ in self.obstacles.rivals(lane) if enter > now]
        if not rivals:
            return None
        rival = min(rivals)
        if rival > now + 1.5 or self._trail_following(lane, now) < rival - 1e-6:
            return None
        latency = params.input_latency_s
        spare = max(self._trail_spare(), params.rival_exit_margin_s)
        jump = rival - spare - params.leave_lane_s - params.plan_margin_s - params.sequence_gap_s - latency - step_s
        earliest = now + self._wait(now)
        if self._last_jump_at is not None:
            earliest = max(earliest, self._last_jump_at + self._rejump_s())
        if jump < earliest:
            return None
        land = jump + self._air_s()
        key = jump + latency + params.sequence_gap_s
        if key > land - params.plan_margin_s:
            return None
        blocked = tuple(index for index, item in enumerate(view.lanes) if item.obstacle_here > 0)
        way_out = self._trail_way_out(
            lane, key, key, land - params.land_clear_s, land, scores, strict=True, exclude=blocked,
        )
        if way_out is None:
            return None
        if jump - now >= step_s:
            self.note = "trail rival jump wait"
            return STAY
        self.press_delay_s = jump - now
        action = self._jump(now, jump - now)
        if action == JUMP:
            self._trail_exit = (lane, way_out[1], key - latency, jump)
            self._trail_exit_strict = True
            self._air_trailed = None
            self.note = f"trail rival jump, out {way_out[1]}"
        return action

    def _trail_spare(self) -> float:
        """The margin a car leaving a trail keeps before the rival car: trail_rival_margin_s if set."""
        params = self.params
        return params.rival_exit_margin_s if params.trail_rival_margin_s is None else params.trail_rival_margin_s

    def _trail_following(self, lane: int, low: float) -> float:
        """When the first obstacle in `lane` that a jump is not clear of, the car being low again at `low`, reaches
        the car; inf if none is in sight."""
        return min((enter for enter, leave in self.obstacles.windows(lane) if leave > low), default=math.inf)

    def _trail_way_out(
        self,
        lane: int,
        first: float,
        last: float,
        low: float,
        land: float,
        scores: Sequence[float] | None = None,
        prefer: int | None = None,
        strict: bool = False,
        exclude: Sequence[int] = (),
    ) -> tuple[float, int] | None:
        """The latest time from `first` to `last` at which a lane key may reach the game to take the car out of
        `lane` into a neighbour, and that neighbour (`prefer` if it is one, else the one scoring best); None if
        there is none.

        The neighbour has to be clear from when the car is in it until exit_clear_s after that or after the landing
        at `land` of the jump the car is in the air from, whichever is later, but for whatever has gone from beside
        the car by `low`, which the jump clears. The time is kept plan_edge_s inside the run of those that work
        where it can be.
        """
        params = self.params

        def clear(key: float) -> list[int]:
            start = key + params.enter_lane_s - params.plan_margin_s
            if not strict:
                start = max(start, low)
            end = max(key, land) + params.exit_clear_s
            return [
                side
                for side in (lane - 1, lane + 1)
                if 0 <= side < self.obstacles.lanes and side not in exclude and not self.obstacles.blocked(side, start, end)
            ]

        if last < first:
            return None
        sides: list[int] = []
        key = first
        for tick in range(math.floor((last - first) / PLAN_TICK_S + 1e-6), -1, -1):
            key = first + tick * PLAN_TICK_S
            sides = clear(key)
            if sides:
                break
        if not sides:
            return None
        inner = key - params.plan_edge_s
        if inner >= first:
            kept = [side for side in clear(inner) if side in sides]
            if kept:
                key, sides = inner, kept
        if prefer is not None and prefer in sides:
            return key, prefer
        return key, max(sides, key=lambda side: 0.0 if scores is None else scores[side])

    def _trail_air_exit(self, view: LaneView, current: int, now: float, step_s: float) -> int | None:
        """The lane key out of the trail of a trail stay jump that leaves it in the air (see _trail_stay), planned
        again at every look from what has been seen since, or None until it is due.

        The plan is dropped once the car is not in the trail's lane or another key has been sent since the jump. If
        the trail lane turns out clear from the landing for a last-moment dodge, the car lands in it instead; if no
        way out works any more, the key goes out as planned.
        """
        if self._trail_exit is None:
            return None
        params = self.params
        lane, side, due, jump = self._trail_exit
        if current != lane or self._last_key_at != jump or (not self._trail_exit_strict and now > due + step_s):
            self._trail_exit = None
            self._trail_exit_strict = False
            return None
        latency = params.input_latency_s
        land = jump + self._air_s()
        low = land - params.land_clear_s
        following = self._trail_following(lane, low)
        spare = max(self._trail_spare(), params.rival_exit_margin_s) if self._trail_exit_strict else self._trail_spare()
        first = max(jump + latency + params.sequence_gap_s, now + latency)
        last = min(following - spare - params.leave_lane_s - params.plan_margin_s, land - params.plan_margin_s)
        if self._trail_exit_strict:
            last = min(last, max(first, due + latency))
        blocked = tuple(index for index, item in enumerate(view.lanes) if item.obstacle_here > 0) if self._trail_exit_strict else ()
        fresh = self._trail_way_out(
            lane, first, last, low, land, prefer=side, strict=self._trail_exit_strict, exclude=blocked,
        )
        if fresh is not None:
            due, side = fresh[0] - latency, fresh[1]
            self._trail_exit = (lane, side, due, jump)
        elif not self._trail_exit_strict and following >= land + params.lane_change_s + params.late_dodge_margin_s + step_s + spare:
            self._trail_exit = None
            self._trail_exit_strict = False
            self.note = "trail stay landing"
            return None
        if due - now >= step_s:
            return STAY if self._trail_exit_strict else None
        uncertain = self._trail_exit_strict and fresh is None
        self._trail_exit = None
        self._trail_exit_strict = False
        if uncertain:
            entry = now + latency + params.enter_lane_s - params.plan_margin_s
            if side in blocked or self.obstacles.blocked(side, entry, max(now + latency, land) + params.exit_clear_s):
                self.note = "trail air exit blocked"
                return STAY
        self.note = f"trail air exit {side}" + (" (unverified)" if uncertain else "")
        self.key_gap_s = params.sequence_gap_s
        return self._move(lane, side, now, self._wait(now, params.sequence_gap_s), due - now)

    def _chain_jump(self, lead: float, latest: float, now: float, wait: float, step_s: float) -> int:
        """Jump the first of a chain of cones so as to land as soon as it has passed, for the most time before the
        next: the key reaches the game chain_margin_s inside the late bound, timed within the step if that falls
        before the next look. `lead` is from when a key sent `wait` after this look would reach the game."""
        delay = max(0.0, lead - latest + self.params.chain_margin_s)
        if delay >= step_s:
            return STAY
        self.press_delay_s = wait + delay
        return self._jump(now, self.press_delay_s)

    def _short(self, lane: int) -> bool:
        """The nearest obstacle ahead in `lane` is short enough to clear in one jump."""
        params = self.params
        return (
            self.obstacles.length(lane) <= params.max_jump_length_px
            and self._latest_lead(lane) >= params.jump_rise_s
        )

    def _rival_next(self, lane: int, when: float) -> bool:
        """The next obstacle to reach the car in `lane` from `when` is too long to jump, and not long enough to be
        left to pass under a car on the ground (see ground_long_px): a rival car. Nothing may be beside the car then,
        as the length is that of the nearest obstacle ahead, which is kept until it has passed."""
        params = self.params
        length = self.obstacles.length(lane)
        return (
            self.obstacles.until(lane, when) > 0.0
            and length > params.max_jump_length_px
            and (params.ground_long_px is None or length < params.ground_long_px)
        )

    def _cones_ahead(self, lane: LaneSummary) -> int:
        """Obstacles in sight ahead in `lane` short enough to jump: cones and debris, not rival cars."""
        return sum(1 for _gap, length in lane.obstacles if length <= self.params.max_jump_length_px)

    def _two_lane_exit(self, trail: int, lanes: tuple[LaneSummary, ...], speed: float | None) -> bool:
        """In strip_trail_only, whether leaving a trail in lane `trail` for the next strip would need a move across
        two lanes: the soonest strip in sight, or with none, the lane where the next one most likely appears, is two
        lanes from it. Late two-lane exits met a cone at the strip's front and lost the strip (10 of 80 runs)."""
        if not self.params.strip_trail_only:
            return False
        seen = [(time_to(lane.strip_gap, speed), index) for index, lane in enumerate(lanes) if lane.strip_gap is not None]
        target = min(seen)[1] if seen else self.predicted_strip_lane()
        return target is not None and abs(trail - target) >= 2

    def _far_trail_step(
        self, current: int, lanes: tuple[LaneSummary, ...], until: list[float], press: float
    ) -> int | None:
        """With trail_reach_lanes 2 or strip_trail_only, the middle lane, for a car in an edge lane with a rival's
        trail in the far edge lane that is still far enough off to join after the trail-join hold (none with
        strip_trail_only) and two lane changes, and the middle lane clear until then; None otherwise."""
        params = self.params
        only = params.strip_trail_only
        if (params.trail_reach_lanes < 2 and not only) or len(lanes) != 3 or current == 1:
            return None
        far, middle = 2 - current, 1
        if only:
            hold = 0.0
        else:
            hold = (
                params.min_hold_s
                if (params.steady_lanes and not params.quick_trail_crossing) or params.trail_join_hold_s is None
                else params.trail_join_hold_s
            )
        stay_s = hold + 2 * params.lane_change_s
        if max(lanes[far].trail, lanes[far].trail_here) < params.trail_hold_level or self._short(far):
            return None  # no rival car at the head of a trail there
        if until[far] < stay_s + params.trail_min_s or self.obstacles.blocked(middle, press, press + stay_s):
            return None
        return middle

    def _clearer_lane(
        self,
        current: int,
        lanes: tuple[LaneSummary, ...],
        free: list[int],
        scores: list[float],
        predicted: int | None,
    ) -> int | None:
        """With ahead_cone_cost set, the best free neighbour with fewer cones in sight ahead than the car's lane
        that scores switch_margin better and is no farther from the lane where the next strip most likely
        appears; None if none."""
        params = self.params
        if params.ahead_cone_cost is None:
            return None
        cones = self._cones_ahead(lanes[current])
        options = [
            index
            for index in free
            if self._cones_ahead(lanes[index]) < cones
            and scores[index] >= scores[current] + params.switch_margin
            and (predicted is None or abs(index - predicted) <= abs(current - predicted))
        ]
        return max(options, key=lambda index: scores[index]) if options else None

    def _latest_lead(self, lane: int) -> float:
        """The longest a jump key may reach the game before the nearest obstacle ahead in `lane` reaches the car
        without the car coming down on it: the car is low again land_clear_s before it lands."""
        params = self.params
        return self._air_s() - params.input_latency_s - params.land_clear_s - self.obstacles.pass_time(lane)

    def _jumpable(self, lane: int, press: float) -> bool:
        """A jump clears the nearest obstacle in `lane` and lands in time to deal with the one after it."""
        if not self._short(lane):
            return False
        params = self.params
        # Landing at the earliest, just as the obstacle clears the rear of the car, leaves the most time.
        landed = press + self.obstacles.next_arrival(lane, press) + self.obstacles.pass_time(lane)
        rearm = params.jump_rise_s + params.input_latency_s + params.step_s
        return not self.obstacles.blocked(lane, landed + 0.01, landed + rearm)

    def _through_middle(self, current: int, lane_count: int, press: float, step_s: float) -> int | None:
        """From an edge lane, the far edge lane if the car can cross the middle lane in time to reach it."""
        params = self.params
        if lane_count != 3 or current == 1:
            return None
        middle, far = 1, 2 - current
        # The second key follows the first by sequence_gap_s, at the first look once the lane change is done.
        second = press + max(params.sequence_gap_s, params.lane_change_s) + step_s
        half_change = params.lane_change_s / 2
        if self.obstacles.blocked(middle, press + params.enter_lane_s - params.plan_margin_s, second + half_change):
            return None
        settle = params.lane_change_s + params.late_dodge_margin_s + step_s
        if self.obstacles.blocked(far, second, second + settle):
            return None
        return far

    def _jump_now(self, lead: float, latest: float, step_s: float, later: float | None = None) -> bool:
        """Press at the look nearest the middle of the window [jump_rise_s, latest] of clean jumps; `later` is
        the lead at the next look, step_s less than this one's unless given."""
        rise = self.params.jump_rise_s
        if later is None:
            later = lead - step_s
        if lead <= min(latest, (rise + latest) / 2 + (lead - later) / 2):
            return True
        # No later look falls inside the window: take whichever of this look and the next misses it by less.
        return later < rise and lead - latest < rise - later

    def _jump_after_strip(
        self,
        lead: float,
        now: float,
        wait: float,
        step_s: float,
        clear_at: float | None,
        before_s: float | None = None,
        emergency: bool = False,
        lane: int | None = None,
        commit: bool = True,
    ) -> int:
        """Jump the obstacle after a strip at the last safe moment, but not before the strip has passed the car.
        The obstacle is in `lane`, the car's lane by default.

        The key reaches the game strip_jump_lead_s (or `before_s`) before the obstacle, or later if the strip has not
        passed by then (`clear_at`). If full pickup leaves less than min_jump_lead_s, attempt the jump at clearance
        provided at least half the rise time remains; it may still be too late to clear the cone. The window is
        often shorter than a step, so the key is timed within the step through `press_delay_s`; with
        strip_jump_commit_s (and `commit`), also a key due up to that long after this look's earliest, rather than
        waiting for a look that may come late. An impossible window returns STAY rather than clipping the strip.
        """
        params = self.params
        if lead < params.jump_rise_s / 2:
            return STAY  # far too late to leave the ground; a jump now would only break the chain
        # Seconds after the earliest possible key.
        target = min(
            lead - (params.strip_jump_lead_s if before_s is None else before_s), lead - params.min_jump_lead_s
        )
        if clear_at is not None:
            jump_lane = self._current_lane if lane is None else lane
            if params.early_post_strip_jump and jump_lane is not None:
                latest = self._latest_lead(jump_lane)
                rearm = 0.0 if self._last_jump_at is None else self._last_jump_at + self._rejump_s() - now - wait
                target = max(0.0, clear_at + 0.005 - (now + wait + params.input_latency_s), lead - latest, rearm)
            else:
                target = max(target, clear_at - (now + wait + params.input_latency_s))
            if target > lead - params.jump_rise_s / 2 + 1e-9:
                self.note = "strip hold: jump blocked"
                return STAY
        commit = params.strip_jump_commit_s if commit else None
        if target >= 1.5 * step_s and (commit is None or target >= commit):
            return STAY  # a later look still makes it
        self.press_delay_s = wait + max(0.0, target)
        action = self._jump(now, self.press_delay_s, allow_strip_exit=emergency)
        if action == JUMP and clear_at is not None and target > lead - params.min_jump_lead_s + 1e-9:
            self.note = "post-strip jump: tight gap"
        return action

    def _step_interval(self, now: float) -> float:
        if self._last_act_at is not None and 0.03 <= now - self._last_act_at <= 0.5:
            self._intervals.append(now - self._last_act_at)
        self._last_act_at = now
        return float(np.median(self._intervals)) if len(self._intervals) >= 3 else self.params.step_s

    def _score(
        self, index: int, current: int, lane: LaneSummary, danger: float, trails_matter: bool, trail_phase: bool = False
    ) -> float:
        params = self.params
        value = params.strip_value * (
            lane.strip_here + sum(w * level for w, level in zip(params.strip_zone_weights, lane.strip))
        )
        if trail_phase:
            # The rival car at the head of a trail is what makes the lane look dangerous; drafting it is the point.
            value += params.early_trail_value * max(lane.trail, lane.trail_here)
        elif trails_matter:
            value += params.trail_value * max(lane.trail, lane.trail_here) * (1.0 - min(1.0, danger))
        value -= danger
        if params.ahead_cone_cost is not None:
            value -= params.ahead_cone_cost * self._cones_ahead(lane)
        value -= params.lane_change_cost * abs(index - current)
        if index == config.LANE_COUNT // 2:
            value += params.center_bias
        return value

    def _busy(self, current: int, now: float) -> bool:
        """True while a lane change is still under way or the car is in the air."""
        params = self.params
        if self._pending is not None:
            target, pressed_at = self._pending
            # The tracked lane switches as soon as the key is sent, but the car takes lane_change_s to get there.
            elapsed = now - pressed_at
            if elapsed < params.lane_change_s or (current != target and elapsed < 2 * params.lane_change_s):
                return True
            self._pending = None
        return self._last_jump_at is not None and now - self._last_jump_at < self._air_s()

    def _landing_jump(self, view: LaneView, current: int, now: float, step_s: float) -> int:
        """In the air with the jump re-armed before the next look: time the next jump key for when the game takes
        it if that is nearer the middle of the window of clean jumps over the cone coming next in the car's lane
        than the next look, or, with more cones close behind that one, for when it lands the car just clear of
        it if that comes before the next look.

        A strip under the car is ridden to its end first. The next look decides instead if it can still move the
        car onto a strip or dodge into a clear lane beside it, which it prefers to jumping.
        """
        params = self.params
        if self._pending is not None or self._last_jump_at is None or not self._short(current):
            return STAY
        wait = self._wait(now)
        send = max(now + wait, self._last_jump_at + self._rejump_s())
        next_look = now + step_s
        if send >= next_look:
            return STAY
        press = send + params.input_latency_s
        lead = self.obstacles.next_arrival(current, press)
        if lead < params.jump_rise_s / 2:
            return STAY
        clear = self._strip_clear_at(current, press, press + lead)
        if clear is not None:
            return self._jump_after_strip(lead, now, send - now, step_s, clear)
        later = lead - (next_look - send)
        latest = self._latest_lead(current)
        delay = send - now
        if self._jumpable(current, press):
            if not self._jump_now(lead, latest, step_s, later):
                return STAY
        else:
            # More cones close behind: land as soon as this one has passed (see _chain_jump).
            delay += max(0.0, lead - latest + params.chain_margin_s)
            if delay >= step_s:
                return STAY
        if self._strip_plan(
            current,
            view.lanes,
            view.scroll_px_s,
            now,
            max(step_s, self._wait(now, params.sequence_gap_s)),
            latest=False,
            air=True,
        ) is not None:
            return STAY
        if later >= params.lane_change_s:
            # The next look moves to a free lane beside the car rather than jump; it can if this is too late.
            pressed = next_look + params.input_latency_s
            free_for = max(params.exit_clear_s, params.lane_change_s + params.early_dodge_s + step_s)
            sides = [index for index in (current - 1, current + 1) if 0 <= index < len(view.lanes)]
            if any(not self.obstacles.blocked(index, pressed, pressed + free_for) for index in sides):
                return STAY
        self.press_delay_s = delay
        return self._jump(now, delay)

    def _air_s(self) -> float:
        """How long after its key a jump lands, at the speed last read."""
        return air_time_s(self.params, self._kmh)

    def _landing_low(self) -> float:
        """land_clear_s before the last jump lands: whatever has gone from beside the car by then, the jump
        cleared. -inf before the first jump."""
        if self._last_jump_at is None:
            return -math.inf
        return self._last_jump_at + self._air_s() - self.params.land_clear_s

    def _air_steer(self, view: LaneView, current: int, now: float, step_s: float) -> int | None:
        """In the air, the first key of a move onto the soonest strip in another lane if it is due before the next
        look and the car could not ride that strip in full by moving only once it has landed; None otherwise.

        The game takes lane keys in the air from 0.10 s after the jump key until the car lands, so keys follow
        the jump key sequence_gap_s later at the soonest, and the car is moved over whatever the jump clears (see
        _strip_plan). A strip coming in the car's own lane first is left to the rules on the ground.
        """
        params = self.params
        if (
            self._last_jump_at is None
            or self._pending is not None
            or self._crossing is not None
            or self._vault is not None
        ):
            return None
        land = self._last_jump_at + self._air_s()
        if now >= land:
            return None
        lanes, speed = view.lanes, view.scroll_px_s
        wait = self._wait(now, params.sequence_gap_s)
        # A key that takes the car off a strip it is over waits until the strip has passed, as on the ground.
        press = now + wait + params.input_latency_s
        clear_at = self._strip_clear_at(current, press, press)
        start = wait if clear_at is None else max(wait, clear_at - params.input_latency_s - now)
        trail_jump = self._trail_cone_exit == (current, self._last_jump_at)
        exit_by = self._trail_cone_exit_by(current, self._last_jump_at) if trail_jump else None
        plan = self._strip_plan(current, lanes, speed, now, start, latest=trail_jump, air=True, exit_by=exit_by)
        if plan is None or plan[0] >= step_s:
            return None
        own, other = lanes[current].strip_gap, lanes[plan[2]].strip_gap
        if own is not None and other is not None and own <= other:
            return None
        # The first look on the ground: if a move from there still makes the strip, the ground rules make it, as
        # long as it still would plan_edge_s later. That look reads the obstacles afresh, and runs 035952Z and
        # 040957Z were hit after handing over moves with less than 0.01 s to spare that it then found too late.
        landed = step_s * math.ceil((land - now) / step_s - 1e-9) + params.plan_edge_s
        ground = self._strip_plan(
            current, lanes, speed, now, max(start, landed), latest=False, air=True, exit_by=exit_by
        )
        if ground is not None and ground[2] == plan[2]:
            return None
        self.key_gap_s = params.sequence_gap_s
        self.note = f"air steer {plan[2]}"
        return self._follow(plan, current, now, wait, step_s, [])

    def _air_trail(self, view: LaneView, current: int, now: float, step_s: float) -> int | None:
        """With air_trail, in the air with no strip in reach: the key into a neighbouring lane with a rival car's
        trail if it is due before the next look; None otherwise (see AdvisorParams.air_trail).

        The key goes out while the car is in the air, no later than a vault's key back, so the car is carried over
        whatever it passes on the way. The trail lane must be clear from when the car is over it until its rival
        car, which must come at least air_trail_min_s after that and lane_change_s after the landing, and a lane
        beside it must let the car hop out before that rival. The trail drafting longest is taken.
        """
        params = self.params
        if (
            not params.air_trail
            or self._last_jump_at is None
            or any(busy is not None for busy in (self._pending, self._crossing, self._vault, self._transit))
        ):
            return None
        lanes, speed = view.lanes, view.scroll_px_s
        if on_strip(view, params) or any(
            lane.strip_gap is not None and time_to(lane.strip_gap, speed) <= params.strip_reach_s for lane in lanes
        ):
            return None
        jump, gap = self._last_jump_at, params.sequence_gap_s
        land = jump + self._air_s()
        wait = self._wait(now, gap)
        first = max(now + wait, jump + params.vault_lane_key_s)
        if first - now >= step_s:
            return None
        best: tuple[float, int, float] | None = None
        for target in (current - 1, current + 1):
            if not 0 <= target < len(lanes) or max(lanes[target].trail, lanes[target].trail_here) < params.trail_hold_level:
                continue
            if first > land - params.vault_back_s:
                continue
            over = first + params.input_latency_s + params.enter_lane_s
            rival = min((enter for enter, _clears in self.obstacles.rivals(target) if enter > over), default=None)
            if rival is None or rival - land < params.lane_change_s:
                continue
            if self._free_from(target, over - params.plan_margin_s) < rival - 1e-9:
                continue
            # The hop is keyed on the ground, at the first look after the landing at worst.
            hop_press = max(first + gap, land) + step_s + params.input_latency_s
            if not self._air_trail_exit(target, hop_press, rival):
                continue
            drafting = rival - over
            if drafting >= params.air_trail_min_s and (best is None or drafting > best[0]):
                best = (drafting, target, rival)
        if best is None:
            return None
        drafting, target, rival = best
        self._air_trailed = (target, rival)
        self._air_trail_after_strip = (
            self._last_pickup is not None
            and self._last_pickup[0] == current
            and now - self._last_pickup[1] <= 2.0
        )
        self.key_gap_s = gap
        self.note = f"air trail {target} {drafting:.2f}"
        return self._move(current, target, now, wait, first - now)

    def _air_trail_exit(self, target: int, press: float, rival: float) -> bool:
        """Whether the car, keyed out of an air trail's lane by `press`, leaves it rival_exit_margin_s before its
        rival car into a neighbour that is clear, clears behind what is in it, or has a cone it can jump in time
        (see _hop_exit)."""
        params = self.params
        margin, spare = params.plan_margin_s, params.rival_exit_margin_s
        if press + params.leave_lane_s + margin + spare > rival:
            return False
        earliest = press + params.sequence_gap_s
        if self._last_jump_at is not None:
            earliest = max(earliest, self._last_jump_at + self._rejump_s() + params.input_latency_s)
        entry = press + params.enter_lane_s - margin
        for lane in (target - 1, target + 1):
            if not 0 <= lane < self.obstacles.lanes:
                continue
            windows = sorted((enter, leave) for enter, leave in self.obstacles.windows(lane) if leave > entry)
            if not windows:
                return True
            arrive, leave = windows[0]
            if leave - params.enter_lane_s + margin + params.leave_lane_s + margin + spare <= rival:
                return True
            if arrive > entry and self._short(lane) and arrive - earliest >= params.min_jump_lead_s:
                if self._jumpable(lane, earliest):
                    return True
        return False

    def _rejump_s(self) -> float:
        """How soon after the last jump key the game takes another: once the car is about to land."""
        return max(self.params.rejump_s, self._air_s() + self.params.rejump_margin_s)

    def _may_switch(
        self, current: int, target: int, now: float, hold_s: float | None = None, reversal: bool = True
    ) -> bool:
        """Lane discipline for optional moves: hold a lane for a while and do not reverse straight back."""
        if self._last_move_at is None:
            return True
        since = now - self._last_move_at
        direction = 1 if target > current else -1
        if since < (self.params.min_hold_s if hold_s is None else hold_s):
            return False
        return not (reversal and direction == -self._last_direction and since < self.params.reversal_hold_s)

    def _wait(self, now: float, gap: float | None = None) -> float:
        """Seconds until the key cooldown, or the shorter `gap` of a planned sequence, has passed."""
        if self._last_key_at is None:
            return 0.0
        return max(0.0, self._last_key_at + (self.params.key_cooldown_s if gap is None else gap) - now)

    def _strip_lane_jump(self, view: LaneView, current: int, now: float, step_s: float) -> int | None:
        """In strip_trail_only, with the soonest strip in sight (or being passed) in a lane other than the car's:
        the jump over the first obstacle after that strip in the strip's lane, timed from the strip's end, whatever
        lane the car is in (owner decision: a missed strip ends the run, so jumps follow the strip's lane only).
        STAY when no such jump is due at this look; None with no strip in sight or one in the car's own lane."""
        params = self.params
        clear = self._strip_clear_s()
        best: tuple[float, int, float] | None = None
        for index, times in enumerate(self._strip_times):
            if index >= len(view.lanes):
                break
            lane = view.lanes[index]
            visible = lane.strip_gap is not None or lane.strip_here >= params.strip_hold_level
            for front, end, count in times:
                if end + clear <= now or (count < 2 and not visible):
                    continue
                if best is None or front < best[0]:
                    best = (front, index, end)
        if best is None or best[1] == current:
            return None
        _front, strip_lane, end = best
        wait = self._wait(now)
        press = now + wait + params.input_latency_s
        long_fronts = {enter for enter, _leave in self.obstacles.long_windows(strip_lane)}
        after = min(
            (enter for enter, _leave in self.obstacles.windows(strip_lane) if enter >= end - 0.05 and enter > press),
            default=math.inf,
        )
        self._strip_jump_due = after
        if not math.isfinite(after) or after in long_fronts:
            return STAY  # nothing after the strip to jump, or a rival car too long to jump
        # Committed ahead only from the strip's lane: from another, the key into it (and anything in the car's own
        # lane meanwhile) must still be free to go at the next look.
        action = self._jump_after_strip(
            after - press, now, wait, step_s, end + clear, lane=strip_lane, commit=strip_lane == current
        )
        if action == JUMP:
            self.note = "strip lane: post-strip jump"
        else:
            self.press_delay_s = 0.0
            if self.note == "strip hold: jump blocked":
                # No jump there can clear that obstacle: holding the car's own jumps for it only adds a hit here.
                self._strip_jump_due = math.inf
        return action

    def _strip_jump_clash(self, now: float) -> bool:
        """A jump sent from this look would leave the car unable to jump again before the key over the obstacle
        after the strip in sight, in its lane, must be sent."""
        params = self.params
        due = self._strip_jump_due
        if not math.isfinite(due):
            return False
        send = now + self.press_delay_s
        return send + self._rejump_s() > due - params.min_jump_lead_s - params.input_latency_s

    def _yield_jump(self, current: int, now: float, step_s: float) -> int:
        """While holding off after the player's keys, still jump a short obstacle coming in the car's lane once their
        jump can be followed by another and their lane change is done (runs 085122Z, 085529Z landed a vault in
        front of a cone with nothing sent)."""
        params = self.params
        if self._last_jump_at is not None and self._last_jump_at + self._rejump_s() > now + step_s:
            return STAY
        if self._last_move_at is not None and now - self._last_move_at < params.lane_change_s:
            return STAY
        if not self._short(current):
            return STAY
        wait = self._wait(now)
        lead = self.obstacles.next_arrival(current, now + wait + params.input_latency_s)
        if not math.isfinite(lead):
            return STAY
        action = self._jump_after_strip(lead, now, wait, step_s, None)
        if action == JUMP:
            self.note = "player's keys: cone jump"
        return action

    def _move(self, current: int, target: int, now: float, wait: float, delay: float = 0.0) -> int:
        """Change lane toward `target`, sending the key `delay` after this look (or once the cooldown allows)."""
        if target == current:
            return STAY
        params = self.params
        if params.strip_trail_only:
            # Never into an obstacle in the lane being entered, from entering it until lane_land_clear_s after
            # the lane change; in the air, only what is still there once the car has landed counts.
            entered = current + (1 if target > current else -1)
            press = now + max(wait, delay) + params.input_latency_s
            start = max(press + params.enter_lane_s - params.plan_margin_s, self._landing_low())
            end = press + params.lane_change_s + params.lane_land_clear_s
            if self.obstacles.blocked(entered, start, end):
                self._crossing = self._transit = None
                self.note = "lane blocked"
                own = self.obstacles.next_arrival(current, now + wait + params.input_latency_s)
                if self.obstacles.until(current, now) > 0.0 and math.isfinite(own) and self._short(current):
                    return self._jump_after_strip(own, now, wait, self._step_s, None)
                if self.obstacles.until(current, now) > params.lane_change_s + params.plan_margin_s:
                    return STAY
        if delay > wait:
            self.press_delay_s = delay
        pressed_at = now + max(wait, delay)
        self._last_direction = target - current
        self._last_move_at = pressed_at
        self._last_key_at = pressed_at
        self._pending = (target, pressed_at)
        return MOVE_DOWN if target > current else MOVE_UP

    def _jump(self, now: float, wait: float, allow_strip_exit: bool = False) -> int:
        rejump = self._rejump_s()
        if self._last_jump_at is not None and self._last_jump_at + rejump > now + wait:
            # Lane keys are taken once the car has landed, but a jump key only once the game re-arms the jump.
            wait = self._last_jump_at + rejump - now
            self.press_delay_s = max(self.press_delay_s, wait)
        current = self._current_lane
        if current is not None:
            # Emergency jumps obey strip priority too; an unmeasured strip end is not clearance.
            reach = now + wait + self.params.input_latency_s
            clear = self._strip_clear_at(current, now, reach + 1e-9)
            beside = current < len(self._strip_beside) and self._strip_beside[current]
            if not allow_strip_exit and ((clear is not None and clear > reach + 1e-9) or (beside and clear is None)):
                self.note = "strip hold: jump blocked"
                return STAY
        self._last_key_at = self._last_jump_at = now + wait
        return JUMP

    def _may_vault(self, view: LaneView, state: HudState | None, after: float) -> bool:
        """Vaulting is on, the car is fast enough, no move across two lanes is under way, and no strip is in
        sight, beside the car in any lane, or still to be cleared after `after` (with vault_strip_margin_s set,
        only the strips around each vault's own jump count: see _vault_strips_clear)."""
        params = self.params
        if not params.vault or state is None or (state.velocity_kmh or 0.0) < params.vault_min_kmh:
            return False
        if self._transit is not None or self._crossing is not None:
            return False
        if params.vault_strip_margin_s is not None:
            return True
        if any(lane.strip_gap is not None or lane.strip_here >= params.strip_hold_level for lane in view.lanes):
            return False
        clear = self._strip_clear_s()
        return not any(end + clear > after for times in self._strip_times for _front, end, _seen in times)

    def _vault_strips_clear(self, jump: float) -> bool:
        """With vault_strip_margin_s set: no strip in any lane is in the way of a vault whose jump key is sent at
        `jump`: still beside the car when the key reaches the game, or reaching the car before the margin after the
        latest landing (so a key lost in the air cannot leave the car on one either)."""
        margin = self.params.vault_strip_margin_s
        if margin is None:
            return True
        params = self.params
        reach = jump + params.input_latency_s
        until = self._vault_landing(reach)[1] + margin
        clear = self._strip_clear_s()
        return not any(
            front < until and end + clear > reach + 1e-3
            for times in self._strip_times
            for front, end, _seen in times
        )

    def _vault_landing(self, reach: float) -> tuple[float, float]:
        """The earliest and the latest landing of a jump whose key reaches the game at `reach`."""
        params = self.params
        later = self._air_s() - params.airborne_s
        return reach + params.vault_land_s + later, reach + params.airborne_s + later

    def _vault_safe(
        self, home: int, rival: int, jump: float, now: float, before: bool = True, over_until: float | None = None
    ) -> bool:
        """A vault from `home` over `rival` with the jump key sent at `jump` lands clear: in the car's own lane,
        and in the rival's lane or the one beyond the car's own should a lane key be lost in the air. With
        `before`, nothing reaches the car in its own lane before it is off the ground either. With `over_until`,
        when the car leaves the rival's lane on an air vault, what is beside the car in the rival's lane by then
        is what the vault crosses over and does not count, nor in the car's own lane what the jump made anyway
        clears (gone land_clear_s before it lands)."""
        params = self.params
        margin = params.plan_margin_s
        reach = jump + params.input_latency_s
        if before and self.obstacles.blocked(home, now + params.input_latency_s, reach + params.jump_rise_s + margin):
            return False
        land, landed = self._vault_landing(reach)
        land -= margin
        own = land if over_until is None else jump + self._air_s() - params.land_clear_s
        if self.obstacles.blocked(home, own, landed + params.vault_clear_s):
            return False
        # A lost key into the rival's lane leaves the key back to move the car the other way, beyond its own lane.
        far = 2 * home - rival
        if 0 <= far < self.obstacles.lanes and self.obstacles.blocked(far, own, landed + params.vault_stray_s):
            return False
        crossed = -math.inf if over_until is None else over_until
        return not any(
            crossed <= enter < landed + params.vault_stray_s and leave > land
            for enter, leave in self.obstacles.windows(rival)
        )

    def _vault_start(
        self, view: LaneView, state: HudState | None, current: int, now: float, wait: float, step_s: float
    ) -> int:
        """Jump to vault a rival car passing in a neighbouring lane if the key is due before the next look."""
        params = self.params
        if state is None or state.downhill or not self._may_vault(view, state, now):
            return STAY
        latency, target = params.input_latency_s, params.vault_target_s
        earliest = now + wait
        if self._last_jump_at is not None:
            earliest = max(earliest, self._last_jump_at + self._rejump_s())
        best: tuple[float, int, float] | None = None
        for rival in (current - 1, current + 1):
            if not 0 <= rival < self.obstacles.lanes:
                continue
            for _enter, clears in self.obstacles.rivals(rival):
                # The rival clears the car vault_target_s after the jump key reaches the game, or a bit less.
                jump = max(earliest, clears - latency - target)
                if clears - latency - jump < target - params.vault_window_s:
                    continue
                if (best is None or jump < best[0]) and self._vault_safe(current, rival, jump, now):
                    if self._vault_strips_clear(jump):
                        best = (jump, rival, clears)
        if best is None or best[0] - now >= step_s:
            return STAY
        jump, rival, clears = best
        if params.manual_vault:
            # The player sends the lane keys.
            self.note = f"vault {rival} {clears - latency - jump:+.2f} manual"
            self.press_delay_s = jump - now
            return self._jump(now, jump - now)
        self.press_delay_s = jump - now
        action = self._jump(now, jump - now)
        if action == JUMP:
            self._vault = (current, rival, jump, 0, jump + params.vault_return_s, None)
            self.note = f"vault {rival} {clears - latency - jump:+.2f}"
        return action

    def _post_strip_vault(
        self, view: LaneView, state: HudState | None, home: int, now: float, step_s: float,
    ) -> int | None:
        """After a confirmed pickup, jump and briefly cross a measured adjacent rival's lane."""
        params = self.params
        pickup = self._last_pickup
        if (
            pickup is None or pickup[0] != home or now - pickup[1] > 1.0
            or state is None or state.downhill or (state.velocity_kmh or 0.0) < params.vault_min_kmh
            or any(busy is not None for busy in (self._vault, self._pending, self._crossing))
        ):
            return None
        wait = self._wait(now)
        if self._last_jump_at is not None:
            wait = max(wait, self._last_jump_at + self._rejump_s() - now)
        if wait >= step_s:
            return None
        jump = now + wait
        reach = jump + params.input_latency_s
        land = jump + self._air_s()
        if self._strip_clear_at(home, reach, land + params.plan_margin_s) is not None:
            return None
        into = jump + params.vault_lane_key_s
        back = into + config.MIN_KEY_GAP_MS / 1000.0
        over_from = into + step_s + params.input_latency_s + params.enter_lane_s
        over_until = back + step_s + params.input_latency_s + params.leave_lane_s
        if back + step_s >= land - params.plan_margin_s or not self._air_vault_strips_kept(view, home, now, back + step_s):
            return None
        for rival in (home - 1, home + 1):
            if not 0 <= rival < self.obstacles.lanes:
                continue
            for enter, clears in self.obstacles.rivals(rival):
                overlap = min(clears, over_until) - max(enter, over_from)
                if overlap < params.vault_overlap_s:
                    continue
                if not self._vault_safe(home, rival, jump, now, over_until=over_until):
                    continue
                self.press_delay_s = wait
                action = self._jump(now, wait)
                if action == JUMP:
                    self._vault = (home, rival, jump, 0, back, over_until)
                    self._strip_vault_jump = jump
                    self.note = f"strip vault {rival}"
                return action
        return None

    def _side_vault(
        self, view: LaneView, state: HudState | None, current: int, now: float, wait: float, start: float, step_s: float
    ) -> int | None:
        """With side_vault_s set, a jump with no lane key timed for a rival car passing in a neighbouring lane to
        stop overlapping the car side_vault_s after the landing, if its key is due before the next look and the
        jump is safe (see _side_vault_safe); None otherwise. The key may go out up to side_vault_window_s late,
        never early. `start` is the delay before a key may take the car off a strip it is on."""
        params = self.params
        target = params.side_vault_s
        if target is None or state is None or state.downhill or (state.velocity_kmh or 0.0) < params.vault_min_kmh:
            return None
        if any(busy is not None for busy in (self._transit, self._crossing, self._pending, self._vault)):
            return None
        air = self._air_s()
        earliest = now + wait
        if self._last_jump_at is not None:
            earliest = max(earliest, self._last_jump_at + self._rejump_s())
        best: tuple[float, int, float] | None = None
        for side in (current - 1, current + 1):
            if not 0 <= side < self.obstacles.lanes:
                continue
            for enter, clears in self.obstacles.rivals(side):
                ideal = clears - target - air
                jump = max(earliest, ideal)
                if jump - ideal > params.side_vault_window_s or enter > jump + air:
                    continue
                if best is None or jump < best[0]:
                    best = (jump, side, clears)
        if best is None or best[0] - now >= step_s:
            return None
        jump, side, clears = best
        if not self._side_vault_safe(view, current, now, start, jump, step_s):
            return None
        self._side_jump = True
        self.note = f"side vault {side} {clears - jump - air:+.2f}"
        self.press_delay_s = jump - now
        return self._jump(now, jump - now)

    def _side_vault_safe(
        self, view: LaneView, current: int, now: float, start: float, jump: float, step_s: float
    ) -> bool:
        """A jump in the car's own lane with its key sent at `jump` costs nothing else: nothing reaches the car
        there until vault_clear_s after the landing, but for a first cone the jump clears with side_vault_margin_s
        to spare, or, if it is too long to jump, until it is time to dodge it
        early (lane_change_s + early_dodge_s + step_s) after it; no strip there is beside the car when the key
        reaches the game or reaches it before the landing; and the soonest strip in another lane that the car can
        ride in full is still that strip from the first look after the landing, lined up strip_late_switch_s before
        it."""
        params = self.params
        reach, land = jump + params.input_latency_s, jump + self._air_s()
        scroll = view.scroll_px_s or config.DEFAULT_SCROLL_PX_S
        short_s = (params.max_jump_length_px + PLAYER_LENGTH_PX) / scroll + 0.01
        early = params.lane_change_s + params.early_dodge_s + step_s
        margin = params.side_vault_margin_s
        cleared = False
        for enter, leave in sorted(self.obstacles.windows(current)):
            if leave <= now + params.input_latency_s:
                continue
            short = leave - enter <= short_s
            # The first may be a cone the jump clears: the car is high as it arrives and low only once it has passed.
            jumped = enter >= reach + params.jump_rise_s + margin and leave <= land - params.land_clear_s - margin
            if short and not cleared and jumped:
                cleared = True
                continue
            if enter < land + (params.vault_clear_s if short else early):
                return False
        if self._strip_clear_at(current, reach, land + params.plan_margin_s) is not None:
            return False
        plan = self._strip_plan(current, view.lanes, view.scroll_px_s, now, start, latest=False)
        if plan is None:
            return True
        landed = step_s * math.ceil((land - now) / step_s - 1e-9) + params.plan_edge_s
        last_jump = self._last_jump_at
        self._last_jump_at = jump  # as _strip_plan reads the jump in the air from it
        try:
            after = self._strip_plan(
                current, view.lanes, view.scroll_px_s, now, max(start, landed), latest=False, air=True
            )
        finally:
            self._last_jump_at = last_jump
        if after is None or after[2] != plan[2]:
            return False
        # Lined up as early as the car leaves a trail for a strip, not merely in time for a full pickup.
        moves = abs(after[2] - current)
        line_up = params.input_latency_s + (moves - 1) * params.sequence_gap_s + params.lane_change_s
        arrives = now + time_to(view.lanes[after[2]].strip_gap, view.scroll_px_s)
        return now + after[0] + line_up <= arrives - params.strip_late_switch_s

    def _vault_timed_jump(
        self, current: int, lead: float, latest: float, now: float, wait: float, step_s: float
    ) -> int | None:
        """With side_vault_s set, the jump over the obstacle ahead in the car's own lane timed for a rival car passing
        beside it (see _vault_timed_plan), if its key is due within one and a half steps; None to leave the timing to
        _jump_now."""
        best = self._vault_timed_plan(current, lead, latest, now, wait, step_s)
        if best is None or best[1] - now >= 1.5 * step_s:
            return None
        _miss, jump, side, clears = best
        return self._timed_vault_jump(jump, side, clears, now, "cone")

    def _vault_timed_plan(
        self, current: int, lead: float, latest: float, now: float, wait: float, step_s: float
    ) -> tuple[float, float, int, float] | None:
        """With side_vault_s set, when to send the key of the jump over the obstacle ahead in the car's own lane,
        within its window of clean jumps less side_vault_margin_s at each end, for a rival car passing in a
        neighbouring lane to stop overlapping the car side_vault_s after the landing (give or take
        side_vault_window_s), with the car landing in time for what comes next: (how far off side_vault_s, when to
        send the key, the rival's lane, when it clears the car), or None. `lead` and `latest` are as in _jump_now,
        from when a key sent `wait` after this look would reach the game."""
        params = self.params
        target, state = params.side_vault_s, self._state
        if target is None or state is None or state.downhill or (state.velocity_kmh or 0.0) < params.vault_min_kmh:
            return None
        if any(busy is not None for busy in (self._transit, self._crossing, self._pending, self._vault)):
            return None
        air, margin, base = self._air_s(), params.side_vault_margin_s, now + wait
        first = max(base, base + lead - latest + margin)
        if self._last_jump_at is not None:
            first = max(first, self._last_jump_at + self._rejump_s())
        last = base + lead - params.jump_rise_s - margin
        rearm = params.jump_rise_s + params.input_latency_s + step_s
        best: tuple[float, float, int, float] | None = None
        for side in (current - 1, current + 1):
            if not 0 <= side < self.obstacles.lanes:
                continue
            for enter, clears in self.obstacles.rivals(side):
                ideal = clears - target - air
                jump = min(max(ideal, first), last)
                miss = abs(jump - ideal)
                if jump < first or miss > params.side_vault_window_s or enter > jump + air:
                    continue
                # Landing later than _jumpable assumes, it still lands in time for what comes next.
                if self.obstacles.blocked(current, jump + air + 0.01, jump + air + rearm):
                    continue
                if best is None or miss < best[0]:
                    best = (miss, jump, side, clears)
        return best

    def _timed_vault_jump(self, jump: float, side: int, clears: float, now: float, kind: str) -> int:
        """Send a jump timed for a rival car in lane `side` to clear the car at `clears` (see _vault_timed_plan)."""
        self._side_jump = True
        self.note = f"side vault {side} {clears - jump - self._air_s():+.2f} {kind}"
        self.press_delay_s = jump - now
        return self._jump(now, jump - now)

    def _opening_vault(
        self,
        current: int,
        until: list[float],
        press: float,
        now: float,
        wait: float,
        step_s: float,
        scores: list[float],
    ) -> int | None:
        """With opening_vault_s set, until that HUD run time: rather than dodge the cone ahead in the car's own lane,
        stay and jump it timed for a rival car passing in a neighbouring lane (see _vault_timed_plan), sending the
        key once it is due within one and a half steps, if the landing is clear and no strip in the lane is jumped
        over. A rival car beside it whose closing speed is not measured yet, and which could be beside the car by the
        landing, is waited for while a late dodge still makes it. None to dodge as before; but once the car has
        stayed for such a jump, it no longer dodges that cone once it is too close for an unhurried lane change and
        jumps it instead."""
        params, state = self.params, self._state
        if params.opening_vault_s is None or state is None or state.run_time_s is None:
            return None
        if state.run_time_s > params.opening_vault_s or not self._jumpable(current, press):
            return None
        lead = until[current]
        best = self._vault_timed_plan(current, lead, self._latest_lead(current), now, wait, step_s)
        if best is not None:
            _miss, jump, side, clears = best
            reach, land = jump + params.input_latency_s, jump + self._air_s()
            if self._strip_clear_at(current, reach, land + params.plan_margin_s) is None:
                self._opening_cone = press + lead
                if jump - now >= 1.5 * step_s:
                    self.note = f"opening vault {side} hold"
                    return STAY
                return self._timed_vault_jump(jump, side, clears, now, "opening")
        dodge_by = params.lane_change_s + params.late_dodge_margin_s + step_s
        if best is None and lead > dodge_by + step_s:
            landing = press + lead + self._air_s()
            for side in (current - 1, current + 1):
                if not 0 <= side < self.obstacles.lanes:
                    continue
                window = self.obstacles.unmeasured_rival(side)
                if window is not None and window[0] <= landing:
                    self.note = f"opening vault {side} wait"
                    return STAY
        held = self._opening_cone is not None and abs(press + lead - self._opening_cone) <= params.side_vault_window_s
        if held and lead <= dodge_by:
            return self._evade(current, lead, [], until, press, now, wait, step_s, scores)
        return None

    def _vault_on_jump(self, view: LaneView, state: HudState | None, now: float) -> None:
        """Make a jump decided on anyway a vault as well if a rival car passes beside the car at the right moment
        (with air_vault, see _air_vault)."""
        params = self.params
        home, jump = view.player_lane, self._last_jump_at
        if home is None or jump is None:
            return
        if params.air_vault:
            self._air_vault(view, state, home, jump, now)
            return
        if not self._may_vault(view, state, jump + params.input_latency_s):
            return
        for rival in (home - 1, home + 1):
            if not 0 <= rival < self.obstacles.lanes:
                continue
            for _enter, clears in self.obstacles.rivals(rival):
                timing = clears - params.input_latency_s - jump
                if abs(timing - params.vault_target_s) > params.vault_window_s:
                    continue
                if self._vault_safe(home, rival, jump, now, before=False) and self._vault_strips_clear(jump):
                    self._vault = (home, rival, jump, 0, jump + params.vault_return_s, None)
                    self.note = f"vault {rival} {timing:+.2f} on jump"
                    return

    def _air_vault_keys(self, jump: float) -> tuple[float, float, float, float]:
        """For an air vault whose jump key is sent at `jump`: when to send the key into the rival's lane and the key
        back, and from when until when the car is over the rival's lane."""
        params = self.params
        into = jump + params.vault_lane_key_s
        back = max(into + params.sequence_gap_s, jump + self._air_s() - params.vault_back_s)
        latency = params.input_latency_s
        return into, back, into + latency + params.enter_lane_s, back + latency + params.leave_lane_s

    def _air_vault(self, view: LaneView, state: HudState | None, home: int, jump: float, now: float) -> None:
        """With air_vault, make the jump just decided on, its key sent at `jump`, the owner's vault: over the lane of
        the rival car beside the car longest while it can be over that lane, and back (see AdvisorParams.air_vault).
        """
        params = self.params
        if not params.vault or state is None or (state.velocity_kmh or 0.0) < params.vault_min_kmh:
            return
        if any(busy is not None for busy in (self._transit, self._crossing, self._pending)):
            return
        _into, back, over_from, over_until = self._air_vault_keys(jump)
        landed = self._vault_landing(jump + params.input_latency_s)[1]
        best: tuple[float, int, float] | None = None
        for rival in (home - 1, home + 1):
            if not 0 <= rival < self.obstacles.lanes:
                continue
            for enter, clears in self.obstacles.rivals(rival):
                overlap = min(clears, over_until) - max(enter, over_from)
                if overlap < params.vault_overlap_s or clears > landed + params.vault_pass_s:
                    continue
                if best is not None and overlap <= best[0]:
                    continue
                if self._vault_safe(home, rival, jump, now, before=False, over_until=over_until) or (
                    params.vault_land_far and self._rival_landing_clear(rival, jump)
                ):
                    best = (overlap, rival, clears)
        if best is None:
            return
        if not self._air_vault_strips_kept(view, home, now, back):
            return
        _overlap, rival, clears = best
        self._vault = (home, rival, jump, 0, back, over_until)
        self.note = f"vault {rival} {clears - landed:+.2f} on jump"

    def _rival_landing_clear(self, rival: int, jump: float) -> bool:
        """With vault_land_far: an air vault whose jump key is sent at `jump` could land in the rival's lane, in front
        of the rival car, with that lane clear until vault_clear_s after the latest landing."""
        land, landed = self._vault_landing(jump + self.params.input_latency_s)
        free = self._free_from(rival, land - self.params.plan_margin_s, crossed_by=landed)
        return free >= landed + self.params.vault_clear_s

    def _free_from(self, lane: int, land: float, crossed_by: float | None = None) -> float:
        """When the next obstacle in `lane` not yet behind the car at `land` is beside it (`land` if one is then);
        with `crossed_by`, a rival car the vault crosses over counts as behind the car once it clears it by then."""
        behind = land if crossed_by is None else max(land, crossed_by)
        return min(
            (max(enter, land) for enter, leave in self.obstacles.windows(lane) if leave > behind), default=math.inf
        )

    def _air_vault_strips_kept(self, view: LaneView, home: int, now: float, back: float) -> bool:
        """The soonest strip in another lane that the car could ride in full from the air is still that strip with
        no key before a key cooldown after the air vault's key back at `back`."""
        params = self.params
        wait = self._wait(now, params.sequence_gap_s)
        press = now + wait + params.input_latency_s
        clear_at = self._strip_clear_at(home, press, press)
        start = wait if clear_at is None else max(wait, clear_at - params.input_latency_s - now)
        plan = self._strip_plan(home, view.lanes, view.scroll_px_s, now, start, latest=False, air=True)
        if plan is None:
            return True
        later = max(start, back + params.key_cooldown_s - now)
        after = self._strip_plan(home, view.lanes, view.scroll_px_s, now, later, latest=False, air=True)
        return after is not None and after[2] == plan[2]

    def _air_key(self, current: int, now: float, step_s: float) -> int | None:
        """The next lane key of a vault under way, or STAY until it is due; None without one.

        The vault is dropped, leaving the car to land in its own lane, if the car is not where it should be, the
        key into the rival's lane would go out late, or what has been seen since makes landing unsafe. The key
        back is left out if only the rival's lane is still clear to land in.
        """
        if self._vault is None:
            return None
        params = self.params
        home, rival, jump, sent, back, over_until = self._vault
        strip_vault = self._strip_vault_jump == jump
        if sent == 0:
            due = jump + params.vault_lane_key_s
            late = now > due + params.vault_window_s
            if (
                current != home
                or late
                or not self._vault_safe(home, rival, jump, now, before=False, over_until=over_until)
            ):
                self._vault = None
                self._strip_vault_jump = None
                return None
            if due - now >= step_s:
                return STAY
            self._vault = (home, rival, jump, 1, back, over_until)
            if strip_vault:
                self.observation_delay_s = 0.04
            return self._air_move(home, rival, now, due, params.vault_lane_key_s)
        due = back
        if current != rival or now > due + step_s:
            self._vault = None
            self._strip_vault_jump = None
            return None
        if due - now >= step_s:
            return STAY
        self._vault = None
        self._strip_vault_jump = None
        reach = jump + params.input_latency_s
        land, landed = self._vault_landing(reach)
        land -= params.plan_margin_s
        if params.vault_land_far and over_until is not None and not strip_vault:
            home_free, rival_free = self._free_from(home, land), self._free_from(rival, land, crossed_by=landed)
            if rival_free > home_free and rival_free >= landed + params.vault_clear_s:
                self.note = f"air stay {rival}"
                return STAY
            if home_free >= landed + params.vault_clear_s:
                return self._air_move(rival, home, now, due, params.sequence_gap_s)
        if self.obstacles.blocked(home, land, landed + params.vault_clear_s) and not self.obstacles.blocked(
            rival, land, landed + params.vault_clear_s
        ):
            return STAY
        gap = config.MIN_KEY_GAP_MS / 1000.0 if strip_vault else params.sequence_gap_s
        return self._air_move(rival, home, now, due, gap)

    def _air_move(self, current: int, target: int, now: float, due: float, gap: float) -> int:
        """Send a lane key of a vault at `due`, but at least `gap` after the key before it."""
        sent = max(due, now)
        if self._last_key_at is not None:
            sent = max(sent, self._last_key_at + gap)
        self.press_delay_s = sent - now
        self.key_gap_s = gap
        self._last_key_at = sent
        self._pending = (target, sent)
        return MOVE_DOWN if target > current else MOVE_UP


def left_strip(previous_view: LaneView, action: int, params: AdvisorParams = AdvisorParams()) -> bool:
    """A lane change or jump while the car was on a strip (cuts the strip short)."""
    return action in (MOVE_UP, MOVE_DOWN, JUMP) and on_strip(previous_view, params)


def left_trail_early(
    previous_view: LaneView, previous_state: HudState, action: int, params: AdvisorParams = AdvisorParams()
) -> bool:
    """A lane change out of a trail before the car ahead reached the near zone, and not toward a strip."""
    lane = previous_view.player_lane
    if action not in (MOVE_UP, MOVE_DOWN) or lane is None or not previous_state.drafting:
        return False
    if previous_view.lanes[lane].obstacle[0] >= 0.3:
        return False
    target = lane + (-1 if action == MOVE_UP else 1)
    if not 0 <= target < len(previous_view.lanes):
        return True
    destination = previous_view.lanes[target]
    return destination.strip_here == 0.0 and max(destination.strip) < 0.3


# --- Reward shaping ----------------------------------------------------------------------------------------


class StrategyShaper:
    """Small bonuses and penalties that nudge exploration toward the reviewed strategy.

    Terms are deliberately small next to progress, hit and finish rewards so they cannot dominate them.
    """

    def __init__(
        self,
        weights: dict[str, float] = config.STRATEGY_WEIGHTS,
        reversal_window_s: float = config.REVERSAL_WINDOW_S,
    ) -> None:
        self.weights = weights
        self.reversal_window_s = reversal_window_s
        self.reset()

    def reset(self) -> None:
        self._last_direction = 0
        self._last_change_at: float | None = None

    def reward(
        self,
        previous_view: LaneView,
        view: LaneView,
        action: int,
        previous_state: HudState,
        state: HudState,
        now: float,
    ) -> float:
        weights = self.weights
        reward = 0.0
        lane = previous_view.player_lane
        here = previous_view.lanes[lane] if lane is not None else None

        if state.chain > previous_state.chain:
            reward += (state.chain - previous_state.chain) * weights["chain_gain"]
        if state.drafting and view.player_lane is not None and lane_danger(view.lanes[view.player_lane]) < 1.0:
            reward += weights["drafting_step"]
        if view.player_lane is not None and view.lanes[view.player_lane].obstacle[0] > 0.0:
            reward += weights["obstacle_ahead"] * view.lanes[view.player_lane].obstacle[0]
        if left_strip(previous_view, action):
            reward += weights["strip_exit"]
        if left_trail_early(previous_view, previous_state, action):
            reward += weights["trail_exit_early"]

        if action == JUMP:
            reward += weights["jump"]
            if here is not None and max(here.obstacle[:2]) < 0.3:
                reward += weights["jump_unneeded"]
        elif action in (MOVE_UP, MOVE_DOWN):
            direction = -1 if action == MOVE_UP else 1
            if (
                self._last_change_at is not None
                and self._last_direction == -direction
                and now - self._last_change_at <= self.reversal_window_s
            ):
                reward += weights["reversal"]
            self._last_direction, self._last_change_at = direction, now
            target = None if lane is None else lane + direction
            if target is not None and 0 <= target < len(previous_view.lanes):
                if previous_view.lanes[target].obstacle[0] >= 0.5:
                    reward += weights["blocked_lane_change"]

        if (
            here is not None
            and here.obstacle[0] >= 0.5
            and view.player_lane is not None
            and view.player_lane != lane
            and view.lanes[view.player_lane].obstacle[0] < 0.3
        ):
            reward += weights["evasion"]
        return reward


# --- Driving metrics ---------------------------------------------------------------------------------------

REACTION_WINDOW_S = 1.0  # a hit this soon after a jump or lane change is attributed to that input


@dataclass
class DrivingMetrics:
    """Counts for the behaviours under review: hits, cut-short strips and trails left early."""

    hits: int = 0
    hits_after_jump: int = 0  # jumped and still hit: the jump was mistimed (early presses land on the obstacle)
    hits_after_lane_change: int = 0
    hits_without_reaction: int = 0
    jumps: int = 0
    lane_changes: int = 0
    air_moves: int = 0  # lane keys while the car was in the air
    # Jumps with a lane key in the air: a vault's, but also a strip chase's air steer, so more than the vaults.
    vault_attempts: int = 0
    vaults: int = 0  # vaults the advisor started: see note_advice
    side_vaults: int = 0  # side vaults the advisor jumped for (see StrategyAdvisor._side_vault)
    strip_exits: int = 0
    trail_early_exits: int = 0
    strip_pickups: int = 0  # chain increments
    strips_passed: int = 0  # strips that reached the car in any lane (approximate: vision-based onsets)
    max_chain: int = 0
    charge_gained_pct: float = 0.0
    drafting_s: float = 0.0
    duration_s: float = 0.0
    _last_jump_at: float | None = field(default=None, repr=False)
    _air_moved: bool = field(default=False, repr=False)
    _last_move_at: float | None = field(default=None, repr=False)
    _last_update_at: float | None = field(default=None, repr=False)
    _strip_beside: tuple[bool, ...] = field(default=(), repr=False)
    _speed_sum: float = field(default=0.0, repr=False)
    _speed_count: int = field(default=0, repr=False)

    def update(
        self,
        previous_view: LaneView,
        action: int,
        previous_state: HudState,
        state: HudState,
        now: float,
    ) -> None:
        elapsed = 0.0 if self._last_update_at is None else now - self._last_update_at
        self._last_update_at = now
        self.duration_s += elapsed
        if previous_state.drafting:
            self.drafting_s += elapsed

        if action == JUMP:
            self.jumps += 1
            self._last_jump_at = now
            self._air_moved = False
        elif action in (MOVE_UP, MOVE_DOWN):
            airborne = air_time_s(AdvisorParams(), previous_state.velocity_kmh)
            if self._last_jump_at is not None and now - self._last_jump_at < airborne:
                self.air_moves += 1
                self.vault_attempts += not self._air_moved
                self._air_moved = True
            else:
                self.lane_changes += 1
                self._last_move_at = now
        self.strip_exits += left_strip(previous_view, action)
        self.trail_early_exits += left_trail_early(previous_view, previous_state, action)
        beside = tuple(lane.strip_here >= AdvisorParams.strip_hold_level for lane in previous_view.lanes)
        if beside:
            before = self._strip_beside or (False,) * len(beside)
            self.strips_passed += sum(now_on and not was_on for now_on, was_on in zip(beside, before))
            self._strip_beside = beside
        if previous_view.scroll_px_s:
            self._speed_sum += previous_view.scroll_px_s
            self._speed_count += 1

        if state.chain > previous_state.chain:
            self.strip_pickups += state.chain - previous_state.chain
        self.max_chain = max(self.max_chain, state.chain)
        if previous_state.charge_pct is not None and state.charge_pct is not None:
            self.charge_gained_pct += max(0.0, state.charge_pct - previous_state.charge_pct)

        if previous_state.spare_hits is not None and state.spare_hits is not None:
            hits = max(0, previous_state.spare_hits - state.spare_hits)
            if hits:
                self.hits += hits
                if self._last_jump_at is not None and now - self._last_jump_at <= REACTION_WINDOW_S:
                    self.hits_after_jump += hits
                elif self._last_move_at is not None and now - self._last_move_at <= REACTION_WINDOW_S:
                    self.hits_after_lane_change += hits
                else:
                    self.hits_without_reaction += hits

    def note_advice(self, note: str | None) -> None:
        """Count a vault or a side vault from the note the advisor made for the telemetry with its last key."""
        self.vaults += bool(note and note.startswith("vault"))
        self.side_vaults += bool(note and note.startswith("side vault"))

    def summary(self) -> dict[str, float | int]:
        passed = max(self.strips_passed, self.strip_pickups)
        summary: dict[str, float | int] = {
            "hits": self.hits,
            "hits_after_jump": self.hits_after_jump,
            "hits_after_lane_change": self.hits_after_lane_change,
            "hits_without_reaction": self.hits_without_reaction,
            "jumps": self.jumps,
            "lane_changes": self.lane_changes,
            "air_moves": self.air_moves,
            "vault_attempts": self.vault_attempts,
            "vaults": self.vaults,
            "side_vaults": self.side_vaults,
            "strip_exits": self.strip_exits,
            "trail_early_exits": self.trail_early_exits,
            "strip_pickups": self.strip_pickups,
            "strips_passed": passed,
            "strip_capture_pct": round(100.0 * self.strip_pickups / passed, 1) if passed else 0.0,
            "max_chain": self.max_chain,
            "charge_gained_pct": round(self.charge_gained_pct, 1),
            "drafting_s": round(self.drafting_s, 2),
            "duration_s": round(self.duration_s, 2),
            "mean_scroll_px_s": round(self._speed_sum / self._speed_count, 1) if self._speed_count else 0.0,
        }
        summary["mission_score"] = mission_score(summary)
        return summary
