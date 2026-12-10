"""Read the game's visible HUD and canvas pixels and turn them into observations."""

from __future__ import annotations

import base64
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Sequence

import numpy as np

import config

HUD_FEATURE_COUNT = 7

# Reads the HUD into `hud` from the page's text. Both scripts below run it, so they always see the same HUD.
_HUD_READER = """
  const query = selector => document.querySelector(selector);
  const visible = el => Boolean(el && !el.hidden && el.checkVisibility({visibilityProperty: true}));
  const text = el => (el ? el.innerText.trim() : '');
  const visibleText = selector => { const el = query(selector); return visible(el) ? text(el) : ''; };

  const stats = {};
  for (const stat of document.querySelectorAll(selectors.hudStat)) {
    const label = stat.querySelector(selectors.hudLabel);
    const value = stat.querySelector(selectors.hudValue);
    if (label && value) stats[text(label).toUpperCase()] = text(value);
  }
  const result = query(selectors.result);
  const hud = {
    charge: query(selectors.chargeMeter)?.getAttribute('aria-valuenow') ?? null,
    chargeFill: query(selectors.chargeFill)?.style.width || null,
    stats,
    spareHits: visibleText(selectors.spareHits),
    chain: visibleText(selectors.chain),
    drafting: visible(query(selectors.drafting)),
    downhill: visible(query(selectors.downhill)),
    finish: visible(query(selectors.finishChip)),
    distance: text(query(selectors.distance)),
    routeTotal: text(query(selectors.routeTotal)),
    promptVisible: visible(query(selectors.prompt)),
    resultVisible: visible(result),
    resultText: visible(result) ? text(result).slice(0, 500) : '',
  };
"""

# Just the HUD, a few milliseconds quicker than OBSERVE_SCRIPT, which also copies the canvases: it watches the run time.
HUD_SCRIPT = "({selectors}) => {" + _HUD_READER + "  return hud;\n}\n"

OBSERVE_SCRIPT = (
    "\n({selectors, crop, width, height, focusStage, lane}) => {"
    + _HUD_READER
    + """
  let frame = null;
  let frameError = null;
  try {
    const canvases = selectors.canvases.map(query).filter(Boolean);
    if (!canvases.length) throw new Error('No game canvas found');
    const out = document.createElement('canvas');
    out.width = width;
    out.height = height;
    const ctx = out.getContext('2d', {willReadFrequently: true});
    for (const canvas of canvases) {
      ctx.drawImage(
        canvas,
        canvas.width * crop[0], canvas.height * crop[1],
        canvas.width * (crop[2] - crop[0]), canvas.height * (crop[3] - crop[1]),
        0, 0, width, height,
      );
    }
    const rgba = ctx.getImageData(0, 0, width, height).data;
    let binary = '';
    for (let i = 0; i < rgba.length; i += 4) {
      binary += String.fromCharCode(Math.round(0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2]));
    }
    frame = btoa(binary);
  } catch (error) {
    frameError = String(error);
  }

  // Keys go to the focused element; keep focus on the race stage so Space cannot activate a button.
  const stage = query(selectors.stage);
  // The game's modal quick start guide can pop up mid-run, steal focus and take the keys: shut it with its own button.
  const guide = document.getElementById('fc-guide');
  let guideClosed = false;
  if (focusStage && guide && guide.open) {
    guideClosed = true;
    const close = document.getElementById('fc-guide-close');
    if (close) close.click();
    if (guide.open) guide.close();
  }
  let focusTakenBy = null;
  if (focusStage && stage && document.activeElement !== stage) {
    const away = document.activeElement;
    if (away && away !== document.body) focusTakenBy = `${away.tagName.toLowerCase()}${away.id ? '#' + away.id : ''}`;
    if (!stage.hasAttribute('tabindex')) stage.tabIndex = -1;
    stage.focus({preventScroll: true});
    if (document.activeElement !== stage) {
      const held = document.activeElement;
      const label = held ? `${held.tagName.toLowerCase()}${held.id ? '#' + held.id : ''} "${(held.textContent || '').trim().slice(0, 40)}"` : 'nothing';
      throw new Error(`Could not focus the race stage (focus held by ${label})`);
    }
  }

  let lanes = null;
  let lanesError = null;
  try {
    const track = query(selectors.track);
    if (track && lane) {
      const encode = bytes => {
        let text = '';
        for (let i = 0; i < bytes.length; i += 8192) text += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
        return btoa(text);
      };
      const cache = (window.__rlLaneScratch = window.__rlLaneScratch || {});
      const scratch = (key, w, h) => {
        let canvas = cache[key];
        if (!canvas || canvas.width !== w || canvas.height !== h) {
          canvas = cache[key] = document.createElement('canvas');
          canvas.width = w;
          canvas.height = h;
        }
        return canvas.getContext('2d', {willReadFrequently: true});
      };

      // Entities only: downscale the transparent track canvas, keeping per-pixel alpha.
      const [x0, x1] = lane.cropX;
      const tctx = scratch('track', lane.width, lane.height);
      tctx.clearRect(0, 0, lane.width, lane.height);
      tctx.imageSmoothingQuality = 'high';
      tctx.drawImage(
        track, track.width * x0, 0, track.width * (x1 - x0), track.height, 0, 0, lane.width, lane.height,
      );
      lanes = {
        rgba: encode(tctx.getImageData(0, 0, lane.width, lane.height).data),
        width: lane.width,
        height: lane.height,
        canvasHeight: track.height,
        rowWhite: null,
        rowSamples: 0,
      };

      // White pixels per row of the background (every Nth column) reveal the lane divider rows.
      const background = query(selectors.background);
      if (background) {
        const cols = Math.max(1, Math.floor(background.width / lane.dividerStride));
        const bctx = scratch('background', cols, background.height);
        bctx.imageSmoothingEnabled = false;
        bctx.drawImage(background, 0, 0, background.width, background.height, 0, 0, cols, background.height);
        const px = bctx.getImageData(0, 0, cols, background.height).data;
        const rowWhite = new Array(background.height);
        for (let y = 0; y < background.height; y++) {
          let count = 0;
          for (let i = y * cols * 4, end = i + cols * 4; i < end; i += 4) {
            if (px[i] >= lane.whiteMin && px[i + 1] >= lane.whiteMin && px[i + 2] >= lane.whiteMin) count++;
          }
          rowWhite[y] = count;
        }
        lanes.rowWhite = rowWhite;
        lanes.rowSamples = cols;
        // Dividers are found in background rows; the track canvas can be a different height (e.g. a resized
        // manual window gave 554 vs 396), so scale lane bands by the background's height.
        lanes.trackHeight = track.height;
        lanes.canvasHeight = background.height;
      }
    }
  } catch (error) {
    lanesError = String(error);
  }
  return {hud, frame, frameError, lanes, lanesError, guideClosed, focusTakenBy};
}
"""
)

RUN_STARTED_SCRIPT = """
({hudStat, hudLabel, hudValue, runTimeLabel}) => {
  for (const stat of document.querySelectorAll(hudStat)) {
    const label = stat.querySelector(hudLabel)?.innerText.trim().toUpperCase();
    if (label === runTimeLabel) return parseFloat(stat.querySelector(hudValue)?.innerText || '0') > 0;
  }
  return false;
}
"""

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_CHAIN = re.compile(r"CHAIN\s*[×X]\s*(\d+)")


@dataclass(frozen=True)
class HudState:
    charge_pct: float | None = None
    velocity_kmh: float | None = None
    run_time_s: float | None = None
    distance_km: float | None = None
    route_km: float | None = None
    spare_hits: int | None = None
    chain: int = 0
    drafting: bool = False
    downhill: bool = False
    finish_visible: bool = False
    prompt_visible: bool = False
    result_visible: bool = False
    result_text: str = ""
    charge_fine_pct: float | None = None  # charge to 0.1%, from the meter's fill


def observe_args(focus_stage: bool) -> dict[str, Any]:
    return {
        "selectors": {
            "stage": config.STAGE_SELECTOR,
            "prompt": config.PROMPT_SELECTOR,
            "result": config.RESULT_PANEL_SELECTOR,
            "chargeMeter": config.CHARGE_METER_SELECTOR,
            "chargeFill": config.CHARGE_FILL_SELECTOR,
            "hudStat": config.HUD_STAT_SELECTOR,
            "hudLabel": config.HUD_LABEL_SELECTOR,
            "hudValue": config.HUD_VALUE_SELECTOR,
            "spareHits": config.SPARE_HITS_SELECTOR,
            "chain": config.CHAIN_SELECTOR,
            "drafting": config.DRAFTING_SELECTOR,
            "downhill": config.DOWNHILL_SELECTOR,
            "finishChip": config.FINISH_CHIP_SELECTOR,
            "distance": config.DISTANCE_SELECTOR,
            "routeTotal": config.ROUTE_TOTAL_SELECTOR,
            "canvases": list(config.CANVAS_SELECTORS),
            "track": config.TRACK_CANVAS_SELECTOR,
            "background": config.BACKGROUND_CANVAS_SELECTOR,
        },
        "crop": list(config.FRAME_CROP),
        "width": config.FRAME_WIDTH,
        "height": config.FRAME_HEIGHT,
        "focusStage": focus_stage,
        "lane": {
            "cropX": list(config.LANE_CAPTURE_X),
            "width": config.LANE_CAPTURE_SIZE[0],
            "height": config.LANE_CAPTURE_SIZE[1],
            "dividerStride": config.DIVIDER_SAMPLE_STRIDE,
            "whiteMin": config.DIVIDER_WHITE_MIN,
        },
    }


def hud_args() -> dict[str, Any]:
    """The argument of HUD_SCRIPT: the same selectors OBSERVE_SCRIPT reads the HUD with."""
    return {"selectors": observe_args(False)["selectors"]}


def run_started_args() -> dict[str, str]:
    return {
        "hudStat": config.HUD_STAT_SELECTOR,
        "hudLabel": config.HUD_LABEL_SELECTOR,
        "hudValue": config.HUD_VALUE_SELECTOR,
        "runTimeLabel": config.RUN_TIME_LABEL,
    }


def parse_number(text: Any) -> float | None:
    match = _NUMBER.search(str(text)) if text is not None else None
    return float(match.group().replace(",", "")) if match else None


def parse_spare_hits(text: Any) -> int | None:
    value = str(text or "").strip().upper()
    if not value:
        return None
    if "NEXT HIT ENDS" in value:
        return 0
    number = parse_number(value)
    return int(number) if number is not None else None


def parse_chain(text: Any) -> int:
    match = _CHAIN.search(str(text or "").upper())
    return int(match.group(1)) if match else 0


def parse_hud(raw: Mapping[str, Any]) -> HudState:
    stats = {str(label).upper(): value for label, value in (raw.get("stats") or {}).items()}
    return HudState(
        charge_pct=parse_number(raw.get("charge")),
        velocity_kmh=parse_number(stats.get(config.VELOCITY_LABEL)),
        run_time_s=parse_number(stats.get(config.RUN_TIME_LABEL)),
        distance_km=parse_number(raw.get("distance")),
        route_km=parse_number(raw.get("routeTotal")),
        spare_hits=parse_spare_hits(raw.get("spareHits")),
        chain=parse_chain(raw.get("chain")),
        drafting=bool(raw.get("drafting")),
        downhill=bool(raw.get("downhill")),
        finish_visible=bool(raw.get("finish")),
        prompt_visible=bool(raw.get("promptVisible")),
        result_visible=bool(raw.get("resultVisible")),
        result_text=str(raw.get("resultText") or ""),
        charge_fine_pct=parse_number(raw.get("chargeFill")),
    )


def hud_features(state: HudState) -> np.ndarray:
    progress = 0.0
    if state.distance_km is not None and state.route_km:
        progress = state.distance_km / state.route_km
    values = [
        (state.charge_pct or 0.0) / 100.0,
        (state.velocity_kmh or 0.0) / config.VELOCITY_SCALE_KMH,
        (state.spare_hits or 0) / config.SPARE_HITS_SCALE,
        state.chain / config.CHAIN_SCALE,
        float(state.drafting),
        float(state.downhill),
        progress,
    ]
    return np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)


def decode_frame(data: str, width: int = config.FRAME_WIDTH, height: int = config.FRAME_HEIGHT) -> np.ndarray:
    return np.frombuffer(base64.b64decode(data), dtype=np.uint8).reshape(height, width)


def decode_lane_capture(raw: Mapping[str, Any] | None) -> tuple[np.ndarray, np.ndarray | None, int] | None:
    """Return the RGBA track capture, the white-pixel count per background row and the row sample width."""
    if not raw or not raw.get("rgba"):
        return None
    width, height = int(raw["width"]), int(raw["height"])
    rgba = np.frombuffer(base64.b64decode(raw["rgba"]), dtype=np.uint8).reshape(height, width, 4)
    row_white = raw.get("rowWhite")
    return (
        rgba,
        np.asarray(row_white, dtype=np.float32) if row_white else None,
        int(raw.get("rowSamples") or 0),
    )


class TextLine(NamedTuple):
    """A line of floating text found in the lane capture: its rows, first column and width in capture pixels."""

    top: int
    bottom: int
    first: int
    width: int


def _stretches(flags: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    """(first, last) index of each stretch of true entries that have at most `max_gap` false entries between."""
    indices = np.flatnonzero(flags)
    if indices.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(indices) > max_gap + 1)
    firsts = np.concatenate(([indices[0]], indices[breaks + 1]))
    lasts = np.concatenate((indices[breaks], [indices[-1]]))
    return list(zip(firsts.tolist(), lasts.tolist()))


def amber_text_mask(rgba: np.ndarray) -> np.ndarray:
    """Pixels coloured like the game's amber labels: warm, but not as bright as a cream car or as red as a cone."""
    red = rgba[..., 0].astype(np.int16)
    green = rgba[..., 1].astype(np.int16)
    blue = rgba[..., 2].astype(np.int16)
    return (
        (rgba[..., 3] >= config.WARNING_TEXT_ALPHA_MIN)
        & (red >= config.WARNING_TEXT_RED[0])
        & (red <= config.WARNING_TEXT_RED[1])
        & (blue <= config.WARNING_TEXT_BLUE_MAX)
        & (red - blue >= config.WARNING_TEXT_RED_OVER_BLUE_MIN)
        & (green - blue >= config.WARNING_TEXT_GREEN_OVER_BLUE_MIN)
        & (green * 100 >= red * config.WARNING_TEXT_GREEN_PERCENT_OF_RED_MIN)
        & (green <= red + config.WARNING_TEXT_GREEN_OVER_RED_MAX)
    )


def warning_text_lines(rgba: np.ndarray) -> list[TextLine]:
    """Lines of amber text left of the obstacle zone in the lane capture, at least WARNING_TEXT_WIDTH_MIN wide.

    A line is a thin band of rows whose amber pixels, ignoring small gaps, make a wide and dense stretch of columns.
    """
    mask = amber_text_mask(rgba[:, : config.WARNING_TEXT_MAX_COL])
    min_rows, max_rows = config.WARNING_TEXT_LINE_ROWS
    lines = []
    for top, bottom in _stretches(mask.sum(axis=1) >= config.WARNING_TEXT_ROW_PIXELS, 0):
        height = bottom - top + 1
        if not min_rows <= height <= max_rows:
            continue
        band = mask[top : bottom + 1]
        stretches = _stretches(band.any(axis=0), config.WARNING_TEXT_COLUMN_GAP_MAX)
        first, last = max(stretches, key=lambda stretch: stretch[1] - stretch[0])
        width = last - first + 1
        density = band[:, first : last + 1].sum() / (height * width)
        if width >= config.WARNING_TEXT_WIDTH_MIN and density >= config.WARNING_TEXT_DENSITY_MIN:
            lines.append(TextLine(top, bottom, first, width))
    return lines


def frame_from_image(
    image_bytes: bytes,
    crop: Sequence[float] = config.FRAME_CROP,
    width: int = config.FRAME_WIDTH,
    height: int = config.FRAME_HEIGHT,
) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as image:
        gray = image.convert("L")
        image_width, image_height = gray.size
        box = (
            round(image_width * crop[0]),
            round(image_height * crop[1]),
            round(image_width * crop[2]),
            round(image_height * crop[3]),
        )
        resized = gray.crop(box).resize((width, height), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.uint8)


def save_frame_preview(frame: np.ndarray, path: Path, scale: int = 4) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(frame)
    image.resize((image.width * scale, image.height * scale), Image.Resampling.NEAREST).save(path)
