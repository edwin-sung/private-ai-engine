"""Gymnasium environment that plays the browser racing game through Playwright."""

from __future__ import annotations

import json
import sys
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Route
from playwright.sync_api import sync_playwright

import config
from strategy import (
    LANE_FEATURE_COUNT,
    AdvisorParams,
    LaneView,
    PlayerLaneTracker,
    ScrollEstimator,
    StrategyShaper,
    air_time_s,
    build_lane_view,
)
from telemetry import RunRecorder
from vision_utils import (
    HUD_FEATURE_COUNT,
    HUD_SCRIPT,
    OBSERVE_SCRIPT,
    RUN_STARTED_SCRIPT,
    HudState,
    decode_frame,
    decode_lane_capture,
    frame_from_image,
    hud_args,
    hud_features,
    observe_args,
    parse_hud,
    run_started_args,
    warning_text_lines,
)

LIVE_RUN_NOTICE = (
    "This prototype displays test leaderboard and reward data. "
    "Keep automated runs transparent and use the explicit opt-in and run limit."
)

ACTION_LABELS = {0: "STAY", 1: "MOVE UP", 2: "MOVE DOWN", 3: "JUMP"}
DEMO_OVERLAY_SCRIPT = """
message => {
  let overlay = document.getElementById('rl-harness-demo-status');
  if (!overlay) {
    overlay = document.createElement('div');
    overlay.id = 'rl-harness-demo-status';
    overlay.setAttribute('role', 'status');
    overlay.setAttribute('aria-label', 'Automated racing agent status');
    overlay.style.cssText = 'position:fixed;right:16px;top:16px;z-index:2147483647;'
      + 'padding:10px 14px;border:1px solid #8cc8ff;border-radius:8px;'
      + 'background:rgba(8,18,30,.9);color:#fff;font:600 14px/1.4 sans-serif;'
      + 'letter-spacing:.04em;pointer-events:none;box-shadow:0 2px 12px rgba(0,0,0,.4)';
    document.body.appendChild(overlay);
  }
  overlay.textContent = message;
}
"""
# With --page-diagnostics, in the game's own page only: the browser's own long-task, request-timing and frame-gap
# entries, to see what the page does while a run is stalled. It reads no game state and sends nothing.
PAGE_DIAGNOSTICS_SCRIPT = """
(() => {
  if (window.top !== window || window.__diag || location.hostname !== %s) return;
  const diag = { long_tasks: [], resources: [], frame_gaps: [] };
  window.__diag = diag;
  const watch = (type, collect) => {
    try {
      new PerformanceObserver(list => list.getEntries().forEach(collect)).observe({ type, buffered: true });
    } catch (error) {}
  };
  watch('longtask', entry => diag.long_tasks.push([entry.startTime, entry.duration]));
  watch('resource', entry => {
    if (!['fetch', 'xmlhttprequest', 'beacon'].includes(entry.initiatorType)) return;
    try {
      const url = new URL(entry.name);
      diag.resources.push([entry.startTime, entry.responseEnd, entry.initiatorType, url.hostname, url.pathname]);
    } catch (error) {}
  });
  let last = performance.now();
  const tick = now => {
    if (now - last > %d) diag.frame_gaps.push([last, now - last]);
    last = now;
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
})();
"""
PAGE_DIAGNOSTICS_DUMP_SCRIPT = """
() => window.__diag && {
  now: performance.now(),
  long_tasks: window.__diag.long_tasks,
  resources: window.__diag.resources,
  frame_gaps: window.__diag.frame_gaps,
}
"""
PAGE_CLOCK_SCRIPT = "() => performance.now()"
DIAGNOSTICS_FRAME_GAP_MS = 100
DIAGNOSTICS_CLOCK_SAMPLES = 3
CONTROL_INPUT_SCRIPT = """
(() => {
  if (window.top !== window || location.hostname !== %s || window.__racingInputEvidence) return;
  const evidence = { events: [], dropped: 0, automationKey: null };
  window.__racingInputEvidence = evidence;
  const controls = new Set(%s);
  const record = event => {
    if (!event.isTrusted || !controls.has(event.code) || event.ctrlKey || event.altKey || event.metaKey) return;
    if (event.target instanceof Element && event.target.closest('input,textarea,[contenteditable]')) return;
    if (evidence.events.length >= 16384) {
      evidence.dropped++;
      return;
    }
    evidence.events.push({
      t_ms: performance.now(), key: event.code, type: event.type, repeat: event.repeat,
      automation: evidence.automationKey === event.code || evidence.automationBurst === true
    });
  };
  window.addEventListener('keydown', record, { capture: true, passive: true });
  window.addEventListener('keyup', record, { capture: true, passive: true });
})();
"""
CONTROL_INPUT_DUMP_SCRIPT = """
() => window.__racingInputEvidence && {
  now: performance.now(),
  events: window.__racingInputEvidence.events,
  dropped: window.__racingInputEvidence.dropped,
}
"""
CONTROL_INPUT_POLL_SCRIPT = """
cursor => {
  const evidence = window.__racingInputEvidence;
  if (!evidence || evidence.dropped || cursor > evidence.events.length)
    throw new Error('Manual control observer unavailable or lost events');
  return { now: performance.now(), events: evidence.events.slice(cursor), cursor: evidence.events.length };
}
"""
CONTROL_INPUT_AUTOMATION_SCRIPT = """
key => {
  const evidence = window.__racingInputEvidence;
  if (!evidence) throw new Error('Manual control observer unavailable');
  if (key === null && evidence.automationKey !== null) {
    const events = evidence.events.slice(evidence.automationStart);
    const expected = evidence.automationKey;
    evidence.automationKey = null;
    if (events.length !== 2 || events[0].key !== expected || events[1].key !== expected ||
        events[0].type !== 'keydown' || events[0].repeat || events[1].type !== 'keyup')
      throw new Error('Ambiguous overlapping manual and automated control input');
    return;
  }
  evidence.automationStart = evidence.events.length;
  evidence.automationKey = key;
}
"""
CONTROL_INPUT_BURST_START_SCRIPT = """
() => {
  const evidence = window.__racingInputEvidence;
  if (!evidence || evidence.automationKey !== null || evidence.automationBurst)
    throw new Error('Manual control observer unavailable for fast keys');
  evidence.automationStart = evidence.events.length;
  evidence.automationBurst = true;
}
"""
CONTROL_INPUT_BURST_END_SCRIPT = """
keys => {
  const evidence = window.__racingInputEvidence;
  if (!evidence || !evidence.automationBurst)
    throw new Error('Manual control observer unavailable for fast keys');
  evidence.automationBurst = false;
  const events = evidence.events.slice(evidence.automationStart);
  if (events.length !== keys.length * 2 || events.some((event, index) =>
    event.key !== keys[Math.floor(index / 2)] ||
    event.type !== (index % 2 ? 'keyup' : 'keydown') || event.repeat))
    throw new Error('Ambiguous overlapping manual and automated fast keys');
}
"""
HANDOVER_SCRIPT = """
(() => {
  if (window.top !== window || location.hostname !== %s) return;
  window.__racingHandover = false;
  window.addEventListener('keydown', event => {
    if (!event.isTrusted || event.code !== 'KeyH' || event.repeat || event.ctrlKey || event.altKey || event.metaKey) return;
    if (event.target instanceof Element && event.target.closest('input,textarea,[contenteditable]')) return;
    window.__racingHandover = true;
  }, { capture: true, passive: true });
})();
"""
HANDOVER_POLL_SCRIPT = "() => window.__racingHandover"
HANDOVER_RESET_SCRIPT = "() => { if (typeof window.__racingHandover !== 'boolean') throw new Error('Handover observer unavailable'); window.__racingHandover = false; }"
# A page kept open across runs keeps its observers: empty what they collected so each run starts afresh.
PAGE_EVIDENCE_RESET_SCRIPT = """
() => {
  if (window.__racingInputEvidence) {
    window.__racingInputEvidence.events = [];
    window.__racingInputEvidence.dropped = 0;
  }
  if (window.__diag) {
    window.__diag.long_tasks = [];
    window.__diag.resources = [];
    window.__diag.frame_gaps = [];
  }
}
"""


def control_input_script(host: str) -> str:
    """Observe only gameplay controls in the game's top page, without intercepting or changing them."""
    return CONTROL_INPUT_SCRIPT % (json.dumps(host), json.dumps(list(config.KEY_BINDINGS.values())))


def handover_script(host: str) -> str:
    return HANDOVER_SCRIPT % json.dumps(host)


class AuthenticationRequiredError(RuntimeError):
    """The saved browser profile is not signed in to the game."""


class BrowserSessionError(RuntimeError):
    """The browser could not load or drive the game."""


class LiveRunNotAllowedError(RuntimeError):
    """A live run was requested without explicit permission."""


class LiveRunLimitError(RuntimeError):
    """The configured number of live runs has already been started."""


class _RunCutOff(Exception):
    """A pause saw the run reach a point it is cut off at (`reason`: 'hard-stop' or 'standstill-stop'); `state` is
    the HUD that showed it."""

    def __init__(self, state: HudState, reason: str) -> None:
        super().__init__(reason)
        self.state = state
        self.reason = reason


def action_wait_seconds(last_action_at: float | None, now: float, cooldown_s: float, delay_s: float = 0.0) -> float:
    """Seconds to hold the next key back: the cooldown since the last key, or a requested delay if longer."""
    cooldown = 0.0 if last_action_at is None else cooldown_s - (now - last_action_at)
    return max(0.0, cooldown, delay_s)


def key_gap_seconds(cooldown_s: float, requested_s: float | None = None) -> float:
    """The gap kept after the previous key: the cooldown, or a shorter one asked for by a planned key sequence."""
    if requested_s is None:
        return cooldown_s
    return min(cooldown_s, max(config.MIN_KEY_GAP_MS / 1000.0, requested_s))


def page_diagnostics_script(host: str) -> str:
    """The init script that collects the page's timing entries, limited to documents served from `host`."""
    return PAGE_DIAGNOSTICS_SCRIPT % (json.dumps(host), DIAGNOSTICS_FRAME_GAP_MS)


def page_clock_offset(samples: Sequence[tuple[float, float, float]]) -> tuple[float, float]:
    """Seconds to add to page time to get recorder time, and how uncertain that is (the round trip).

    Each sample is (recorder time before reading the page's clock, page time read, recorder time after); the one
    with the shortest round trip puts the page's reading closest to the midpoint.
    """
    before, page_s, after = min(samples, key=lambda sample: sample[2] - sample[0])
    return (before + after) / 2.0 - page_s, after - before


def diagnostics_record(raw: Mapping[str, Any], offset_s: float, round_trip_s: float) -> dict[str, Any]:
    """The page's timing entries as saved with the telemetry: times in recorder seconds, durations in seconds."""

    def at(page_ms: float) -> float:
        return round(page_ms / 1000.0 + offset_s, 3)

    return {
        "clock_offset_s": round(offset_s, 4),
        "clock_round_trip_s": round(round_trip_s, 4),
        "long_tasks": [[at(start), round(duration / 1000.0, 3)] for start, duration in raw["long_tasks"]],
        "frame_gaps": [[at(start), round(gap / 1000.0, 3)] for start, gap in raw["frame_gaps"]],
        "resources": [[at(start), at(end), kind, host, path] for start, end, kind, host, path in raw["resources"]],
    }


def episode_outcome(state: HudState) -> str | None:
    reached_finish = (
        state.distance_km is not None
        and state.route_km is not None
        and state.distance_km >= state.route_km
    )
    if reached_finish:
        return "finished"
    if state.result_visible:
        return "ended"
    return None


def should_stop_before_end(state: HudState) -> bool:
    """True once the run is close enough to its end that the game could finish it on the next step."""
    if state.spare_hits == 0:
        return True
    if state.charge_pct is not None and state.charge_pct <= config.STOP_BEFORE_END_CHARGE_PCT:
        return True
    return (
        state.distance_km is not None
        and state.route_km is not None
        and state.distance_km >= state.route_km - config.STOP_BEFORE_END_ROUTE_MARGIN_KM
    )


def expand_view(page: Any, timeout_s: float = config.LARGER_VIEW_TIMEOUT_S, poll_s: float = 0.05) -> None:
    """Press the game's "Larger view" pill unless it is already on, and wait until its label shows it is."""
    button = page.locator(config.LARGER_VIEW_SELECTOR)
    # The label starts with an arrow icon ("\u2922 Larger view" / "\u2921 Compact view").
    if config.LARGER_VIEW_ACTIVE_LABEL in button.inner_text():
        return
    button.click()
    deadline = time.perf_counter() + timeout_s
    while True:
        if config.LARGER_VIEW_ACTIVE_LABEL in button.inner_text():
            return
        if time.perf_counter() >= deadline:
            raise BrowserSessionError("The game's Larger view did not switch on.")
        time.sleep(poll_s)


def hard_stop_reached(state: HudState, limit_s: float | None) -> bool:
    """True once the run timer shows the hard stop with the run still going (not finished, no result up)."""
    return (
        bool(limit_s)
        and state.run_time_s is not None
        and state.run_time_s >= limit_s
        and episode_outcome(state) is None
    )


def standstill_eta_s(samples: Sequence[tuple[float, float]]) -> float | None:
    """Seconds until the HUD speed reaches 0 at the rate it fell over the last STANDSTILL_WINDOW_S of `samples`
    ((run timer s, speed km/h) of a coast, oldest first), or None if it is not falling at a measurable rate."""
    if not samples:
        return None
    end_s, speed = samples[-1]
    start_s, start_speed = next(sample for sample in samples if sample[0] >= end_s - config.STANDSTILL_WINDOW_S)
    span = end_s - start_s
    if span < config.STANDSTILL_MIN_SPAN_S:
        return None
    rate = (start_speed - speed) / span
    if rate < config.STANDSTILL_MIN_DECEL_KMH_S:
        return None
    return speed / rate


def run_setback(previous: HudState, current: HudState) -> str | None:
    """'hit' if the car used up a spare hit since the previous look, else 'missed-strip' if the strip chain was
    reset (the car jumped, or a strip passed without a pickup)."""
    if previous.spare_hits is not None and current.spare_hits is not None and current.spare_hits < previous.spare_hits:
        return "hit"
    if current.chain < previous.chain:
        return "missed-strip"
    return None


def compute_reward(
    previous: HudState,
    current: HudState,
    action: int,
    outcome: str | None,
    weights: Mapping[str, float] = config.REWARD_WEIGHTS,
) -> float:
    reward = weights["step"]
    if previous.distance_km is not None and current.distance_km is not None:
        reward += max(0.0, current.distance_km - previous.distance_km) * weights["progress_per_km"]
    if previous.charge_pct is not None and current.charge_pct is not None:
        reward += max(0.0, current.charge_pct - previous.charge_pct) * weights["charge_gain_per_pct"]
    if previous.spare_hits is not None and current.spare_hits is not None:
        reward += max(0, previous.spare_hits - current.spare_hits) * weights["hit"]
    if action != 0:
        reward += weights["action"]
    if outcome == "finished":
        run_time = current.run_time_s if current.run_time_s is not None else weights["finish_reference_time_s"]
        reward += weights["finish"] + (weights["finish_reference_time_s"] - run_time) * weights["finish_time_per_s"]
    elif outcome == "ended":
        reward += weights["game_over"]
    return reward


class BrowserRacingEnv(gym.Env):
    """Plays the live game using only its visible HUD text and canvas pixels."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        allow_live_runs: bool = False,
        max_live_runs: int = 1,
        headless: bool = False,
        profile_dir: Path = config.PROFILE_DIR,
        channel: str = config.BROWSER_CHANNEL,
        step_interval_ms: int = config.STEP_INTERVAL_MS,
        action_cooldown_ms: int = config.ACTION_COOLDOWN_MS,
        max_episode_steps: int = config.MAX_EPISODE_STEPS,
        strategy_shaping: bool = config.STRATEGY_SHAPING_ENABLED,
        stop_before_end: bool = False,
        stop_on_hit: bool = False,
        stop_on_missed_strip: bool = False,
        stop_on_strip_warning: bool = False,
        stop_at_last_hit: bool = False,
        recorder: RunRecorder | None = None,
        page_diagnostics: bool = False,
        mute: bool = False,
        hard_stop_s: float | None = config.HARD_STOP_RUN_TIME_S,
        stop_before_standstill_s: float | None = None,
        manual_vault: bool = False,
        manual_trail_assist: bool = False,
        quick_strip_keys: bool = False,
        manual_start: bool = False,
        restart_in_page: bool = False,
        record_video_dir: Path | None = None,
        manual_only: bool = False,
        larger_view: bool = False,
    ) -> None:
        super().__init__()
        if max_live_runs < 0:
            raise ValueError("max_live_runs must be zero or greater.")
        if action_cooldown_ms < 0:
            raise ValueError("action_cooldown_ms must be zero or greater.")
        if hard_stop_s is not None and hard_stop_s < 0:
            raise ValueError("hard_stop_s must be zero (off) or greater.")
        if stop_before_standstill_s is not None and stop_before_standstill_s < 0:
            raise ValueError("stop_before_standstill_s must be zero (off) or greater.")
        self.allow_live_runs = allow_live_runs
        self.max_live_runs = max_live_runs
        self.headless = headless
        self.profile_dir = Path(profile_dir)
        self.channel = channel
        self.step_interval_s = step_interval_ms / 1000.0
        self.action_cooldown_s = action_cooldown_ms / 1000.0
        self.max_episode_steps = max_episode_steps
        self.strategy_shaping = strategy_shaping
        self.stop_before_end = stop_before_end
        self.stop_on_hit = stop_on_hit
        self.stop_on_missed_strip = stop_on_missed_strip
        self.stop_on_strip_warning = stop_on_strip_warning
        self.stop_at_last_hit = stop_at_last_hit
        self.recorder = recorder
        self.page_diagnostics = page_diagnostics
        self.mute = mute
        self.hard_stop_s = hard_stop_s or None
        self.stop_before_standstill_s = stop_before_standstill_s or None
        # A player sends a vault's lane keys in the air by hand: read where the car landed off the camera.
        self.manual_vault = manual_vault
        self.manual_trail_assist = manual_trail_assist
        self.quick_strip_keys = quick_strip_keys
        self._input_cursor = 0
        self._manual_actions: list[int] = []
        self._fast_lane_pending = False
        self._fast_lane_after = 0.0
        self._fast_lane_deadline = 0.0
        self._fast_lane_candidate: int | None = None
        self._fast_lane_count = 0
        self.manual_start = manual_start
        # The player drives the whole run: H never hands over (with restart_in_page it still starts the next run).
        self.manual_only = manual_only
        self.manual_opening = manual_start
        # Pause a cut-off run with the game's own "Restart run" and confirm it for the next run, in the same window.
        self.restart_in_page = restart_in_page
        # Maximised window with the game's "Larger view" on: more road ahead (config.use_view(larger=True) remaps it).
        self.larger_view = larger_view
        # Playwright records the whole browser window to a .webm here (finished when the browser closes).
        self.record_video_dir = None if record_video_dir is None else Path(record_video_dir)
        self._video_started_at: float | None = None
        self._video_path: str | None = None
        self._page_used = False
        self._handover_requested = False
        self._handover_lane: int | None = None
        self._handover_lane_count = 0
        self._vision_lane: int | None = None
        # (run timer s, speed km/h) readings of the coast under way, and the spare hits it began with.
        self._coast: list[tuple[float, float]] = []
        self._coast_hits: int | None = None
        self._diagnostics: dict[str, Any] | None = None
        self._inputs_captured = False
        self.live_runs_started = 0
        self._start_request_pending = False
        self._unexpected_run_start = False
        self.last_frame_source: str | None = None
        self.last_lane_view = LaneView.empty()
        self.last_lane_capture: tuple[np.ndarray, float] | None = None

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Dict(
            {
                "frames": spaces.Box(
                    low=0,
                    high=255,
                    shape=(config.FRAME_STACK, config.FRAME_HEIGHT, config.FRAME_WIDTH),
                    dtype=np.uint8,
                ),
                "hud": spaces.Box(low=0.0, high=1.0, shape=(HUD_FEATURE_COUNT,), dtype=np.float32),
                "lanes": spaces.Box(low=0.0, high=1.0, shape=(LANE_FEATURE_COUNT,), dtype=np.float32),
            }
        )

        self._playwright = None
        self._context = None
        self._page = None
        self._cdp = None
        self._frames: deque[np.ndarray] = deque(maxlen=config.FRAME_STACK)
        self._state: HudState | None = None
        self._steps = 0
        self._last_hit_step: int | None = None
        self._excused_warning_step: int | None = None
        self._last_action_at: float | None = None
        self._dividers: tuple[float, float] | None = None
        self._resized_warned = False
        self._shaper = StrategyShaper()
        self._scroll = ScrollEstimator()
        self._player_lane = PlayerLaneTracker(
            landing_confirm_frames=config.MANUAL_VAULT_CONFIRM_FRAMES if manual_vault else None,
            landing_window_s=config.MANUAL_VAULT_LANDING_WINDOW_S,
            landing_lookback_s=config.MANUAL_VAULT_LOOKBACK_S if manual_vault else 0.0,
        )

    def open(self) -> None:
        """Open the signed-in game page without starting a race."""
        if self._page is not None and not self._page.is_closed():
            return
        self._close_browser()
        self._page_used = False
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._playwright = sync_playwright().start()
            video: dict[str, Any] = {}
            if self.record_video_dir is not None:
                self.record_video_dir.mkdir(parents=True, exist_ok=True)
                size = config.LARGER_VIEW_SCREEN if self.larger_view else config.VIEWPORT
                video = {"record_video_dir": str(self.record_video_dir), "record_video_size": size}
            args = ["--mute-audio"] if self.mute else []  # silences the browser; the game's M key is never pressed
            if self.larger_view:
                # Maximised, with the window's own size as the page size (a null viewport cannot set the pixel
                # density; the 2560x1440 screen runs at 100% scaling, so it is 1 as in the compact view).
                window: dict[str, Any] = {"no_viewport": True}
                args.append("--start-maximized")
            else:
                # Same pixel density headed or headless, so manual recordings match autoplay's canvas.
                window = {"viewport": config.VIEWPORT, "device_scale_factor": 1}
            self._context = self._playwright.chromium.launch_persistent_context(
                user_data_dir=str(self.profile_dir),
                channel=self.channel,
                headless=self.headless,
                args=args,
                **window,
                **video,
            )
            self._page = self._context.pages[0] if self._context.pages else self._context.new_page()
            # The recording starts with the page, not the browser: timed from the launch, the slow-motion overlay
            # ran 0.75-0.80 s behind the HUD in the video (5 manual runs of 10 Dec 2026).
            self._video_started_at = time.perf_counter()
            self._video_path = None
            if self.record_video_dir is not None and self._page.video is not None:
                self._video_path = str(Path(self._page.video.path()).resolve())
            self._context.route("**/api/runs/start**", self._guard_run_start)
            if self.page_diagnostics:
                self._page.add_init_script(page_diagnostics_script(config.GAME_HOST))
            if self.manual_trail_assist or (self.manual_vault and self.recorder is not None):
                self._page.add_init_script(control_input_script(config.GAME_HOST))
            if self.manual_start:
                self._page.add_init_script(handover_script(config.GAME_HOST))
            if self.recorder is not None:
                recorder = self.recorder
                self._page.on("request", lambda r: recorder.note_request(r.resource_type, r.method, r.url))
                self._page.on("websocket", lambda ws: recorder.note_request("websocket", "WS", ws.url))
            self._page.goto(config.GAME_URL, wait_until="domcontentloaded", timeout=config.PAGE_LOAD_TIMEOUT_MS)
            try:
                # A signed-in profile can still bounce through the sign-in page silently before landing on the game.
                self._page.wait_for_url(
                    lambda url: urlparse(url).hostname == config.GAME_HOST,
                    wait_until="domcontentloaded",
                    timeout=config.SIGN_IN_REDIRECT_TIMEOUT_MS,
                )
            except PlaywrightError:
                raise AuthenticationRequiredError(
                    f"The browser profile is not signed in (stopped at {urlparse(self._page.url).hostname}). "
                    "Run `python auth_setup.py` and sign in first."
                ) from None
            self._page.locator(config.CHARGE_METER_SELECTOR).wait_for(
                state="visible", timeout=config.PAGE_LOAD_TIMEOUT_MS
            )
            if self.larger_view:
                expand_view(self._page)
            if self.quick_strip_keys:
                self._cdp = self._context.new_cdp_session(self._page)
        except AuthenticationRequiredError:
            self._close_browser()
            raise
        except PlaywrightError as exc:
            self._close_browser()
            raise BrowserSessionError(f"Could not load the game: {exc}") from exc

    def observe(self, *, focus_stage: bool = False) -> tuple[HudState, np.ndarray]:
        """Read the visible HUD and a processed grayscale frame; lane features land in `last_lane_view`."""
        if self._page is None:
            raise RuntimeError("Call open() or reset() before observe().")
        raw = self._page.evaluate(OBSERVE_SCRIPT, observe_args(focus_stage))
        if self.manual_trail_assist:
            self._poll_manual_inputs()
        if self.recorder is not None:
            if raw.get("guideClosed"):
                self.recorder.event("guide-closed")
            if raw.get("focusTakenBy"):
                self.recorder.event(f"focus-taken {raw['focusTakenBy']}")
        state = parse_hud(raw["hud"])
        self.last_lane_view = self._lane_view(raw.get("lanes"))
        if raw.get("frame"):
            self.last_frame_source = "canvas"
            return state, decode_frame(raw["frame"])
        self.last_frame_source = "screenshot"
        image = self._page.locator(config.CANVAS_SELECTORS[-1]).screenshot()
        return state, frame_from_image(image)

    def _lane_view(self, raw: Mapping[str, Any] | None) -> LaneView:
        if self._fast_lane_pending and time.perf_counter() > self._fast_lane_deadline:
            raise PlaywrightError("Could not confirm the car's lane after fast keys.")
        capture = decode_lane_capture(raw)
        if capture is None:
            self.last_lane_capture = None
            self._vision_lane = None
            return LaneView.empty()
        rgba, row_white, row_samples = capture
        canvas_height = float(raw["canvasHeight"])
        track_height = raw.get("trackHeight")
        if track_height is not None and float(track_height) != canvas_height and not self._resized_warned:
            # Autoplay's race canvas matches the 396 px background; a zoomed or resized manual window does not.
            self._resized_warned = True
            print(
                f"Race canvas is {float(track_height):.0f} px tall, not {canvas_height:.0f} px as in autoplay: "
                "press Ctrl+0 to reset browser zoom and do not resize the window.",
                file=sys.stderr,
                flush=True,
            )
        self.last_lane_capture = (rgba, canvas_height)
        view = build_lane_view(rgba, row_white, row_samples, canvas_height, self._dividers)
        self._vision_lane = view.player_lane
        if view.geometry_ok:
            self._dividers = view.dividers
        now = time.perf_counter()
        tracked = self._player_lane.update(view.player_lane, now)
        if self._fast_lane_pending:
            if now > self._fast_lane_deadline:
                raise PlaywrightError("Could not confirm the car's lane after fast keys.")
            if now >= self._fast_lane_after and view.player_lane is not None:
                if view.player_lane == self._fast_lane_candidate:
                    self._fast_lane_count += 1
                else:
                    self._fast_lane_candidate, self._fast_lane_count = view.player_lane, 1
                if self._fast_lane_count >= 2:
                    tracked = self._player_lane.lane = view.player_lane
                    self._fast_lane_pending = False
                    if self.recorder is not None:
                        self.recorder.event(f"fast keys: confirmed lane {tracked}")
        return replace(
            view,
            player_lane=tracked,
            scroll_px_s=self._scroll.update(view.motion_profile, now),
        )

    def _poll_manual_inputs(self) -> None:
        if self._page is None:
            raise RuntimeError("The manual control observer has no game page.")
        raw = self._page.evaluate(CONTROL_INPUT_POLL_SCRIPT, self._input_cursor)
        if not isinstance(raw, dict) or not isinstance(raw.get("events"), list) or not isinstance(raw.get("cursor"), int):
            raise PlaywrightError("Manual control observer returned invalid data.")
        now = time.perf_counter()
        self._input_cursor = raw["cursor"]
        keys = {key: action for action, key in config.KEY_BINDINGS.items()}
        for event in raw["events"]:
            if event["automation"] or event["type"] != "keydown" or event["repeat"]:
                continue
            action = keys[event["key"]]
            when = now - max(0.0, (raw["now"] - event["t_ms"]) / 1000.0)
            self._player_lane.press(action, when, self._landing_after_s())
            if self._fast_lane_pending:
                settle = self._landing_after_s() if action == 3 else self._player_lane.settle_s
                self._fast_lane_after = max(self._fast_lane_after, when + settle)
                self._fast_lane_deadline = max(self._fast_lane_deadline, self._fast_lane_after + 2.0)
                self._fast_lane_count = 0
            self._last_action_at = max(self._last_action_at or when, when)
            self._manual_actions.append(action)
        if self._manual_actions:
            self.last_lane_view = replace(self.last_lane_view, player_lane=self._player_lane.lane)

    def take_manual_actions(self) -> tuple[int, ...]:
        actions = tuple(self._manual_actions)
        self._manual_actions.clear()
        return actions

    @property
    def fast_keys_pending(self) -> bool:
        return self._fast_lane_pending

    def _send_fast_actions(
        self, actions: Sequence[int], gap_s: float = 0.005, *, jump_gap_s: float | None = None
    ) -> None:
        if self._page is None or self._context is None:
            raise RuntimeError("The fast-key experiment requires an open browser.")
        if len(actions) not in (2, 3) or any(action not in config.KEY_BINDINGS for action in actions):
            raise ValueError("Invalid fast-key sequence.")
        if not 0.005 <= gap_s <= self.action_cooldown_s:
            raise ValueError("Fast key gap must be between 5 ms and the normal cooldown.")
        if jump_gap_s is not None and not 0.005 <= jump_gap_s <= self.action_cooldown_s:
            raise ValueError("Fast jump gap must be between 5 ms and the normal cooldown.")
        if self._player_lane.lane is None:
            raise PlaywrightError("Cannot send fast keys without a known player lane.")
        if self._cdp is None:
            self._cdp = self._context.new_cdp_session(self._page)
        keys = [config.KEY_BINDINGS[action] for action in actions]
        virtual_keys = {"Space": 32, "ArrowUp": 38, "ArrowDown": 40}
        commands: list[tuple[str, float, float]] = []
        recorder = self.recorder
        offset = (recorder.elapsed() - time.perf_counter()) if recorder is not None else 0.0
        self._page.evaluate(CONTROL_INPUT_BURST_START_SCRIPT)
        try:
            deadline = time.perf_counter()
            for action, code in zip(actions, keys):
                remaining = deadline - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
                started = time.perf_counter()
                event = {
                    "key": " " if code == "Space" else code, "code": code,
                    "windowsVirtualKeyCode": virtual_keys[code],
                }
                self._cdp.send("Input.dispatchKeyEvent", {"type": "keyDown", **event})
                try:
                    self._cdp.send("Input.dispatchKeyEvent", {"type": "keyUp", **event})
                finally:
                    completed = time.perf_counter()
                    commands.append((code, started, completed))
                self._player_lane.press(action, started, self._landing_after_s())
                jump_gap = (0.005 if len(actions) == 3 else gap_s) if jump_gap_s is None else jump_gap_s
                deadline = started + (jump_gap if action == 3 else gap_s)
        finally:
            self._page.evaluate(CONTROL_INPUT_BURST_END_SCRIPT, keys)
            if recorder is not None:
                for code, started, completed in commands:
                    recorder.input_command(code, started + offset, completed + offset)
                recorder.event("fast keys " + " ".join(keys))
        self._last_action_at = commands[-1][1]
        self._fast_lane_pending = True
        self._fast_lane_after = max(
            commands[-1][1] + self._player_lane.settle_s,
            commands[0][1] + self._landing_after_s() if actions[0] == 3 else 0.0,
        )
        self._fast_lane_deadline = self._fast_lane_after + 2.0
        self._fast_lane_candidate = None
        self._fast_lane_count = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        self._authorize_live_run()
        self._save_telemetry("reset")
        self.open()
        try:
            if self._page_used:
                self._page.evaluate(PAGE_EVIDENCE_RESET_SCRIPT)
            self._input_cursor = 0
            self._manual_actions.clear()
            self._fast_lane_pending = False
            self._page_used = True
            if self.manual_start:
                self._page.evaluate(HANDOVER_RESET_SCRIPT)
                self.manual_opening = True
                self._handover_requested = False
                self._handover_lane = None
                self._handover_lane_count = 0
                self._vision_lane = None
            if self.recorder is not None:
                self.recorder.start()
                self._inputs_captured = False
                if self._video_path is not None and self._video_started_at is not None:
                    # Telemetry time t is at video time t + this offset (the video starts with the browser).
                    offset = time.perf_counter() - self._video_started_at - self.recorder.elapsed()
                    self.recorder.event(f"video {offset:.3f} {self._video_path}")
            # A start blocked earlier was aborted before it reached the game, so it does not hold up this run.
            self._unexpected_run_start = False
            try:
                self._start_run()
            finally:
                self._start_request_pending = False
            if self._unexpected_run_start:
                raise PlaywrightError("Unexpected run-start request blocked.")
            self._last_action_at = None
            self._last_hit_step = None
            self._excused_warning_step = None
            self._coast.clear()
            self._coast_hits = None
            self._dividers = None
            self._shaper.reset()
            self._scroll.reset()
            self._player_lane.reset()
            self._show_demo_status(
                "MANUAL PLAY | RECORDING, NO AUTOPLAY" if self.manual_only
                else "MANUAL OPENING | PRESS H AFTER THIRD VAULT AND LANDING" if self.manual_start
                else "AUTOMATED DEMO | READY"
            )
            state, frame = self.observe(focus_stage=True)
        except PlaywrightError as exc:
            self._abandon_run()
            raise BrowserSessionError(f"Could not start a run: {exc}") from exc
        self._state = state
        self._steps = 0
        self._frames.clear()
        for _ in range(config.FRAME_STACK):
            self._frames.append(frame)
        self._record(0, state)
        return self._observation(), self._info(None)

    def step(
        self, action: int, press_delay_s: float = 0.0, min_gap_s: float | None = None,
        observation_delay_s: float | None = None, fast_actions: Sequence[int] = (), fast_gap_s: float = 0.005,
        fast_jump_gap_s: float | None = None,
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Press the action's key (held back `press_delay_s` after the step starts, to time it within the step).

        `min_gap_s` shortens the gap kept after the previous key, for a planned key sequence.
        `observation_delay_s` can request an earlier observation without changing the key cooldown.
        """
        if self._page is None or self._state is None:
            raise RuntimeError("Call reset() before step().")
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        if self.manual_opening and action != 0:
            raise ValueError("Driving actions are disabled during the manual opening.")
        if observation_delay_s is not None and not observation_delay_s >= 0:
            raise ValueError("observation_delay_s must be non-negative.")
        if fast_actions and (not self.manual_trail_assist or action == 0):
            raise ValueError("Fast keys require manual trail assistance and an initial action.")

        started = time.perf_counter()
        previous_view = self.last_lane_view
        pressed = False
        cancelled = False
        try:
            if self._unexpected_run_start:
                raise PlaywrightError("Unexpected run-start request blocked.")
            key = config.KEY_BINDINGS.get(action)
            if key:
                gap = key_gap_seconds(self.action_cooldown_s, min_gap_s)
                wait = action_wait_seconds(self._last_action_at, started, gap, press_delay_s)
                if wait > 0:
                    self._show_demo_status(
                        f"AUTOMATED DEMO | WAITING {wait:.1f} S | {ACTION_LABELS[action]}"
                    )
                    self._pause_until(started + wait)
                if self.manual_trail_assist:
                    self._poll_manual_inputs()
                    if self._manual_actions:
                        action, key, cancelled = 0, None, True
            if key:
                if self.recorder is not None:
                    # When the key actually goes, which a delayed key no longer shows from the step times.
                    self.recorder.event(f"key {ACTION_LABELS[action]}")
                if fast_actions:
                    self._send_fast_actions((action, *fast_actions), fast_gap_s, jump_gap_s=fast_jump_gap_s)
                else:
                    recorder = self.recorder if self.manual_vault else None
                    before = recorder.elapsed() if recorder is not None else 0.0
                    completed = False
                    try:
                        if self.manual_trail_assist:
                            self._page.evaluate(CONTROL_INPUT_AUTOMATION_SCRIPT, key)
                        self._page.keyboard.press(key)
                        completed = True
                    finally:
                        if self.manual_trail_assist:
                            self._page.evaluate(CONTROL_INPUT_AUTOMATION_SCRIPT, None)
                        if recorder is not None:
                            recorder.input_command(key, before, recorder.elapsed(), completed)
                pressed = True
                if not fast_actions:
                    self._last_action_at = time.perf_counter()
                    self._player_lane.press(action, self._last_action_at, self._landing_after_s())
                self._show_demo_status(
                    f"AUTOMATED DEMO | {ACTION_LABELS[action]} | "
                    f"{gap:.2f} S MIN GAP"
                )
            else:
                self._show_demo_status(
                    "MANUAL OPENING | PRESS H AFTER THIRD VAULT AND LANDING" if self.manual_opening
                    else f"AUTOMATED DEMO | {ACTION_LABELS[action]}"
                )
            interval = self.step_interval_s if observation_delay_s is None else min(self.step_interval_s, observation_delay_s)
            self._pause_until(started + interval)
            state, frame = self.observe(focus_stage=True)
            if self._unexpected_run_start:
                raise PlaywrightError("Unexpected run-start request blocked.")
        except _RunCutOff as stop:
            return self._cut_off(stop.state, action if pressed else 0, stop.reason)
        except PlaywrightError as exc:
            self._abandon_run()
            info = self._info(None)
            info["error"] = str(exc)
            info["telemetry"] = self._save_telemetry("error")
            return self._observation(), 0.0, False, True, info

        self._steps += 1
        self._frames.append(frame)
        self._record(action, state)
        if hard_stop_reached(state, self.hard_stop_s):
            # The watch in the pauses missed it, e.g. after a stall in the page; still close before the game ends it.
            return self._cut_off(state, action, "hard-stop")
        if self._standstill_due(state):
            return self._cut_off(state, action, "standstill-stop")
        outcome = episode_outcome(state)
        reward = compute_reward(self._state, state, action, outcome)
        shaping = 0.0
        if self.strategy_shaping:
            shaping = self._shaper.reward(
                previous_view, self.last_lane_view, action, self._state, state, time.perf_counter()
            )
        terminated = outcome is not None
        setback = None if terminated else run_setback(self._state, state)
        if setback == "hit":
            self._last_hit_step = self._steps
        warning = self.stop_on_strip_warning and not terminated and self._strip_warning_shown()
        self._state = state
        # Give up on a run at its first hit, missed strip or strip warning, if asked to, and start the next one afresh.
        restart = self._restart_reason(setback, warning)
        if restart is None and self.stop_at_last_hit and not terminated and state.spare_hits == 0:
            restart = "last-hit"
        stopped = self.stop_before_end and not terminated and should_stop_before_end(state)
        if stopped or restart is not None:
            # Close the window before the game can end (and submit) the run itself.
            if self.recorder is not None:
                self.recorder.event(restart or "stopped-before-end")
            self._capture_diagnostics()
            self._abandon_run()
        truncated = not terminated and (stopped or restart is not None or self._steps >= self.max_episode_steps)
        info = self._info(restart or ("stopped" if stopped else outcome))
        info["action_cancelled_for_manual_input"] = cancelled
        info["shaping_reward"] = shaping
        info["stopped_before_end"] = stopped
        info["setback"] = setback or ("strip-warning" if warning else None)
        if terminated or truncated:
            info["telemetry"] = self._save_telemetry(info["outcome"] or "truncated")
        return self._observation(), reward + shaping, terminated, truncated, info

    def handover_ready(self) -> bool:
        """Accept H only after two matching camera lane readings, then seed the automated tracker."""
        if self.manual_only:
            return False
        if not self.manual_opening:
            return True
        if self._page is None:
            raise RuntimeError("The game page closed before manual handover.")
        if not self._handover_requested:
            requested = self._page.evaluate(HANDOVER_POLL_SCRIPT)
            if not isinstance(requested, bool):
                raise RuntimeError("The manual handover observer is unavailable.")
            if not requested:
                return False
            self._handover_requested = True
            self._handover_lane = None
            self._handover_lane_count = 0
            print("Handover requested; confirming your landed lane.", flush=True)
            return False
        seen = self._vision_lane
        if seen is None:
            self._handover_lane, self._handover_lane_count = None, 0
            return False
        if seen != self._handover_lane:
            self._handover_lane, self._handover_lane_count = seen, 1
            return False
        self._handover_lane_count += 1
        if self._handover_lane_count < 2:
            return False
        self._player_lane.reset()
        lane = self._player_lane.update(seen, time.perf_counter())
        self.last_lane_view = replace(self.last_lane_view, player_lane=lane)
        self.manual_opening = False
        if self.recorder is not None:
            self.recorder.event("manual handover")
        print(f"Advisor taking over in lane {lane + 1}.", flush=True)
        return True

    def _restart_reason(self, setback: str | None, warning: bool) -> str | None:
        """What to give the run up for at this look, if it is one of the setbacks the run was asked to stop on.

        `warning` is only ever set when the run was asked to stop on strip warnings.
        """
        if setback == "hit" and self.stop_on_hit:
            return "hit"
        if setback == "missed-strip" and self.stop_on_missed_strip:
            return "missed-strip"
        if warning:
            return "strip-warning"
        return None

    def excuse_strip_warning(self) -> None:
        """The advisor is about to clip a strip on purpose (an emergency jump off it, rather than a hit): the amber
        "clipped it" label that follows is not a strip warning to stop the run on."""
        self._excused_warning_step = self._steps

    def _strip_warning_shown(self) -> bool:
        """True if amber warning text ("+2% - clipped it", "MISSED STRIP / CHAIN LOST", ...) is up over the car.

        Amber text soon after a hit is that hit's own label ("9 HITS LEFT"), which is not a strip warning.
        """
        if self.last_lane_capture is None:
            return False
        if self._last_hit_step is not None and self._steps - self._last_hit_step <= config.HIT_LABEL_QUIET_STEPS:
            return False
        if (
            self._excused_warning_step is not None
            and self._steps - self._excused_warning_step <= config.HIT_LABEL_QUIET_STEPS + 1
        ):
            return False
        return bool(warning_text_lines(self.last_lane_capture[0]))

    def _pause_until(self, deadline: float) -> None:
        """Wait until time.perf_counter() reaches `deadline`.

        Close to the hard stop, or to the stop before a standstill, it reads the HUD all the while instead of
        sleeping, and raises as soon as the HUD shows either, so the browser closes within milliseconds of it rather
        than up to a step later.
        """
        state = self._state
        near_hard_stop = (
            self.hard_stop_s
            and state is not None
            and state.run_time_s is not None
            and state.run_time_s >= self.hard_stop_s - config.HARD_STOP_WATCH_S
        )
        eta = standstill_eta_s(self._coast) if self.stop_before_standstill_s else None
        near_standstill = eta is not None and eta <= self.stop_before_standstill_s + config.STANDSTILL_WATCH_S
        if not (near_hard_stop or near_standstill):
            remaining = deadline - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            return
        while True:
            watched = parse_hud(self._page.evaluate(HUD_SCRIPT, hud_args()))
            if episode_outcome(watched) is not None:
                return  # the game ended the run itself; the full look that follows reports it
            if hard_stop_reached(watched, self.hard_stop_s):
                raise _RunCutOff(watched, "hard-stop")
            if self._standstill_due(watched):
                raise _RunCutOff(watched, "standstill-stop")
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return
            time.sleep(min(config.HARD_STOP_POLL_S, remaining))

    def _landing_after_s(self) -> float | None:
        """With manual_vault, how long after its key a jump lands at the speed last read, plus time to settle, for
        the lane tracker; None leaves its fixed air time."""
        if not self.manual_vault:
            return None
        kmh = self._state.velocity_kmh if self._state is not None else None
        return air_time_s(AdvisorParams(), kmh) + config.MANUAL_VAULT_SETTLE_S

    def _standstill_due(self, state: HudState) -> bool:
        """Add the reading in `state` to the coast under way; True once that coast would bring the car to a stop
        within stop_before_standstill_s.

        A coast is the charge reading 0 with the run still going; a strip that brings charge back ends it, and a hit
        starts it afresh, as its sudden drop in speed is not the rate the car is slowing at.
        """
        if not self.stop_before_standstill_s:
            return False
        coasting = (
            state.charge_pct is not None
            and state.charge_pct <= 0
            and state.velocity_kmh is not None
            and state.run_time_s is not None
            and episode_outcome(state) is None
        )
        if not coasting:
            self._coast.clear()
            return False
        if state.spare_hits != self._coast_hits:
            self._coast.clear()
            self._coast_hits = state.spare_hits
        if not self._coast or state.run_time_s > self._coast[-1][0]:
            self._coast.append((state.run_time_s, state.velocity_kmh))
            while self._coast[0][0] < state.run_time_s - 2 * config.STANDSTILL_WINDOW_S:
                self._coast.pop(0)
        eta = standstill_eta_s(self._coast)
        return eta is not None and eta <= self.stop_before_standstill_s

    def _cut_off(
        self, state: HudState, action: int, reason: str
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """End the run unfinished, closing the browser before the game can finish or end it: 'hard-stop' the moment
        the timer shows the hard stop, 'standstill-stop' just before a coast brings the car to a stop. `action` is
        the key that went in the step, or 0 if none had yet."""
        reward = compute_reward(self._state, state, action, None)
        self._state = state
        if self.recorder is not None:
            self.recorder.event(reason)
        self._capture_diagnostics()
        self._abandon_run()
        info = self._info(reason)
        info["shaping_reward"] = 0.0
        info["stopped_before_end"] = False
        info["setback"] = None
        info["telemetry"] = self._save_telemetry(reason)
        return self._observation(), reward, False, True, info

    def wait_until_closed(self, poll_ms: int = 500) -> None:
        """Leave the game window as it is, e.g. showing a finished run's result, until it is closed by hand."""
        page = self._page
        if page is None:
            return
        try:
            while not page.is_closed():
                page.wait_for_timeout(poll_ms)
        except PlaywrightError:
            pass  # the window or the browser was closed during the wait
        self._close_browser()

    def close(self) -> None:
        self._save_telemetry("closed")
        self._close_browser()
        super().close()

    def _record(self, action: int, state: HudState) -> None:
        if self.recorder is not None:
            self.recorder.record(action, state, self.last_lane_view, self.last_lane_capture)

    def _save_telemetry(self, reason: str) -> str | None:
        if self.recorder is None:
            return None
        self._capture_inputs()
        if self._diagnostics is None:
            self._capture_diagnostics()
        canvas_height = self.last_lane_capture[1] if self.last_lane_capture is not None else None
        path = self.recorder.save(reason, canvas_height, self._diagnostics)
        self._diagnostics = None
        return None if path is None else str(path)

    def _capture_inputs(self) -> None:
        recorder, page = self.recorder, self._page
        if not self.manual_vault or recorder is None or not recorder.active or self._inputs_captured:
            return
        self._inputs_captured = True
        failure = None
        try:
            if page is None or page.is_closed():
                failure = "game page closed before capture"
            else:
                before = recorder.elapsed()
                raw = page.evaluate(CONTROL_INPUT_DUMP_SCRIPT)
                if raw is None:
                    failure = "game input observer was not installed"
                else:
                    samples = [(before, raw["now"] / 1000.0, recorder.elapsed())]
                    offset_s, round_trip_s = page_clock_offset(samples)
                    recorder.record_inputs(raw, offset_s, round_trip_s)
        except PlaywrightError:
            failure = "browser disconnected during input capture"
        if failure is not None:
            recorder.inputs_unavailable(failure)
            print(f"Manual input evidence unavailable: {failure}.", file=sys.stderr)

    def _capture_diagnostics(self) -> None:
        """Take the page's timing entries while its window is still open, for the telemetry of the run."""
        recorder, page = self.recorder, self._page
        if not self.page_diagnostics or recorder is None or not recorder.active or page is None or page.is_closed():
            return
        try:
            before = recorder.elapsed()
            raw = page.evaluate(PAGE_DIAGNOSTICS_DUMP_SCRIPT)
            if not raw:
                return
            samples = [(before, raw["now"] / 1000.0, recorder.elapsed())]
            for _ in range(DIAGNOSTICS_CLOCK_SAMPLES - 1):
                before = recorder.elapsed()
                page_ms = page.evaluate(PAGE_CLOCK_SCRIPT)
                samples.append((before, page_ms / 1000.0, recorder.elapsed()))
        except PlaywrightError:
            return
        offset_s, round_trip_s = page_clock_offset(samples)
        self._diagnostics = diagnostics_record(raw, offset_s, round_trip_s)

    def _authorize_live_run(self) -> None:
        if not self.allow_live_runs:
            raise LiveRunNotAllowedError(f"Live runs are disabled. {LIVE_RUN_NOTICE}")
        if self.live_runs_started >= self.max_live_runs:
            raise LiveRunLimitError(f"Live run limit reached ({self.max_live_runs}).")

    def _guard_run_start(self, route: Route) -> None:
        request = route.request
        url = urlparse(request.url)
        if request.method != "POST" or url.hostname != config.GAME_HOST or url.path != "/api/runs/start":
            route.continue_()
            return
        if self.allow_live_runs and self._start_request_pending:
            self._start_request_pending = False
            route.continue_()
            return
        self._unexpected_run_start = True
        if self.recorder is not None:
            self.recorder.event("unexpected-run-start-blocked")
        print("Unexpected run-start request blocked.", file=sys.stderr, flush=True)
        route.abort("blockedbyclient")

    def _abandon_run(self) -> None:
        """Stop a run before the game can finish or end it: pause it at the restart prompt, or close the browser."""
        if self.restart_in_page and self._page is not None and not self._page.is_closed():
            self._capture_inputs()
            try:
                self._page.locator(config.RESTART_BUTTON_SELECTOR).click(timeout=config.RESTART_CONFIRM_TIMEOUT_MS)
                self._page.locator(config.RESTART_CONFIRM_SELECTOR).wait_for(
                    state="visible", timeout=config.RESTART_CONFIRM_TIMEOUT_MS
                )
                if self.recorder is not None:
                    self.recorder.event("restart-paused")
                return
            except PlaywrightError:
                pass  # no restart prompt: fall back to closing the window
        self._close_browser()

    def _restart_in_page(self) -> bool:
        """Start the next run from the game's restart prompt, opening the prompt first if needed."""
        page = self._page
        confirm = page.locator(config.RESTART_CONFIRM_SELECTOR)
        if self.manual_start:
            # The next run starts the moment it is confirmed: hold it until the player presses H to say they are ready.
            # The key press can close the game's pause panel, so the prompt is (re)opened only afterwards.
            page.evaluate(HANDOVER_RESET_SCRIPT)
            self._show_demo_status("PAUSED | PRESS H TO START THE NEXT RUN")
            page.wait_for_function(HANDOVER_POLL_SCRIPT, timeout=0)
            page.evaluate(HANDOVER_RESET_SCRIPT)
        try:
            if not confirm.is_visible():
                restart = page.locator(config.RESTART_BUTTON_SELECTOR)
                if not restart.is_visible() or not restart.is_enabled():
                    return False
                restart.click(timeout=config.RESTART_CONFIRM_TIMEOUT_MS)
                confirm.wait_for(state="visible", timeout=config.RESTART_CONFIRM_TIMEOUT_MS)
        except PlaywrightError:
            return False
        # Count the run before clicking so a failed start can never exceed the limit.
        self.live_runs_started += 1
        if self.recorder is not None:
            self.recorder.event("restart-confirm-click")
        self._start_request_pending = True
        confirm.click()
        return True

    def _start_run(self) -> None:
        page = self._page
        if (self.manual_vault or self.manual_start) and not self.headless:
            page.bring_to_front()
            if not page.evaluate("() => document.hasFocus()"):
                raise PlaywrightError("The game window could not receive focus; click it before starting.")
        start_button = page.locator(config.START_BUTTON_SELECTOR)
        if self.larger_view:
            # A restart or reload can drop the game back to its compact view; the capture geometry assumes larger.
            expand_view(page)
        if self.restart_in_page and not start_button.is_visible() and self._restart_in_page():
            page.wait_for_function(RUN_STARTED_SCRIPT, arg=run_started_args(), timeout=config.RACE_START_TIMEOUT_MS)
            return
        if not start_button.is_visible():
            page.reload(wait_until="domcontentloaded", timeout=config.PAGE_LOAD_TIMEOUT_MS)
        start_button.wait_for(state="visible", timeout=config.PAGE_LOAD_TIMEOUT_MS)
        if self.larger_view:
            expand_view(page)
        # Count the run before clicking so a failed start can never exceed the limit.
        self.live_runs_started += 1
        if self.recorder is not None:
            self.recorder.event("start-click")
        self._start_request_pending = True
        start_button.click()
        page.wait_for_function(RUN_STARTED_SCRIPT, arg=run_started_args(), timeout=config.RACE_START_TIMEOUT_MS)

    def _observation(self) -> dict[str, np.ndarray]:
        return {
            "frames": np.stack(self._frames),
            "hud": hud_features(self._state or HudState()),
            "lanes": self.last_lane_view.features(),
        }

    def _show_demo_status(self, message: str) -> None:
        if self._page is not None:
            self._page.evaluate(DEMO_OVERLAY_SCRIPT, message)

    def _info(self, outcome: str | None) -> dict[str, Any]:
        state = self._state or HudState()
        return {
            "automated": True,
            "outcome": outcome or "",
            "finished": outcome == "finished",
            "distance_km": state.distance_km,
            "run_time_s": state.run_time_s,
            "charge_pct": state.charge_pct,
            "spare_hits": state.spare_hits,
            "result_text": state.result_text,
            "player_lane": self.last_lane_view.player_lane,
            "lane_geometry_ok": self.last_lane_view.geometry_ok,
            "live_runs_started": self.live_runs_started,
        }

    @property
    def hud_state(self) -> HudState:
        return self._state or HudState()

    def _close_browser(self) -> None:
        self._capture_inputs()
        for resource, method in ((self._context, "close"), (self._playwright, "stop")):
            if resource is not None:
                try:
                    getattr(resource, method)()
                except PlaywrightError:
                    pass
        self._playwright = None
        self._context = None
        self._page = None
        self._cdp = None
        self._unexpected_run_start = False
