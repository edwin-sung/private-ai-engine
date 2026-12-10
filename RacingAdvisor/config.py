"""Configuration for the browser racing reinforcement-learning harness."""

import os
from pathlib import Path


def default_profile_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "llm-evaluation-harness" / "playwright-profile"
    return Path.home() / ".local" / "share" / "llm-evaluation-harness" / "playwright-profile"


# Browser session
GAME_URL = "https://game.agenticengineering.aveva.com/"
GAME_HOST = "game.agenticengineering.aveva.com"
PROFILE_DIR = default_profile_dir()
BROWSER_CHANNEL = "chrome"
VIEWPORT = {"width": 1440, "height": 900}
PAGE_LOAD_TIMEOUT_MS = 60_000
SIGN_IN_REDIRECT_TIMEOUT_MS = 20_000  # time allowed for a silent single-sign-on bounce back to the game
RACE_START_TIMEOUT_MS = 20_000

# Visible race UI selectors
STAGE_SELECTOR = "#fc-stage"
PROMPT_SELECTOR = "#fc-prompt"
START_BUTTON_SELECTOR = '#fc-prompt button:has-text("Start your run")'
# "Restart run" under the track pauses the run and asks to confirm; the confirm button starts a new run at once.
RESTART_BUTTON_SELECTOR = "#fc-restart"
RESTART_CONFIRM_SELECTOR = "#fc-restart-confirm"
RESTART_CONFIRM_TIMEOUT_MS = 3_000
RESULT_PANEL_SELECTOR = "#fc-result"
CHARGE_METER_SELECTOR = "#fc-hud .fc-energy[role='meter']"
# The meter's fill width shows the charge to 0.1%; the meter's aria value is rounded to whole percent.
CHARGE_FILL_SELECTOR = "#fc-hud .fc-energy[role='meter'] .fc-energy-fill"
HUD_STAT_SELECTOR = "#fc-hud .fc-hud-stat"
HUD_LABEL_SELECTOR = ".fc-hud-label"
HUD_VALUE_SELECTOR = ".fc-hud-value"
VELOCITY_LABEL = "VELOCITY"
RUN_TIME_LABEL = "RUN TIME"
SPARE_HITS_SELECTOR = "#fc-hud .fc-chip.is-integrity"
CHAIN_SELECTOR = "#fc-hud .fc-chip.is-surge"
DRAFTING_SELECTOR = "#fc-hud .fc-chip.is-draft"
DOWNHILL_SELECTOR = "#fc-hud .fc-chip.is-downhill"
FINISH_CHIP_SELECTOR = "#fc-hud .fc-chip.is-finish"
DISTANCE_SELECTOR = "#fc-map .fc-map-head span:not(.fc-map-total)"
ROUTE_TOTAL_SELECTOR = "#fc-map .fc-map-total"
BACKGROUND_CANVAS_SELECTOR = "#fc-background"
TRACK_CANVAS_SELECTOR = "#fc-track"
CANVAS_SELECTORS = (BACKGROUND_CANVAS_SELECTOR, TRACK_CANVAS_SELECTOR)

# Actions: 0 keeps the current lane.
KEY_BINDINGS = {1: "ArrowUp", 2: "ArrowDown", 3: "Space"}
STEP_INTERVAL_MS = 100
ACTION_COOLDOWN_MS = 350
# A planned key sequence (a lane key in the air, the second lane of a crossing, a jump off a strip just after the
# lane key onto it) may ask for a shorter gap after the previous key, but never shorter than this.
MIN_KEY_GAP_MS = 100
MAX_EPISODE_STEPS = 3_000

# Observations
FRAME_WIDTH = 128
FRAME_HEIGHT = 64
FRAME_STACK = 4
# Fractions of the canvas (left, top, right, bottom): the road ahead of and around the player's car.
FRAME_CROP = (0.2, 0.3, 1.0, 1.0)
VELOCITY_SCALE_KMH = 400.0
SPARE_HITS_SCALE = 4.0
CHAIN_SCALE = 10.0

# Lane perception. The track canvas is transparent except for moving entities (cars, cones, debris,
# charge strips, drafting trails); the background canvas holds the road and its white lane dividers.
LANE_COUNT = 3
LANE_CAPTURE_SIZE = (256, 96)  # width, height of the downscaled track canvas sent to Python
LANE_CAPTURE_X = (0.24, 1.0)  # canvas-width fractions covered by the capture
PLAYER_ZONE_X = (0.25, 0.355)  # canvas-width fractions where the player's car sits
# Canvas-width fractions that split the road ahead into near / mid / far zones.
# Not yet calibrated against scroll speed; adjust once real race captures are available.
LOOKAHEAD_EDGES = (0.36, 0.50, 0.70, 1.0)
# Floating text drawn over the player's car ("3 HITS LEFT", "+3% x2", "AIRBORNE") reaches this far ahead
# (canvas-width fraction). Obstacles are only searched beyond it; anything nearer is too close to act on.
TEXT_CLEAR_X = 0.385
DIVIDER_SAMPLE_STRIDE = 4  # background columns skipped when searching for white lane dividers
DIVIDER_WHITE_MIN = 215  # R, G and B must all reach this value to count as divider paint
DIVIDER_ROW_FRACTION = 0.30  # share of sampled pixels in a row that must be white
# Fallback divider rows (fractions of canvas height) measured on the idle scene in the 1440x900 viewport.
LANE_FALLBACK_DIVIDERS = (0.636, 0.803)

# Larger view (evaluate.py --larger-view): the window is maximised and the game's "Larger view" pill is pressed, so
# the race fills a 2534x1032 canvas on a 2560x1440 screen instead of 1374x396 and shows about 50% more road ahead.
# The road is drawn 1.25x bigger (cars 140 px long, not 112), so the capture is remapped to keep the player's car in
# the same capture columns and the same road per column (5.1 canvas px a column, not 4.08): every distance tuned in
# capture columns holds, and the extra road lands in extra columns on the right. The near and mid look-ahead zones
# keep their columns and the far zone runs on to the canvas edge. Rows also keep the cars' size (5.16 px a row), but
# lanes are 1.9x taller (125 px, not 66).
LARGER_VIEW_SELECTOR = "#fc-expand"
LARGER_VIEW_ACTIVE_LABEL = "Compact view"  # the pill's label once the larger view is on
LARGER_VIEW_TIMEOUT_S = 5.0
LARGER_VIEW_SCREEN = {"width": 2560, "height": 1440}  # recording size for --record-video
_COMPACT_VIEW = {
    "VIEWPORT": VIEWPORT,
    "LANE_CAPTURE_SIZE": LANE_CAPTURE_SIZE,
    "LANE_CAPTURE_X": LANE_CAPTURE_X,
    "PLAYER_ZONE_X": PLAYER_ZONE_X,
    "LOOKAHEAD_EDGES": LOOKAHEAD_EDGES,
    "TEXT_CLEAR_X": TEXT_CLEAR_X,
    "LANE_FALLBACK_DIVIDERS": LANE_FALLBACK_DIVIDERS,
    "DIVIDER_SAMPLE_STRIDE": DIVIDER_SAMPLE_STRIDE,
}


def _larger_view_geometry() -> dict:
    compact_width, larger_width = 1374.0, 2534.0
    compact_car_x, larger_car_x, scale = 361.0, 494.0, 1.25  # rear of the player's car, canvas px

    def to_larger(fraction: float) -> float:
        return (larger_car_x + (fraction * compact_width - compact_car_x) * scale) / larger_width

    start = to_larger(LANE_CAPTURE_X[0])
    column_px = compact_width * (LANE_CAPTURE_X[1] - LANE_CAPTURE_X[0]) / LANE_CAPTURE_SIZE[0] * scale
    width = round(larger_width * (1.0 - start) / column_px)
    height = round(1032 / (396 / LANE_CAPTURE_SIZE[1] * scale))
    return {
        # None: Playwright uses the maximised window's own size (no fixed viewport).
        "VIEWPORT": None,
        "LANE_CAPTURE_SIZE": (width, height),
        "LANE_CAPTURE_X": (start, 1.0),
        "PLAYER_ZONE_X": tuple(to_larger(x) for x in PLAYER_ZONE_X),
        "LOOKAHEAD_EDGES": tuple(to_larger(x) for x in LOOKAHEAD_EDGES[:-1]) + (1.0,),
        "TEXT_CLEAR_X": to_larger(TEXT_CLEAR_X),
        # Dividers of the idle scene in larger view, at 680 and 805 of 1032 px.
        "LANE_FALLBACK_DIVIDERS": (0.659, 0.780),
        # The background is 6x compact's pixels: sample every 20th column so the divider scan reads no more than
        # compact's (it runs on the game's own thread every step, and at every 4th column the larger view lagged badly).
        "DIVIDER_SAMPLE_STRIDE": 20,
    }


def use_view(larger: bool) -> None:
    """Switch the browser and capture geometry between the compact view (default) and the larger view."""
    global WARNING_TEXT_MAX_COL
    globals().update(_larger_view_geometry() if larger else _COMPACT_VIEW)
    WARNING_TEXT_MAX_COL = _warning_text_max_col()

# Rewards (signed values are added to the step reward)
REWARD_WEIGHTS = {
    "step": 0.0,
    "progress_per_km": 0.1,
    "charge_gain_per_pct": 0.05,
    "hit": -2.0,
    "action": -0.02,
    "game_over": -10.0,
    "finish": 100.0,
    "finish_reference_time_s": 150.0,
    "finish_time_per_s": 2.0,
}

# Strategy shaping distilled from the reviewed gameplay videos (see README, "Driving strategy").
# Charge economy separated the best run from the poorer one, so strips and chains carry the most weight.
STRATEGY_SHAPING_ENABLED = True
STRATEGY_WEIGHTS = {
    "chain_gain": 0.4,  # per strip pickup (chain increment)
    "drafting_step": 0.02,  # per step spent in a trail while the lane is clear
    "jump": -0.08,  # extra cost of any jump: prefer lane changes
    "jump_unneeded": -0.12,  # extra cost of a jump with no obstacle ahead in the lane
    "reversal": -0.06,  # lane change straight back against the previous one (lane discipline)
    "blocked_lane_change": -0.15,  # lane change into a lane with an obstacle in its near zone
    "obstacle_ahead": -0.03,  # per step with an obstacle in the near zone of the current lane
    "evasion": 0.1,  # left a blocked lane for a clear one
    "strip_exit": -0.15,  # lane change or jump while on a strip: ride it to its end
    "trail_exit_early": -0.1,  # left a trail before the car ahead came close, and not for a strip
}
REVERSAL_WINDOW_S = 2.0

# Scroll speed of the road in lane-capture pixels per second. Measured online from obstacle motion; this
# value is only used until the first measurement. The first telemetry run measured a median of about 140.
DEFAULT_SCROLL_PX_S = 140.0

# Test runs that must not reach the game's own end-of-run result: the browser is closed first.
STOP_BEFORE_END_CHARGE_PCT = 3.0  # close at or below this charge
# Close this far before the finish. The HUD covers about 55-60 km per second on the last stretch, so a
# narrower margin could let the car cross the line while the browser is still closing.
STOP_BEFORE_END_ROUTE_MARGIN_KM = 60.0
# A run is also closed as soon as the HUD shows that the next hit ends it (no spare hits left).

# Hard stop: a run still going when its HUD timer reaches this many seconds is cut off, the browser closed before the
# game can finish or end it, so no result slower than this is ever registered. 0 turns the stop off.
HARD_STOP_RUN_TIME_S = 134.0
# Within this long of the stop the pauses between keys and looks read the timer every HARD_STOP_POLL_S instead of
# sleeping, so the browser closes within a few milliseconds of the limit rather than up to a step (about 0.13 s) after.
HARD_STOP_WATCH_S = 0.6
HARD_STOP_POLL_S = 0.008

# Stop before a standstill (evaluate.py --stop-before-standstill-s): a run whose charge is gone coasts to a stop, and
# the game shows its result as the HUD speed reaches 0. The speed falls at a steady rate within a coast (14-79 km/h per
# second over 41 such runs), so the time left is the speed over the rate it fell at over the last STANDSTILL_WINDOW_S.
STANDSTILL_WINDOW_S = 0.5
STANDSTILL_MIN_SPAN_S = 0.2  # readings at least this far apart are needed to measure the rate
STANDSTILL_MIN_DECEL_KMH_S = 5.0  # a slower fall is not taken for a coast to a stop
# Once the stop is due within this long, the pauses read the HUD every HARD_STOP_POLL_S instead of sleeping.
STANDSTILL_WATCH_S = 0.4

# Manual vault (evaluate.py --manual-vault): a player sends a vault's lane keys in the air by hand, which the lane
# tracker never sees, so where the car landed is read off the camera: MANUAL_VAULT_CONFIRM_FRAMES looks in a row (one
# look is a step, about 0.1 s) settle the lane from MANUAL_VAULT_SETTLE_S after the landing, worked out from the speed,
# until MANUAL_VAULT_LANDING_WINDOW_S after it, instead of the five looks needed otherwise. Looks from
# MANUAL_VAULT_LOOKBACK_S before the landing count toward them too, with one look more, so the landing lane is read at
# the first look on the ground: in batch20_cone2, 7 of 19 runs ended with the car hit after a hand vault, the advisor
# dodging from the lane the jump left.
MANUAL_VAULT_CONFIRM_FRAMES = 2
MANUAL_VAULT_SETTLE_S = 0.05
MANUAL_VAULT_LANDING_WINDOW_S = 0.6
MANUAL_VAULT_LOOKBACK_S = 0.3

# Floating labels over the player's car are drawn on the track canvas, so they are in the lane capture, in the columns
# left of TEXT_CLEAR_X. A strip not run through whole shows amber text there ("+2% - clipped it", "MISSED STRIP /
# CHAIN LOST", "AIRBORNE / CHAIN LOST"), a hit amber "N HITS LEFT" over "CONTACT", a pickup or a vault green text.
# Amber text is looked for as lines of pixels in the label's colour (the downscale blends its fill with the dark
# outline, giving about 110-160, 95-135, 70): thin (a few rows), wide and dense, unlike cones, crates and cream cars.
def _warning_text_max_col() -> int:
    return round((TEXT_CLEAR_X - LANE_CAPTURE_X[0]) / (LANE_CAPTURE_X[1] - LANE_CAPTURE_X[0]) * LANE_CAPTURE_SIZE[0])


WARNING_TEXT_MAX_COL = _warning_text_max_col()
WARNING_TEXT_ALPHA_MIN = 60
WARNING_TEXT_RED = (90, 215)  # cream rival cars are brighter
WARNING_TEXT_BLUE_MAX = 125
WARNING_TEXT_RED_OVER_BLUE_MIN = 28
WARNING_TEXT_GREEN_OVER_BLUE_MIN = 16
WARNING_TEXT_GREEN_PERCENT_OF_RED_MIN = 66
WARNING_TEXT_GREEN_OVER_RED_MAX = 6
WARNING_TEXT_ROW_PIXELS = 10  # amber pixels a row needs to belong to a line of text
WARNING_TEXT_LINE_ROWS = (3, 8)
WARNING_TEXT_COLUMN_GAP_MAX = 5
WARNING_TEXT_DENSITY_MIN = 0.30
# Lines of a hit label are 22-30 columns wide (of the 256), a clipped-strip label's 30-32 and a missed-strip label's
# 44 or more, so narrower lines are left to the hit check on the HUD.
WARNING_TEXT_WIDTH_MIN = 28
# A hit label stays up for up to about 36 steps; amber text this soon after a hit is not taken for a strip warning.
HIT_LABEL_QUIET_STEPS = 40

# Training and logging
MODEL_DIR = Path("models")
LOG_DIR = Path("logs")
TELEMETRY_DIR = LOG_DIR / "telemetry"
DEFAULT_ALGORITHM = "ppo"
TOTAL_TIMESTEPS = 200_000
CHECKPOINT_FREQ = 10_000
ALGORITHM_KWARGS = {
    "ppo": {"n_steps": 512, "batch_size": 64, "learning_rate": 2.5e-4, "ent_coef": 0.01},
    "dqn": {
        "buffer_size": 10_000,
        "learning_starts": 1_000,
        "exploration_fraction": 0.2,
        "exploration_final_eps": 0.05,
        "target_update_interval": 1_000,
    },
}
