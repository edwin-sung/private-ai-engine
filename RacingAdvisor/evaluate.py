"""Watch a trained model or the rule-based strategy advisor drive enabled prototype runs and log the results."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from playwright.sync_api import Error as PlaywrightError

import config
from browser_env import LIVE_RUN_NOTICE, BrowserRacingEnv, BrowserSessionError
from strategy import JUMP, AdvisorParams, DrivingMetrics, StrategyAdvisor, adapt_advisor_params, bound_advisor_params
from telemetry import RunRecorder

ALGORITHMS = ("ppo", "dqn")
# A batch restarts the game after an environment error, but gives up after this many in a row.
MAX_CONSECUTIVE_ERRORS = 5
# Vault and double-car options, refused now autoplay plays strips and trails only (the code stays, switched off).
AUTOPLAY_DISABLED_OPTIONS = (
    ("--strip-vault", "strip_vault"),
    ("--side-vault-s", "side_vault_s"),
    ("--opening-vault-s", "opening_vault_s"),
    ("--single-strip-vault", "single_strip_vault"),
    ("--quick-strip-keys", "quick_strip_keys"),
    ("--unattended-vault", "unattended_vault"),
    ("--auto-double-trail", "auto_double_trail"),
    ("--auto-trail-jump-lead-s", "auto_trail_jump_lead_s"),
    ("--vault-key-gap-ms", "vault_key_gap_ms"),
    ("--vault-land-far", "vault_land_far"),
    ("--vault-strip-margin-s", "vault_strip_margin_s"),
    ("--air-trail", "air_trail"),
    ("--trail-jump-exit", "trail_jump_exit"),
)
LOG_FIELDS = ("timestamp", "automated", "model", "run", "outcome", "distance_km", "run_time_s", "reward")
# Second-leg autoplay vaults (--leg2-vault) start about Calais: the ferry resets charge at about 1,239 km.
LEG2_VAULT_FROM_KM = 1240.0
# Jump-to-arrow gaps tried run by run with --learn-leg2-vault; 0 sends no vault, as the control.
LEG2_VAULT_ARMS_MS = (0, 50, 80, 110)
# A run's charge at this HUD time scores its arm: both strip spawn paths have collected the same 11 second-leg
# strips by then (pickups at 89.3-121.9 s or 90.2-123.4 s in 210 clean runs of 2-8 Dec 2026).
LEG2_VAULT_REWARD_TIME_S = 124.5
LEG2_VAULT_MIN_TRIES = 3
LEG2_VAULT_EXPLORATION = 2.0
LEG2_VAULT_LOG = config.LOG_DIR / "leg2-vault-learning.csv"
VIDEO_DIR = config.LOG_DIR / "videos"
# --fuzzy-leg2-vault samples each run's vault window from these ranges (ms): the jump-to-arrow gap (arm_ms), how
# late the rival may arrive beside the car, how early it may enter relative to the jump (negative values allow a
# rival already beside the player), how long before landing it must have passed, and how soon after landing a strip
# in sight may arrive. After LEG2_FUZZY_WARMUP runs that vaulted,
# LEG2_FUZZY_EXPLOIT of the runs sample near one of the LEG2_FUZZY_ELITE best of those (sigma LEG2_FUZZY_SIGMA of
# each range); the rest stay uniform.
LEG2_FUZZY_RANGES_MS = {
    "arm_ms": (30, 140),
    "enter_slack_ms": (0, 300),
    "min_lead_ms": (-50, 100),
    "land_clear_ms": (0, 80),
    "strip_clear_ms": (0, 500),
}
LEG2_FUZZY_WARMUP = 20
LEG2_FUZZY_ELITE = 5
LEG2_FUZZY_EXPLOIT = 0.7
LEG2_FUZZY_SIGMA = 0.15
LEG2_VAULT_FIELDS = (
    "timestamp", "run", "arm_ms", "outcome", "distance_km", "run_time_s", "reached_leg2", "charge_at_124_5_s",
    "vaults", "reward", "enter_slack_ms", "land_clear_ms", "strip_clear_ms", "vault_checks", "min_lead_ms",
)
# --feed-loop samples each run's jump and lane-change timing (ms, low to high; the defaults sit inside), whether it
# makes second-leg vaults (on from "vault" 50 up) and their window (LEG2_FUZZY_RANGES_MS), searching near the
# FEED_ELITE best scored runs FEED_EXPLOIT of the time after FEED_WARMUP runs.
FEED_RANGES_MS = {
    # No lower than min_jump_lead_ms, which it caps. Over 257 feed runs of 9-10 Dec 2026, leads of 120 ms or more
    # ended 42 of 117 runs on a missed strip or strip warning, against 20 of 140 below 120 ms.
    "strip_jump_lead_ms": (70, 115),
    # Measured physics stays within 10 ms of its default: over 141 feed runs of 9-10 Dec 2026, runs far (>25 ms)
    # from the default land_clear, jump_rise and leave_lane reached a median 902, 1050 and 624 km against 1202,
    # 1198 and 1043 km near it.
    "min_jump_lead_ms": (70, 90),
    # Over 255 feed runs of 9-10 Dec 2026 (terciles), strip_clear above 105 ms ended 38% of runs on a strip failure
    # (median 515 km, 1 hard stop) against 15-20% (median 1,197 km, 17 hard stops) at or below it.
    "strip_clear_ms": (60, 105),
    "land_clear_ms": (40, 60),
    "jump_rise_ms": (90, 110),
    "strip_late_switch_ms": (0, 160),
    # A cone in the lane being entered has to clear the car within about 0.05 s of the key (8,472 lane changes, see
    # AdvisorParams.leave_lane_s); of 36 feed runs of 10 Dec 2026 that reached the ferry with enter_lane above 85 ms,
    # 27 were hit there entering a lane behind a crate (131858Z), against 25 of 54 at 40-85 ms.
    "enter_lane_ms": (60, 80),
    "leave_lane_ms": (20, 40),
    # Same runs: strip_exit_margin above 100 ms had 34% strip failures, median 449 km and no hard stop, against 18
    # hard stops at or below it.
    "strip_exit_margin_ms": (50, 100),
    "rival_exit_margin_ms": (50, 200),
    # Vaults off (the owner's order of 10 Dec 2026: obstacles, strips, then trails; vaults last, once races finish).
    "vault": (0, 49),
    # Opening vaults on the post-strip jumps up to FEED_OPENING_KM (on from 50 up).
    "opening_vault": (0, 49),
    # Trails between strips: the 5 manual runs of 10 Dec 2026 drafted 0.3-0.85 s before nearly every strip and left
    # the trail 0.50 s before it (median), autoplay 0.06-0.25 s in under half the gaps, leaving 0.62 s before it.
    "trail_min_ms": (400, 1300),
    "trail_exit_ms": (500, 1200),
    "detour_draft_ms": (100, 500),
    # Same runs: the middle tercile (385-488 ms) had 15% strip failures and a median of 1,195 km, against 24-31% and
    # 872-902 km either side.
    "strip_trail_exit_lead_ms": (380, 500),
    "early_trail_value_pct": (200, 350),
    # Same runs: reaching two lanes for a trail (50 up) reached a median 598 km with 2 hard stops; one lane (0-22)
    # 1,196 km with 9.
    "trail_reach_two": (0, 49),
    **{f"vault_{name}": bounds for name, bounds in LEG2_FUZZY_RANGES_MS.items()},
    # The manual runs sent the arrow 0.13-0.26 s after the jump (quartiles of 164 jump-then-arrow pairs; median 0.20 s
    # in the second leg), beyond the 30-140 ms that the earlier autoplay-only tuning searched.
    "vault_arm_ms": (30, 350),
    # From the ferry on, how much earlier (+) or later (-) than one front-car length behind it the car jumps out over
    # the front car of a pair it drafts (auto_trail_jump_lead_s, default -30 ms).
    "trail_jump_lead_ms": (-50, 150),
}
# Where the warm-up searches: values read off the 5 latest manual runs rather than earlier autoplay runs. Clean
# sections put the first arrow a median 0.21 s after the jump and the last lane change 0.46 s before a strip; the
# measured opening rival entered 0.03 s before the jump.
FEED_MANUAL_PRIOR = {
    "vault": 0,
    "opening_vault": 0,
    "vault_arm_ms": 210,
    "vault_min_lead_ms": -30,
    "strip_trail_exit_lead_ms": 460,
}
FEED_PARAMS = {
    "strip_jump_lead_ms": "strip_jump_lead_s",
    "min_jump_lead_ms": "min_jump_lead_s",
    "strip_clear_ms": "strip_clear_s",
    "land_clear_ms": "land_clear_s",
    "jump_rise_ms": "jump_rise_s",
    "strip_late_switch_ms": "strip_late_switch_s",
    "enter_lane_ms": "enter_lane_s",
    "leave_lane_ms": "leave_lane_s",
    "strip_exit_margin_ms": "strip_exit_margin_s",
    "rival_exit_margin_ms": "rival_exit_margin_s",
    "trail_min_ms": "trail_min_s",
    "trail_exit_ms": "trail_exit_s",
    "detour_draft_ms": "detour_draft_s",
    "strip_trail_exit_lead_ms": "strip_trail_exit_lead_s",
}
FEED_WARMUP = 30
# Opening vaults reach to here: the manual post-strip vaults were at about 1, 3 and 25-27 km.
FEED_OPENING_KM = 30.0
# Second-leg vaults go only into a rival pair's lane, the front car coming within this long after the rear car (the
# manual runs' pairs were about 1.1 s apart), then draft it and jump out over it (auto_double_trail).
FEED_PAIR_GAP_S = 1.6
FEED_ELITE = 5
FEED_EXPLOIT = 0.7
FEED_SIGMA = 0.15
# A finish scores above any distance (the route is about 1,480 km), more the sooner it is under 134 s.
FEED_FINISH_BASE = 1600.0
FEED_TARGET_S = 134.0
FEED_LOG = config.LOG_DIR / "feed-learning.csv"
FEED_FIELDS = (
    "timestamp", "run", "outcome", "distance_km", "run_time_s", "finished", "score", "vaults", *FEED_RANGES_MS,
)
METRIC_FIELDS = ("timestamp", "model", "run", "outcome", "distance_km", *DrivingMetrics().summary())
ADVISOR_METRICS = (
    "hits",
    "strip_pickups",
    "strips_passed",
    "strip_capture_pct",
    "max_chain",
    "charge_gained_pct",
    "drafting_s",
    "strip_exits",
    "trail_early_exits",
    "mission_score",
)
ADVISOR_PARAMS = (
    "strip_value",
    "strip_reach_s",
    "strip_switch_hold_s",
    "strip_late_switch_s",
    "early_trail_value",
    "trail_min_s",
    "trail_exit_s",
)
ADVISOR_FIELDS = ("timestamp", "run", "distance_km", *ADVISOR_METRICS, *ADVISOR_PARAMS)
ADAPTIVE_FIELDS = ("timestamp", "run", "distance_km", *ADVISOR_METRICS, "params_json", "next_params_json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, nargs="?", help="Saved model .zip file (not needed for --policy heuristic).")
    parser.add_argument(
        "--policy",
        choices=("model", "heuristic"),
        default="model",
        help="'heuristic' drives with the rule-based strategy advisor from strategy.py instead of a model.",
    )
    parser.add_argument(
        "--allow-live-runs",
        action="store_true",
        help="Start runs against the game prototype. Run count is capped by --runs.",
    )
    parser.add_argument("--runs", type=int, default=1, help="Number of live runs to start.")
    parser.add_argument("--algo", choices=ALGORITHMS, default=config.DEFAULT_ALGORITHM)
    parser.add_argument("--headless", action="store_true", help="Hide the browser window.")
    parser.add_argument(
        "--larger-view",
        action="store_true",
        help=(
            "Maximise the browser and press the game's Larger view, which shows about 50%% more road ahead; the lane "
            "capture is remapped to keep the car's columns and the road per column. Needs a visible browser."
        ),
    )
    parser.add_argument(
        "--manual-start",
        action="store_true",
        help="Drive the opening manually; press H after landing to hand control to the heuristic advisor.",
    )
    parser.add_argument(
        "--manual-only",
        action="store_true",
        help=(
            "Drive every run yourself: nothing is sent to the game and H never hands over (with --restart-in-page, "
            "H starts the next run). Your keys are logged with --telemetry; add --record-video to watch them later."
        ),
    )
    parser.add_argument("--stochastic", action="store_true", help="Sample actions instead of using the best action.")
    parser.add_argument(
        "--stop-before-end",
        action="store_true",
        help=(
            "Close the browser just before a run would end (no spare hits left, charge almost gone, or near the "
            "finish) so the game never shows a result for it."
        ),
    )
    parser.add_argument(
        "--stop-on-hit",
        action="store_true",
        help="Close the browser at a run's first hit and go on to the next run (logged as outcome 'hit').",
    )
    parser.add_argument(
        "--stop-at-last-hit",
        action="store_true",
        help="Cut a run off once the next hit would end it (logged as outcome 'last-hit').",
    )
    parser.add_argument(
        "--restart-in-page",
        action="store_true",
        help=(
            "Keep one browser window for the whole batch: a run cut off early is paused with the game's own "
            "\"Restart run\" button instead of closing the browser, and the next run starts from its confirm button."
        ),
    )
    parser.add_argument(
        "--stop-on-missed-strip",
        action="store_true",
        help="Close the browser as soon as a strip is missed (the strip chain resets) and go on to the next run.",
    )
    parser.add_argument(
        "--stop-on-strip-warning",
        action="store_true",
        help=(
            "Close the browser as soon as the game shows an amber strip warning over the car (\"+2%% - clipped it\", "
            "\"MISSED STRIP / CHAIN LOST\", \"AIRBORNE / CHAIN LOST\") and go on to the next run (logged as outcome "
            "'strip-warning'). The text is read from the track canvas pixels; a hit's own amber label does not count, "
            "nor does the label of a strip the advisor clips on purpose (a strip emergency jump, instead of a hit)."
        ),
    )
    parser.add_argument(
        "--hard-stop-s",
        type=float,
        default=config.HARD_STOP_RUN_TIME_S,
        help=(
            "Close the browser the moment a run's HUD timer reaches this many seconds without the run having "
            "finished or ended, so the game cannot register a slower result (logged as outcome 'hard-stop', and on "
            f"to the next run). 0 turns it off. Default {config.HARD_STOP_RUN_TIME_S:g}."
        ),
    )
    parser.add_argument(
        "--stop-before-standstill-s",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help=(
            "Close the browser this long before a run whose charge is gone would coast to a standstill, judged by "
            "how fast its HUD speed is falling, so the game never ends it (logged as outcome 'standstill-stop'), "
            "and start the next run in a fresh browser (try 0.5). 0 (the default) turns it off."
        ),
    )
    parser.add_argument(
        "--keep-open-on-finish",
        action="store_true",
        help=(
            "After a finished run, start no more runs and leave the browser open on the game's result until the "
            "window is closed by hand."
        ),
    )
    parser.add_argument(
        "--result-dwell-s",
        type=float,
        default=0.0,
        help=(
            "After a run the game ended or finished, keep the page open this many seconds so the result panel stays "
            "visible, then print its text. 0 (the default) reloads for the next run straight away."
        ),
    )
    parser.add_argument(
        "--telemetry",
        action="store_true",
        help=f"Save per-step captures, HUD readings and request paths for each run under {config.TELEMETRY_DIR}.",
    )
    parser.add_argument(
        "--record-video",
        action="store_true",
        help=(
            f"Record the browser window to a .webm under {VIDEO_DIR} (needs --telemetry) to watch in slow motion "
            "with `python slowmo.py`. The game itself runs at normal speed."
        ),
    )
    parser.add_argument("--log", type=Path, default=config.LOG_DIR / "evaluation.csv")
    parser.add_argument("--metrics-log", type=Path, default=config.LOG_DIR / "driving-metrics.csv")
    parser.add_argument(
        "--adaptive-heuristic",
        action="store_true",
        help="Adjust bounded strip/trail priorities after every heuristic run and persist them for the next batch.",
    )
    parser.add_argument(
        "--tuned-heuristic",
        action="store_true",
        help="Drive with the priorities saved by the last adaptive run, without adjusting them (for runs cut short).",
    )
    parser.add_argument(
        "--trail-late-switch-s",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "Heuristic only: when leaving a rival's trail for a strip, line the car up this long before the strip's "
            "front instead of strip_late_switch_s; negative lines it up after the front, down to -0.1. It moves the "
            "switch only where the rival car does not already set its time (see --trail-rival-margin-s)."
        ),
    )
    parser.add_argument(
        "--trail-rival-margin-s",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "Heuristic only: when leaving a rival's trail for a strip, be out of its lane this long before the rival "
            "car reaches the car, instead of rival_exit_margin_s (0.15); 0 to 0.15. The default sends the key about "
            "0.27 s before the rival arrives; the owner's finishing runs left about 0.13-0.19 s later (try 0.05)."
        ),
    )
    parser.add_argument(
        "--ground-long-px",
        type=float,
        default=None,
        metavar="PIXELS",
        help=(
            "Heuristic only: when nothing clears an obstacle at least this long (30 to 60 px), stay on the ground "
            "instead of jumping as it arrives. Rival cars are 26-29 px; the ferry boat at Calais is 37-38 px, and "
            "jumps over it came down on the crate behind it (try 34)."
        ),
    )
    parser.add_argument(
        "--vault-strip-margin-s",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "Heuristic only: vault a rival car with a strip in sight as long as none is in the way of the vault "
            "(0 to 0.5), where it otherwise needs no strip in sight, which saved runs show almost never holds. A "
            "strip is in the way if, in any lane, it is still beside the car when the jump key reaches the game or "
            "reaches the car before this many seconds after the landing (try 0.1). Replaying 40 saved runs found no "
            "extra vault at any margin: every chance had a strip in the car's own lane about to reach it."
        ),
    )
    parser.add_argument(
        "--side-vault-s",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "Heuristic only: with nothing else to do, jump without a lane key so that a rival car passing in a "
            "neighbouring lane stops overlapping the car this long after the landing (-0.05 to 0.2; try 0.06), as "
            "the owner's VAULTED +0.2%% popups came, and time cone jumps the same way where the cone still clears "
            "with 0.03 s to spare. Only with the car's own lane clear or its first cone cleared, no strip in it "
            "jumped over, and the strip being lined up for still in reach after the landing. Logged as 'side vault' "
            "events."
        ),
    )
    parser.add_argument(
        "--opening-vault-s",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "Heuristic only, with --side-vault-s: until the HUD run time passes this (0 to 30; try 14, past the "
            "owner's first two vaults), stay in the lane and jump a cone the car would otherwise dodge if the jump "
            "can be timed for a rival car passing beside it, landing clear with no strip jumped over. Logged as "
            "'opening vault' hold and 'side vault ... opening' events."
        ),
    )
    parser.add_argument(
        "--trail-join-hold-s",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "Heuristic only: join a rival's trail in a neighbouring lane as soon as this long after the last lane "
            "change (0.3 to min_hold_s, 1.5), even back the way the car came, instead of after 1.5 s and 2.0 s for a "
            "reversal (try 0.6). After a --steady-lanes fallback move to the middle, a safe trail can be joined "
            "without the optional hold."
        ),
    )
    parser.add_argument(
        "--manual-vault",
        action="store_true",
        help=(
            "Heuristic only: a player at the keyboard makes the vaults, sending the lane keys in the air by hand "
            "(into the lane of a rival car beside the car and back) during the advisor's jumps. The advisor sends no "
            "vault keys of its own (it still steers onto strips from the air), and reads where the car landed off the "
            "camera within two looks of the landing. With --side-vault-s, it also times jumps for rival cars passing "
            "beside the car where that is safe."
        ),
    )
    parser.add_argument(
        "--manual-trail-assist",
        action="store_true",
        help="Watch the player's keys: the advisor drops any plan they overlap and sends nothing until the player's jump or lane change is over, so vaults and the double-car trail can be done by hand. Requires --manual-vault and a visible heuristic run.",
    )
    parser.add_argument(
        "--quick-strip-keys",
        action="store_true",
        help="Experiment: faster first-leg trail-to-strip crossings and, after the first downhill, a post-strip vault targeting 5 ms from jump to first arrow and a random 102-112 ms between arrows. Requires --manual-trail-assist and --telemetry.",
    )
    parser.add_argument(
        "--quick-trail-crossing",
        action="store_true",
        help="Use faster first-leg trail-to-strip crossings without automatic vaulting. Requires --manual-trail-assist and --telemetry.",
    )
    parser.add_argument(
        "--single-strip-vault",
        action="store_true",
        help="Experiment: send an arrow toward a measured adjacent rival after a post-strip jump (50 ms by default), returning if the original lane is safer. From 14 s until approximately the ferry. Requires --manual-trail-assist and --telemetry.",
    )
    parser.add_argument(
        "--leg2-vault",
        action="store_true",
        help=(
            "Autoplay vaults in the second leg only: from about Calais (1,240 km, after the ferry resets charge), a "
            "jump off a strip with a rival car passing beside the car also steers over it (one arrow 50 ms after "
            "the jump, and back if the original lane is safer), never with another strip in sight. Requires "
            "--manual-trail-assist and --telemetry."
        ),
    )
    parser.add_argument(
        "--learn-leg2-vault",
        action="store_true",
        help=(
            "With --leg2-vault, pick each run's jump-to-arrow gap (no vault, 50, 80 or 110 ms) by UCB1 from "
            "logs/leg2-vault-learning.csv, scored by the charge at 124.5 s (0 for a stop in the second leg before "
            "then); every run adds a row."
        ),
    )
    parser.add_argument(
        "--fuzzy-leg2-vault",
        action="store_true",
        help=(
            "With --leg2-vault, take more risk to find the best vault window: each run samples the jump-to-arrow gap, "
            "how late the rival may arrive, how soon before landing it must have passed and how close a strip in "
            "sight may be (logs/leg2-vault-learning.csv), searching near the best vaulting runs once 20 have "
            "vaulted. Strips in sight no longer rule a vault out on their own."
        ),
    )
    parser.add_argument(
        "--feed-loop",
        action="store_true",
        help=(
            "With --leg2-vault, a feedback loop "
            "over runs: each samples its jump and lane-change timing, its trail choices (how close a rival may be to "
            "join, when to leave, how late before a strip, how much an early trail is worth, one or two lanes "
            "away), whether it vaults in the second leg and the vault window (logs/feed-learning.csv), scored by the "
            "distance where the run ended (at its first failure with the --stop-on-* options) plus half the charge "
            "then plus the charge at 124.5 s, or 1600 plus 10 per "
            "second under 134 s for a finish, then searches near the best 5 runs 70%% of the time after 30."
        ),
    )
    parser.add_argument(
        "--vault-key-gap-ms",
        type=float,
        default=None,
        metavar="MILLISECONDS",
        help="Jump-to-arrow and conditional return-arrow target for post-strip vaults; also the auto double-trail exit gap (5 to 350 ms; default 50). Requires --single-strip-vault.",
    )
    parser.add_argument(
        "--unattended-vault",
        action="store_true",
        help="Do not wait for manual double-trail entry during single-strip-vault trials; retain input tracking.",
    )
    parser.add_argument(
        "--auto-double-trail",
        action="store_true",
        help=(
            "Experiment, from about Calais (1239 km): also run the single post-strip vault there, and draft a trail up "
            "to its rival, jump and send one arrow (50 ms later by default) into a neighbour clear at the landing. Requires "
            "--unattended-vault."
        ),
    )
    parser.add_argument(
        "--auto-trail-jump-lead-s",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "With --auto-double-trail: seconds earlier than the one-front-car-length jump target; "
            "negative jumps later, closer to its rear (-0.05 to 0.3, default -0.03)."
        ),
    )
    parser.add_argument(
        "--quick-cross-gap-ms",
        type=float,
        default=None,
        metavar="MILLISECONDS",
        help="Fixed target gap for two-lane trail-to-strip keys (5 to 350 ms). By default a random 101-112 ms target is chosen per run. Requires --quick-strip-keys.",
    )
    parser.add_argument(
        "--ahead-cone-cost",
        type=float,
        default=None,
        metavar="SCORE",
        help=(
            "Heuristic only: count every cone in sight ahead in a lane against it by this much (0 to 1.5; try 0.5), "
            "so a dodge picks the lane with fewer cones down the line, a trail is joined where fewest come, and with "
            "nothing else to do the car moves to a free neighbour lane with fewer of them."
        ),
    )
    parser.add_argument(
        "--trail-reach-lanes",
        type=int,
        choices=(1, 2),
        default=None,
        help=(
            "Heuristic only: how many lane changes away a rival's trail is still drafted (default 1). At 2, the car "
            "steps into a free middle lane toward a trail in the far edge lane, and on the way to a strip drafts a "
            "trail two lane changes from it, crossing both lanes as late as still lines it up for the strip."
        ),
    )
    parser.add_argument(
        "--trail-cone-jump",
        action="store_true",
        help=(
            "Heuristic only: drafting a rival's trail with a strip coming in another lane, jump a cone in the trail at "
            "the last safe moment and stay in it, rather than leave for the strip's lane before the cone, when a late "
            "switch from the landing still lines the car up for the strip in full."
        ),
    )
    parser.add_argument(
        "--strip-jump-commit-s",
        type=float,
        default=None,
        help=(
            "Heuristic only: send a timed jump (off a strip, over a cone in a trail, after a hop or a landing) from "
            "this look when its key is due less than this many seconds after the earliest one, rather than waiting "
            "for a later look that a game hitch can make late (0-0.5; 0.3 suggested)."
        ),
    )
    parser.add_argument(
        "--early-post-strip-jump",
        action="store_true",
        help=(
            "Heuristic experiment: jump shortly after estimated full-strip clearance for a following short obstacle "
            "in the car's lane, subject to safety checks. Its adjacent-rival jump is off in strips-and-trails-only "
            "autoplay."
        ),
    )
    parser.add_argument(
        "--cornered-exit",
        action="store_true",
        help=(
            "Heuristic only: cornered behind a rival car with no free lane beside it and no strip plan leaving it a "
            "safe margin, hop into a neighbouring lane ahead of a cone there at the last look that still can and "
            "jump the cone at least sequence-gap after the lane key; a squeeze into a lane to jump what comes there "
            "does too."
        ),
    )
    parser.add_argument(
        "--vault-land-far",
        action="store_true",
        help=(
            "Heuristic only (experiment): make an air vault where either the car's own lane or the rival's lane is "
            "clear to land in, and land in whichever has its next obstacle further away, staying over the rival's "
            "lane to land in front of it where that lane is the clearer."
        ),
    )
    parser.add_argument(
        "--no-vault",
        action="store_true",
        help=(
            "Heuristic only: the advisor makes no vaults of its own (no lane keys into a rival car's lane and back "
            "during its jumps), except when explicitly enabled by --strip-vault. Jumps timed for a rival car "
            "passing beside the car (--side-vault-s) still go ahead."
        ),
    )
    parser.add_argument(
        "--strip-vault",
        action="store_true",
        help="Heuristic only (experiment): after a confirmed full strip, briefly vault a measured adjacent rival.",
    )
    parser.add_argument(
        "--air-trail",
        action="store_true",
        help=(
            "Heuristic only (experiment): in the air with no strip in reach, steer into a neighbouring lane onto a rival "
            "car's trail if that drafts at least 0.3 s and a neighbouring lane lets the car hop out before the rival, "
            "jumping a cone there that can air vault it (with --cornered-exit)."
        ),
    )
    parser.add_argument(
        "--trail-jump-exit",
        action="store_true",
        help="Heuristic only: jump from a joined air trail and exit into a clear adjacent lane before the rival.",
    )
    parser.add_argument(
        "--trail-stay-jump",
        action="store_true",
        help=(
            "Heuristic only: drafting a rival's trail with a cone or debris coming next in it and no strip to line up "
            "for, stay in the trail and jump it rather than leave before it, landing in the trail, or leaving it in "
            "the air before a rival car close behind the cone, into a neighbouring lane that is clear."
        ),
    )
    parser.add_argument(
        "--steady-lanes",
        action="store_true",
        help=(
            "Heuristic only: prefer safe jumps in the current lane to early obstacle dodges, suppress moves for "
            "cone counts or unseen predicted strips alone, and when no visible strip or trail plan takes priority, "
            "move one safe lane toward the middle. After that move, a safe trail can be joined at the next key "
            "opportunity; other trail joins use normal holds unless --quick-trail-crossing is enabled."
        ),
    )
    parser.add_argument(
        "--mute",
        action="store_true",
        help="Start the browser with its audio muted (Chromium --mute-audio); no key is sent to the game.",
    )
    parser.add_argument(
        "--page-diagnostics",
        action="store_true",
        help=(
            "Save browser timing entries (long tasks, resource timings without query strings, frame gaps over "
            "100 ms) with the telemetry, to see what the page was doing during the stalls near 59.5 and 119.5 s. "
            "Needs --telemetry. It reads no game state and sends nothing."
        ),
    )
    return parser.parse_args()


def append_log(path: Path, row: dict[str, object], fields: tuple[str, ...] = LOG_FIELDS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            header = tuple(reader.fieldnames or ())
            old_rows = list(reader) if header != fields else None
        if old_rows is not None:
            # The columns changed: rewrite the log under the new header, leaving new columns blank in old rows.
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fields, restval="", extrasaction="ignore")
                writer.writeheader()
                writer.writerows(old_rows)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def result_panel_text(env: BrowserRacingEnv) -> str | None:
    """The result panel's text as the page shows it now, or None when the page cannot be read."""
    try:
        return env.observe()[0].result_text
    except (PlaywrightError, RuntimeError):
        return None


def leg2_vault_reward(reached_leg2: bool, charge_pct: float | None) -> float | None:
    """A run's score for the leg-2 vault learner: its charge at LEG2_VAULT_REWARD_TIME_S, 0 if it stopped in the
    second leg before then, or None (no evidence either way) if it never reached the second leg."""
    if not reached_leg2:
        return None
    return 0.0 if charge_pct is None else float(charge_pct)


def load_leg2_vault_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def choose_leg2_vault_arm(rows: list[dict[str, str]]) -> int:
    """UCB1 over LEG2_VAULT_ARMS_MS from the scored rows of the leg-2 vault log, after trying each arm
    LEG2_VAULT_MIN_TRIES times (the least tried first, in order)."""
    rewards: dict[int, list[float]] = {arm: [] for arm in LEG2_VAULT_ARMS_MS}
    for row in rows:
        try:
            arm, reward = int(float(row.get("arm_ms") or "")), float(row.get("reward") or "")
        except ValueError:
            continue
        if arm in rewards:
            rewards[arm].append(reward)
    fewest = min(len(scores) for scores in rewards.values())
    if fewest < LEG2_VAULT_MIN_TRIES:
        return next(arm for arm in LEG2_VAULT_ARMS_MS if len(rewards[arm]) == fewest)
    total = sum(len(scores) for scores in rewards.values())
    return max(
        LEG2_VAULT_ARMS_MS,
        key=lambda arm: sum(rewards[arm]) / len(rewards[arm])
        + LEG2_VAULT_EXPLORATION * math.sqrt(math.log(total) / len(rewards[arm])),
    )


def choose_leg2_vault_fuzzy(rows: list[dict[str, str]], rng: random.Random) -> dict[str, int]:
    """A vault window (LEG2_FUZZY_RANGES_MS) for the next run: uniform until LEG2_FUZZY_WARMUP scored runs have
    vaulted, then near one of the best of those LEG2_FUZZY_EXPLOIT of the time."""
    scored: list[tuple[float, dict[str, float]]] = []
    for row in rows:
        try:
            point = {name: float(row.get(name) or "") for name in LEG2_FUZZY_RANGES_MS}
            reward, vaults = float(row.get("reward") or ""), int(float(row.get("vaults") or ""))
        except ValueError:
            continue
        if vaults > 0:
            scored.append((reward, point))
    if len(scored) < LEG2_FUZZY_WARMUP or rng.random() >= LEG2_FUZZY_EXPLOIT:
        return {name: round(rng.uniform(low, high)) for name, (low, high) in LEG2_FUZZY_RANGES_MS.items()}
    elite = sorted(scored, key=lambda item: item[0], reverse=True)[:LEG2_FUZZY_ELITE]
    centre = rng.choice(elite)[1]
    return {
        name: round(min(high, max(low, rng.gauss(centre[name], LEG2_FUZZY_SIGMA * (high - low)))))
        for name, (low, high) in LEG2_FUZZY_RANGES_MS.items()
    }


def feed_score(
    distance_km: float | None,
    run_time_s: float | None,
    finished: bool,
    charge_pct: float | None = None,
    late_charge_pct: float | None = None,
) -> float:
    """A --feed-loop run's score: how far it got (to its first failure when the loop stops on failures) plus half
    its charge then (the charge trails bank breaks ties between runs stopped in the same place) plus its charge at
    LEG2_VAULT_REWARD_TIME_S where it lasted that long (runs that do all stop within a few km of the line, and it is
    that charge that keeps the car at speed to the finish), or for a finish FEED_FINISH_BASE plus 10 per second
    under FEED_TARGET_S."""
    if finished and run_time_s is not None:
        return FEED_FINISH_BASE + (FEED_TARGET_S - run_time_s) * 10.0
    return float(distance_km or 0.0) + 0.5 * float(charge_pct or 0.0) + float(late_charge_pct or 0.0)


def choose_feed_point(rows: list[dict[str, str]], rng: random.Random) -> dict[str, int]:
    """Timing for the next --feed-loop run (FEED_RANGES_MS). Until FEED_WARMUP scored runs, FEED_EXPLOIT of them
    sample near the manual runs (FEED_MANUAL_PRIOR; the rest of the point uniform); after that, near one of the
    FEED_ELITE best of this log. Other runs are uniform. min_jump_lead_ms never exceeds strip_jump_lead_ms."""
    scored: list[tuple[float, dict[str, float]]] = []
    for row in rows:
        try:
            point = {name: float(row.get(name) or "") for name in FEED_RANGES_MS}
            scored.append((float(row.get("score") or ""), point))
        except ValueError:
            continue
    uniform = {name: rng.uniform(low, high) for name, (low, high) in FEED_RANGES_MS.items()}
    if rng.random() >= FEED_EXPLOIT:
        centre = None
    elif len(scored) < FEED_WARMUP:
        centre = {**uniform, **FEED_MANUAL_PRIOR}
    else:
        centre = rng.choice(sorted(scored, key=lambda item: item[0], reverse=True)[:FEED_ELITE])[1]
    if centre is None:
        point = {name: round(value) for name, value in uniform.items()}
    else:
        point = {
            name: round(min(high, max(low, rng.gauss(centre[name], FEED_SIGMA * (high - low)))))
            if len(scored) >= FEED_WARMUP or name in FEED_MANUAL_PRIOR else round(uniform[name])
            for name, (low, high) in FEED_RANGES_MS.items()
        }
    point["min_jump_lead_ms"] = min(point["min_jump_lead_ms"], point["strip_jump_lead_ms"])
    return point


def with_feed_point(params: AdvisorParams, point: dict[str, int]) -> AdvisorParams:
    """`params` with a --feed-loop point's timing and trail choices, and its opening and second-leg vaults each on
    or off (sharing the point's vault window)."""
    timing = {field: point[name] / 1000.0 for name, field in FEED_PARAMS.items()}
    timing["early_trail_value"] = point["early_trail_value_pct"] / 100.0
    timing["trail_reach_lanes"] = 2 if point["trail_reach_two"] >= 50 else 1
    from_km = LEG2_VAULT_FROM_KM if point["vault"] >= 50 else None
    opening_km = FEED_OPENING_KM if point["opening_vault"] >= 50 else None
    if from_km is None and opening_km is None:
        return replace(
            params, **timing, strip_vault_from_km=None, strip_vault_opening_km=None, auto_double_trail=False,
            strip_vault_pair_gap_s=None,
        )
    return replace(
        params,
        **timing,
        strip_vault_from_km=from_km,
        strip_vault_opening_km=opening_km,
        auto_double_trail=from_km is not None,
        auto_trail_from_km=LEG2_VAULT_FROM_KM,
        auto_trail_jump_lead_s=point["trail_jump_lead_ms"] / 1000.0,
        strip_vault_pair_gap_s=FEED_PAIR_GAP_S if from_km is not None else None,
        auto_vault_gap_s=point["vault_arm_ms"] / 1000.0,
        strip_vault_enter_slack_s=point["vault_enter_slack_ms"] / 1000.0,
        strip_vault_min_lead_s=point["vault_min_lead_ms"] / 1000.0,
        strip_vault_land_clear_s=point["vault_land_clear_ms"] / 1000.0,
        strip_vault_strip_clear_s=point["vault_strip_clear_ms"] / 1000.0,
    )


def load_advisor_params(path: Path, adaptive: bool) -> AdvisorParams:
    """The defaults, with the tuned values (ADVISOR_PARAMS) of the last adaptive run restored within bounds."""
    defaults = AdvisorParams()
    if not adaptive or not path.exists():
        return defaults
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    last = rows[-1].get("next_params_json", "") if rows else ""
    if not last:
        return defaults
    values = json.loads(last)
    # Strip timings tuned before the strip planner (saved along with strip_jump_point) meant something else.
    stale = ("strip_switch_hold_s", "strip_late_switch_s") if "strip_jump_point" in values else ()
    tuned = {name: values[name] for name in ADVISOR_PARAMS if name in values and name not in stale}
    # Saved tuning from before the strips-first objective must not undercut its priorities.
    for name in ("strip_value", "strip_reach_s", "early_trail_value"):
        tuned[name] = max(tuned.get(name, getattr(defaults, name)), getattr(defaults, name))
    for name in ("trail_min_s", "trail_exit_s"):
        tuned[name] = min(tuned.get(name, getattr(defaults, name)), getattr(defaults, name))
    return bound_advisor_params(replace(defaults, **tuned))


def with_trail_timing(
    params: AdvisorParams, trail_late_switch_s: float | None, trail_rival_margin_s: float | None = None
) -> AdvisorParams:
    """`params` with the timing of the switch out of a rival's trail set where given, within bounds."""
    if trail_late_switch_s is None and trail_rival_margin_s is None:
        return params
    updates = {}
    if trail_late_switch_s is not None:
        updates["trail_late_switch_s"] = trail_late_switch_s
    if trail_rival_margin_s is not None:
        updates["trail_rival_margin_s"] = trail_rival_margin_s
    return bound_advisor_params(replace(params, **updates))


def with_jump_timing(params: AdvisorParams, ground_long_px: float | None) -> AdvisorParams:
    """`params` with the last-resort jump changed where given, within bounds."""
    if ground_long_px is None:
        return params
    return bound_advisor_params(replace(params, ground_long_px=ground_long_px))


def with_vault_strips(params: AdvisorParams, vault_strip_margin_s: float | None) -> AdvisorParams:
    """`params` with the strip rule for vaulting changed where given, within bounds."""
    if vault_strip_margin_s is None:
        return params
    return bound_advisor_params(replace(params, vault_strip_margin_s=vault_strip_margin_s))


def with_side_options(
    params: AdvisorParams,
    side_vault_s: float | None,
    trail_join_hold_s: float | None,
    manual_vault: bool = False,
    opening_vault_s: float | None = None,
) -> AdvisorParams:
    """`params` with side vaults, the trail-join hold, manual vaults and opening vaults set where given, within
    bounds."""
    updates: dict[str, object] = {}
    if side_vault_s is not None:
        updates["side_vault_s"] = side_vault_s
    if trail_join_hold_s is not None:
        updates["trail_join_hold_s"] = trail_join_hold_s
    if manual_vault:
        updates["manual_vault"] = True
    if opening_vault_s is not None:
        updates["opening_vault_s"] = opening_vault_s
    return bound_advisor_params(replace(params, **updates)) if updates else params


def with_lane_options(
    params: AdvisorParams, ahead_cone_cost: float | None, trail_reach_lanes: int | None, trail_cone_jump: bool = False
) -> AdvisorParams:
    """`params` with the cost of cones ahead, the reach of trail drafting and cone jumps in a trail set where given,
    within bounds."""
    updates: dict[str, object] = {}
    if ahead_cone_cost is not None:
        updates["ahead_cone_cost"] = ahead_cone_cost
    if trail_reach_lanes is not None:
        updates["trail_reach_lanes"] = trail_reach_lanes
    if trail_cone_jump:
        updates["trail_cone_jump"] = True
    return bound_advisor_params(replace(params, **updates)) if updates else params


def with_quick_cross_gap(params: AdvisorParams, requested_ms: float | None) -> AdvisorParams:
    gap_ms = random.randint(101, 112) if requested_ms is None else requested_ms
    return replace(params, quick_cross_gap_s=gap_ms / 1000.0)


def with_quick_vault_gap(params: AdvisorParams) -> AdvisorParams:
    return replace(params, quick_vault_gap_s=random.randint(102, 112) / 1000.0)


def with_escape_options(
    params: AdvisorParams, strip_jump_commit_s: float | None, cornered_exit: bool = False, trail_stay_jump: bool = False
) -> AdvisorParams:
    """`params` with committed timed jumps, the cornered exit and trail stay jumps set where given, within bounds."""
    updates: dict[str, object] = {}
    if strip_jump_commit_s is not None:
        updates["strip_jump_commit_s"] = strip_jump_commit_s
    if cornered_exit:
        updates["cornered_exit"] = True
    if trail_stay_jump:
        updates["trail_stay_jump"] = True
    return bound_advisor_params(replace(params, **updates)) if updates else params


def main() -> int:
    args = parse_args()
    if not args.allow_live_runs:
        print(f"No runs started. {LIVE_RUN_NOTICE} Pass --allow-live-runs to enable them.", file=sys.stderr)
        return 2
    if args.runs < 1:
        print("--runs must be at least 1.", file=sys.stderr)
        return 2
    if args.manual_only:
        if args.policy != "heuristic":
            print("--manual-only needs --policy heuristic (the advisor is never asked for keys).", file=sys.stderr)
            return 2
        # Reuses the manual opening (no keys sent) and the manual-vault key logging, without the handover.
        args.manual_start = True
        args.manual_vault = True
    if args.manual_start and (args.policy != "heuristic" or args.headless):
        print("--manual-start needs a visible browser and --policy heuristic.", file=sys.stderr)
        return 2
    disabled = [flag for flag, dest in AUTOPLAY_DISABLED_OPTIONS if getattr(args, dest) not in (None, False)]
    if disabled:
        print(
            f"{', '.join(disabled)}: vaulting and the double-car trail are disabled in autoplay, which plays strips "
            "and trails only; vault by hand with --manual-vault.",
            file=sys.stderr,
        )
        return 2
    if args.unattended_vault and not args.single_strip_vault:
        print("--unattended-vault requires --single-strip-vault.", file=sys.stderr)
        return 2
    if args.vault_key_gap_ms is not None and (
        not args.single_strip_vault or not 5 <= args.vault_key_gap_ms <= config.ACTION_COOLDOWN_MS
    ):
        print("--vault-key-gap-ms requires --single-strip-vault and a value between 5 and 350.", file=sys.stderr)
        return 2
    if args.auto_double_trail and not args.unattended_vault:
        print("--auto-double-trail requires --unattended-vault.", file=sys.stderr)
        return 2
    if args.auto_trail_jump_lead_s is not None and (
        not args.auto_double_trail or not -0.05 <= args.auto_trail_jump_lead_s <= 0.3
    ):
        print(
            "--auto-trail-jump-lead-s requires --auto-double-trail and a value from -0.05 to 0.3.", file=sys.stderr
        )
        return 2
    if args.manual_trail_assist and (args.policy != "heuristic" or args.headless or not args.manual_vault):
        print("--manual-trail-assist requires --manual-vault, --policy heuristic and a visible browser.", file=sys.stderr)
        return 2
    if args.leg2_vault and (args.policy != "heuristic" or not args.manual_trail_assist or not args.telemetry):
        print("--leg2-vault requires --manual-trail-assist and --telemetry (and --policy heuristic).", file=sys.stderr)
        return 2
    if args.learn_leg2_vault and not args.leg2_vault:
        print("--learn-leg2-vault requires --leg2-vault.", file=sys.stderr)
        return 2
    if args.fuzzy_leg2_vault and (not args.leg2_vault or args.learn_leg2_vault):
        print("--fuzzy-leg2-vault requires --leg2-vault and cannot be combined with --learn-leg2-vault.", file=sys.stderr)
        return 2
    if args.feed_loop and (not args.leg2_vault or args.learn_leg2_vault or args.fuzzy_leg2_vault):
        print(
            "--feed-loop requires --leg2-vault and cannot be combined with --learn-leg2-vault or --fuzzy-leg2-vault.",
            file=sys.stderr,
        )
        return 2
    if args.record_video and (not args.telemetry or args.headless):
        print("--record-video requires --telemetry and a visible browser.", file=sys.stderr)
        return 2
    if args.larger_view and args.headless:
        print("--larger-view needs a visible browser (it maximises the window).", file=sys.stderr)
        return 2
    if (args.quick_strip_keys or args.quick_trail_crossing or args.single_strip_vault) and (
        not args.manual_trail_assist or not args.telemetry
    ):
        option = next(
            name for enabled, name in (
                (args.quick_strip_keys, "--quick-strip-keys"),
                (args.quick_trail_crossing, "--quick-trail-crossing"),
                (args.single_strip_vault, "--single-strip-vault"),
            ) if enabled
        )
        print(f"{option} requires --manual-trail-assist and --telemetry.", file=sys.stderr)
        return 2
    if args.single_strip_vault and args.quick_strip_keys:
        print("--single-strip-vault cannot be combined with --quick-strip-keys.", file=sys.stderr)
        return 2
    if args.quick_cross_gap_ms is not None and (
        not (args.quick_strip_keys or args.quick_trail_crossing)
        or not 5 <= args.quick_cross_gap_ms <= config.ACTION_COOLDOWN_MS
    ):
        print("--quick-cross-gap-ms requires a quick-key experiment and a value between 5 and 350.", file=sys.stderr)
        return 2
    if args.hard_stop_s < 0:
        print("--hard-stop-s must be zero (off) or greater.", file=sys.stderr)
        return 2
    if args.stop_before_standstill_s < 0:
        print("--stop-before-standstill-s must be zero (off) or greater.", file=sys.stderr)
        return 2
    if args.policy == "model" and args.model is None:
        print("Provide a model .zip file, or use --policy heuristic.", file=sys.stderr)
        return 2
    if (args.adaptive_heuristic or args.tuned_heuristic) and args.policy != "heuristic":
        print("--adaptive-heuristic and --tuned-heuristic require --policy heuristic.", file=sys.stderr)
        return 2
    trail_flags = (args.trail_late_switch_s, args.trail_rival_margin_s)
    if any(value is not None for value in trail_flags) and args.policy != "heuristic":
        print("--trail-late-switch-s and --trail-rival-margin-s require --policy heuristic.", file=sys.stderr)
        return 2
    if args.ground_long_px is not None and args.policy != "heuristic":
        print("--ground-long-px requires --policy heuristic.", file=sys.stderr)
        return 2
    if args.vault_strip_margin_s is not None and args.policy != "heuristic":
        print("--vault-strip-margin-s requires --policy heuristic.", file=sys.stderr)
        return 2
    side_flags = (args.side_vault_s, args.trail_join_hold_s, args.manual_vault, args.opening_vault_s)
    side_set = (
        args.side_vault_s is not None
        or args.trail_join_hold_s is not None
        or args.manual_vault
        or args.opening_vault_s is not None
    )
    if side_set and args.policy != "heuristic":
        print(
            "--side-vault-s, --trail-join-hold-s, --manual-vault and --opening-vault-s require --policy heuristic.",
            file=sys.stderr,
        )
        return 2
    if args.opening_vault_s is not None and args.side_vault_s is None:
        print("--opening-vault-s needs --side-vault-s: it times its jumps the same way.", file=sys.stderr)
        return 2
    lane_flags = (args.ahead_cone_cost, args.trail_reach_lanes, args.trail_cone_jump)
    lane_set = args.ahead_cone_cost is not None or args.trail_reach_lanes is not None or args.trail_cone_jump
    if lane_set and args.policy != "heuristic":
        print(
            "--ahead-cone-cost, --trail-reach-lanes and --trail-cone-jump require --policy heuristic.", file=sys.stderr
        )
        return 2
    if args.steady_lanes and args.policy != "heuristic":
        print("--steady-lanes requires --policy heuristic.", file=sys.stderr)
        return 2
    escape_flags = (args.strip_jump_commit_s, args.cornered_exit, args.trail_stay_jump)
    escape_set = args.strip_jump_commit_s is not None or args.cornered_exit or args.trail_stay_jump
    if escape_set and args.policy != "heuristic":
        print(
            "--strip-jump-commit-s, --cornered-exit and --trail-stay-jump require --policy heuristic.", file=sys.stderr
        )
        return 2
    if args.early_post_strip_jump and args.policy != "heuristic":
        print("--early-post-strip-jump requires --policy heuristic.", file=sys.stderr)
        return 2
    if args.vault_land_far and args.policy != "heuristic":
        print("--vault-land-far requires --policy heuristic.", file=sys.stderr)
        return 2
    if args.air_trail and args.policy != "heuristic":
        print("--air-trail requires --policy heuristic.", file=sys.stderr)
        return 2
    if args.trail_jump_exit and (args.policy != "heuristic" or not args.air_trail or not args.cornered_exit):
        print("--trail-jump-exit requires --policy heuristic, --air-trail and --cornered-exit.", file=sys.stderr)
        return 2
    if args.no_vault and args.policy != "heuristic":
        print("--no-vault requires --policy heuristic.", file=sys.stderr)
        return 2
    if args.strip_vault and args.policy != "heuristic":
        print("--strip-vault requires --policy heuristic.", file=sys.stderr)
        return 2
    if args.page_diagnostics and not args.telemetry:
        print("--page-diagnostics needs --telemetry: the entries are saved with it.", file=sys.stderr)
        return 2

    model = None
    if args.policy == "model":
        from stable_baselines3 import DQN, PPO

        model = {"ppo": PPO, "dqn": DQN}[args.algo].load(args.model)
    adaptive_log = config.LOG_DIR / "advisor-learning.csv"
    params = with_trail_timing(
        load_advisor_params(adaptive_log, args.adaptive_heuristic or args.tuned_heuristic), *trail_flags
    )
    params = with_jump_timing(params, args.ground_long_px)
    if args.steady_lanes:
        params = replace(params, steady_lanes=True)
    params = with_vault_strips(params, args.vault_strip_margin_s)
    params = with_side_options(params, *side_flags)
    params = with_lane_options(params, *lane_flags)
    params = with_escape_options(params, *escape_flags)
    if args.early_post_strip_jump:
        params = replace(params, early_post_strip_jump=True)
    if args.vault_land_far:
        params = replace(params, vault_land_far=True)
    if args.air_trail:
        params = replace(params, air_trail=True)
    if args.trail_jump_exit:
        params = replace(params, trail_jump_exit=True)
    if args.no_vault:
        params = replace(params, vault=False)
    if args.strip_vault:
        params = replace(params, strip_vault=True)
    if args.manual_trail_assist and not args.unattended_vault:
        params = replace(params, manual_trail_assist=True)
    if args.quick_strip_keys:
        params = replace(params, quick_strip_keys=True)
    if args.quick_trail_crossing:
        params = replace(params, quick_trail_crossing=True)
    if args.single_strip_vault:
        params = replace(params, single_strip_vault=True)
        if args.vault_key_gap_ms is not None:
            params = replace(params, auto_vault_gap_s=args.vault_key_gap_ms / 1000.0)
    if args.auto_double_trail:
        params = replace(params, auto_double_trail=True)
        if args.auto_trail_jump_lead_s is not None:
            params = replace(params, auto_trail_jump_lead_s=args.auto_trail_jump_lead_s)
    if args.policy == "heuristic":
        # Autoplay plays strips and trails only; the player does every vault and the double-car trail.
        params = replace(
            params, strip_trail_only=True, steady_lanes=True, vault=False, air_vault=False, manual_trail_assist=False
        )
    if args.leg2_vault:
        params = replace(params, strip_vault_from_km=LEG2_VAULT_FROM_KM)
    advisor = StrategyAdvisor(params)
    policy_name = str(args.model) if model is not None else "heuristic"
    # Tells these runs apart in the logs.
    if params.trail_late_switch_s is not None:
        timing = f"{params.trail_late_switch_s:+.2f}"
        if float(timing) != params.trail_late_switch_s:
            timing = f"{params.trail_late_switch_s:+}"
        policy_name += f"+trail-late{timing}"
    if params.trail_rival_margin_s is not None:
        policy_name += f"+trail-rival{params.trail_rival_margin_s:.2f}"
    if params.ground_long_px is not None:
        policy_name += f"+ground-long{params.ground_long_px:g}"
    if params.vault_strip_margin_s is not None:
        policy_name += f"+vault-strips{params.vault_strip_margin_s:g}"
    if params.side_vault_s is not None:
        policy_name += f"+side-vault{params.side_vault_s:g}"
    if params.opening_vault_s is not None:
        policy_name += f"+opening-vault{params.opening_vault_s:g}"
    if params.trail_join_hold_s is not None:
        policy_name += f"+trail-join{params.trail_join_hold_s:g}"
    if params.manual_vault:
        policy_name += "+manual-vault"
    if params.manual_trail_assist:
        policy_name += "+manual-trail-assist"
    if params.quick_strip_keys:
        gap_label = "101-112ms" if args.quick_cross_gap_ms is None else f"{args.quick_cross_gap_ms:g}ms"
        policy_name += f"+quick-strip-keys+vault-gap102-112ms+cross-gap{gap_label}"
    elif params.quick_trail_crossing:
        gap_label = "101-112ms" if args.quick_cross_gap_ms is None else f"{args.quick_cross_gap_ms:g}ms"
        policy_name += f"+quick-trail-crossing+cross-gap{gap_label}"
    if params.single_strip_vault:
        policy_name += f"+single-strip-vault{params.auto_vault_gap_s * 1000:g}ms"
    if args.unattended_vault:
        policy_name += "+unattended-vault"
    if params.auto_double_trail:
        policy_name += f"+auto-double-trail-lead{params.auto_trail_jump_lead_s:g}"
    if args.manual_only:
        policy_name += "+manual-only"
    elif args.manual_start:
        policy_name += "+manual-start"
    if params.ahead_cone_cost is not None:
        policy_name += f"+ahead-cone{params.ahead_cone_cost:g}"
    if params.trail_reach_lanes != AdvisorParams.trail_reach_lanes:
        policy_name += f"+trail-reach{params.trail_reach_lanes}"
    if params.trail_cone_jump:
        policy_name += "+trail-cone-jump"
    if params.strip_jump_commit_s is not None:
        policy_name += f"+jump-commit{params.strip_jump_commit_s:g}"
    if params.early_post_strip_jump:
        policy_name += "+early-post-strip-jump"
    if params.cornered_exit:
        policy_name += "+cornered-exit"
    if params.trail_stay_jump:
        policy_name += "+trail-stay-jump"
    if params.steady_lanes:
        policy_name += "+steady-lanes"
    if params.vault_land_far:
        policy_name += "+vault-land-far"
    if params.air_trail:
        policy_name += "+air-trail"
    if params.trail_jump_exit:
        policy_name += "+trail-jump-exit"
    if not params.vault:
        policy_name += "+no-vault"
    if params.strip_vault:
        policy_name += "+strip-vault"
    if params.strip_trail_only:
        policy_name += "+strips-trails-only"
    if args.leg2_vault:
        policy_name += "+leg2-vault" + (
            "-learned" if args.learn_leg2_vault else "-fuzzy" if args.fuzzy_leg2_vault else ""
        )
    if args.feed_loop:
        policy_name += "+feed-loop"
    config.use_view(larger=args.larger_view)
    env = BrowserRacingEnv(
        allow_live_runs=True,
        max_live_runs=args.runs,
        headless=args.headless,
        stop_before_end=args.stop_before_end,
        stop_on_hit=args.stop_on_hit,
        stop_at_last_hit=args.stop_at_last_hit,
        stop_on_missed_strip=args.stop_on_missed_strip,
        stop_on_strip_warning=args.stop_on_strip_warning,
        recorder=RunRecorder() if args.telemetry else None,
        page_diagnostics=args.page_diagnostics,
        mute=args.mute,
        hard_stop_s=args.hard_stop_s,
        stop_before_standstill_s=args.stop_before_standstill_s,
        manual_vault=args.manual_vault,
        manual_trail_assist=args.manual_trail_assist,
        quick_strip_keys=(
            args.quick_strip_keys or args.quick_trail_crossing or args.single_strip_vault or args.leg2_vault
        ),
        manual_start=args.manual_start,
        manual_only=args.manual_only,
        restart_in_page=args.restart_in_page,
        record_video_dir=VIDEO_DIR if args.record_video else None,
        larger_view=args.larger_view,
    )
    if args.hard_stop_s:
        print(f"Hard stop: a run still going when its HUD timer reaches {args.hard_stop_s:g} s is closed unfinished.")
    if args.stop_before_standstill_s:
        print(
            f"Standstill stop: a run whose charge is gone is closed {args.stop_before_standstill_s:g} s before it "
            "would coast to a stop."
        )
    if args.policy == "heuristic":
        print(
            "Autoplay: strips and trails only. It rides every strip to its end, dodges or jumps obstacles, has no "
            "middle-lane preference, follows no trail before the first strip, then moves early into a trail's lane "
            "(even two lanes away) unless that trail is two lanes from the next strip, leaves it to be lined up 0.4 s "
            "before the next strip (two-lane moves as soon as "
            "they work), and jumps to stay in a lane only with 1 s clear after landing; with a strip in sight in "
            "another lane, jumps follow the obstacle after that strip in its lane; it leaves a lane for a strip "
            "only 0.10 s or more before the next cone there; "
            + (
                f"from {LEG2_VAULT_FROM_KM:g} km only, a post-strip jump with a rival beside it also vaults that "
                + (
                    "rival, with a vault window sampled run by run (a strip in sight is allowed if far enough)."
                    if args.fuzzy_leg2_vault else "rival, never with another strip in sight."
                )
                if args.leg2_vault else "it makes no vaults."
            ),
            flush=True,
        )
    if args.manual_vault:
        print(
            "Manual vault: do every vault and the double-car trail by hand"
            + (" (the advisor sends nothing until your jump or lane change is over). "
               if args.manual_trail_assist else ". ")
            + "Where the car lands is read off the camera."
        )
    if args.manual_only:
        print("Manual only: you drive every run; nothing is sent to the game and H never hands over.")
    elif args.manual_start:
        print("Manual opening: drive yourself; press H after your third vault and landing to hand over.")
    if args.manual_trail_assist and not args.unattended_vault:
        print(
            "Manual keys: your keys are watched; the advisor drops any plan they overlap and waits for your landing.",
            flush=True,
        )
    if args.unattended_vault:
        print("Unattended vault: manual double-trail waiting is disabled; input tracking remains active.", flush=True)
    if args.auto_double_trail:
        lead = params.auto_trail_jump_lead_s * 1000
        print(
            f"Auto double trail: from {params.auto_trail_from_km:g} km, single post-strip vaults plus trail jumps "
            f"{abs(lead):g} ms {'before' if lead >= 0 else 'after'} the one-car-length target with one arrow "
            f"{params.auto_vault_gap_s * 1000:g} ms later.", flush=True,
        )
    if args.quick_strip_keys:
        gap_label = "random 101-112 ms" if args.quick_cross_gap_ms is None else f"{args.quick_cross_gap_ms:g} ms"
        print(
            f"Quick keys: targeting 5 ms from jump to first arrow, random 102-112 ms between vault arrows, "
            f"and {gap_label} first-leg crossing gaps; automatic vaults start after the first downhill. "
            "Actual timing is recorded.", flush=True,
        )
    elif args.quick_trail_crossing:
        gap_label = "random 101-112 ms" if args.quick_cross_gap_ms is None else f"{args.quick_cross_gap_ms:g} ms"
        print(f"Quick trail crossings: targeting {gap_label} on the first leg.", flush=True)
    if args.single_strip_vault:
        print(
            f"Single post-strip vault: targeting one arrow {params.auto_vault_gap_s * 1000:g} ms after the jump, "
            f"then a safe return {params.auto_vault_gap_s * 1000:g} ms later if the original lane's next obstacle is further; "
            "from 14 s until 1239 km; "
            "manual double-trail control is unchanged. Actual timing is recorded.", flush=True,
        )
    best_time: float | None = None
    fuzzy_rng = random.Random()
    consecutive_errors = 0
    try:
        for run in range(1, args.runs + 1):
            try:
                obs, info = env.reset()
            except BrowserSessionError as exc:
                consecutive_errors += 1
                print(f"Run {run}: error, could not start: {exc}", flush=True)
                if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                    print(f"Stopping this batch after {consecutive_errors} environment errors in a row.", file=sys.stderr)
                    break
                # reset() has restarted the game (or closed the browser if it could not): try the next run.
                continue
            if args.quick_strip_keys or args.quick_trail_crossing:
                advisor.params = with_quick_cross_gap(advisor.params, args.quick_cross_gap_ms)
                gap_ms = advisor.params.quick_cross_gap_s * 1000
                if args.quick_strip_keys:
                    advisor.params = with_quick_vault_gap(advisor.params)
                    vault_ms = advisor.params.quick_vault_gap_s * 1000
                    print(f"Run {run}: crossing target {gap_ms:g} ms; vault arrow target {vault_ms:g} ms", flush=True)
                else:
                    print(f"Run {run}: crossing target {gap_ms:g} ms", flush=True)
                if env.recorder is not None:
                    env.recorder.event(f"quick crossing target {gap_ms:g} ms")
                    if args.quick_strip_keys:
                        env.recorder.event(f"quick vault arrow target {vault_ms:g} ms")
            leg2_arm = round(advisor.params.auto_vault_gap_s * 1000) if args.leg2_vault else None
            if args.learn_leg2_vault:
                leg2_arm = choose_leg2_vault_arm(load_leg2_vault_rows(LEG2_VAULT_LOG))
                advisor.params = replace(
                    advisor.params,
                    strip_vault_from_km=LEG2_VAULT_FROM_KM if leg2_arm else None,
                    auto_vault_gap_s=leg2_arm / 1000.0 if leg2_arm else AdvisorParams.auto_vault_gap_s,
                )
                label = f"arrow {leg2_arm} ms after the jump" if leg2_arm else "off (control)"
                print(f"Run {run}: leg-2 vault {label}", flush=True)
                if env.recorder is not None:
                    env.recorder.event(f"leg2 vault arm {leg2_arm} ms")
            fuzzy_point: dict[str, int] = {}
            if args.fuzzy_leg2_vault:
                fuzzy_point = choose_leg2_vault_fuzzy(load_leg2_vault_rows(LEG2_VAULT_LOG), fuzzy_rng)
                leg2_arm = fuzzy_point["arm_ms"]
                advisor.params = replace(
                    advisor.params,
                    strip_vault_from_km=LEG2_VAULT_FROM_KM,
                    auto_vault_gap_s=leg2_arm / 1000.0,
                    strip_vault_enter_slack_s=fuzzy_point["enter_slack_ms"] / 1000.0,
                    strip_vault_min_lead_s=fuzzy_point["min_lead_ms"] / 1000.0,
                    strip_vault_land_clear_s=fuzzy_point["land_clear_ms"] / 1000.0,
                    strip_vault_strip_clear_s=fuzzy_point["strip_clear_ms"] / 1000.0,
                )
                window = ", ".join(f"{name}={value}" for name, value in fuzzy_point.items())
                print(f"Run {run}: fuzzy leg-2 vault window {window}", flush=True)
                if env.recorder is not None:
                    env.recorder.event(f"leg2 fuzzy vault {window}")
            feed_point: dict[str, int] = {}
            if args.feed_loop:
                feed_point = choose_feed_point(load_leg2_vault_rows(FEED_LOG), fuzzy_rng)
                advisor.params = with_feed_point(advisor.params, feed_point)
                if feed_point["vault"] >= 50:
                    leg2_arm = feed_point["vault_arm_ms"]
                    fuzzy_point = {name: feed_point[f"vault_{name}"] for name in LEG2_FUZZY_RANGES_MS}
                else:
                    leg2_arm = 0
                point = ", ".join(f"{name}={value}" for name, value in feed_point.items())
                print(f"Run {run}: feed point {point}", flush=True)
                if env.recorder is not None:
                    env.recorder.event(f"feed point {point}")
            reached_leg2, leg2_charge, leg2_charge_seen, vaults = False, None, False, 0
            advisor.reset()
            metrics = DrivingMetrics()
            total_reward = 0.0
            done = False
            while not done:
                previous_view, previous_state = env.last_lane_view, env.hud_state
                observation_delay_s = None
                fast_actions = ()
                fast_gap_s = 0.005
                fast_jump_gap_s = None
                if args.manual_start and not env.handover_ready():
                    action, press_delay_s, key_gap_s = 0, 0.0, None
                elif (
                    args.quick_strip_keys or args.quick_trail_crossing or args.single_strip_vault or args.leg2_vault
                ) and env.fast_keys_pending:
                    action, press_delay_s, key_gap_s = 0, 0.0, None
                elif model is not None:
                    action, _ = model.predict(obs, deterministic=not args.stochastic)
                    press_delay_s, key_gap_s = 0.0, None
                else:
                    manual_actions = env.take_manual_actions() if args.manual_trail_assist else ()
                    action = advisor.act(previous_view, previous_state, time.perf_counter(), manual_actions)
                    press_delay_s, key_gap_s = advisor.press_delay_s, advisor.key_gap_s
                    observation_delay_s = advisor.observation_delay_s
                    fast_actions = advisor.fast_actions
                    fast_gap_s = advisor.fast_gap_s
                    fast_jump_gap_s = advisor.fast_jump_gap_s
                    metrics.note_advice(advisor.note)
                    if advisor.note and "post-strip vault" in advisor.note:
                        vaults += 1
                    if advisor.note and env.recorder is not None:
                        env.recorder.event(advisor.note)
                    if advisor.note == "strip emergency jump" and action == JUMP:
                        env.excuse_strip_warning()
                obs, reward, terminated, truncated, info = env.step(
                    int(action), press_delay_s, key_gap_s, observation_delay_s=observation_delay_s,
                    fast_actions=fast_actions, fast_gap_s=fast_gap_s,
                    fast_jump_gap_s=fast_jump_gap_s,
                )
                if info.get("action_cancelled_for_manual_input"):
                    advisor.cancel_manual_overlap()
                metrics.update(previous_view, int(action), previous_state, env.hud_state, time.perf_counter())
                hud = env.hud_state
                if args.leg2_vault and hud is not None:
                    reached_leg2 = reached_leg2 or (hud.distance_km or 0) >= LEG2_VAULT_FROM_KM
                    if not leg2_charge_seen and (hud.run_time_s or 0) >= LEG2_VAULT_REWARD_TIME_S:
                        leg2_charge = hud.charge_fine_pct if hud.charge_fine_pct is not None else hud.charge_pct
                        leg2_charge_seen = leg2_charge is not None
                total_reward += reward
                done = terminated or truncated

            outcome = info["outcome"] or ("error" if "error" in info else "truncated")
            timestamp = datetime.now(timezone.utc).isoformat()
            append_log(
                args.log,
                {
                    "timestamp": timestamp,
                    "automated": True,
                    "model": policy_name,
                    "run": run,
                    "outcome": outcome,
                    "distance_km": info["distance_km"],
                    "run_time_s": info["run_time_s"],
                    "reward": round(total_reward, 3),
                },
            )
            summary = metrics.summary()
            used_params = asdict(advisor.params)
            # A run cut short by an environment error says nothing about the driving: do not tune on it.
            learn = args.adaptive_heuristic and "error" not in info
            next_params = adapt_advisor_params(advisor.params, summary) if learn else advisor.params
            append_log(
                args.metrics_log,
                {
                    "timestamp": timestamp,
                    "model": policy_name,
                    "run": run,
                    "outcome": outcome,
                    "distance_km": info["distance_km"],
                    **summary,
                },
                METRIC_FIELDS,
            )
            if model is None:
                append_log(
                    config.LOG_DIR / "advisor-parameters.csv",
                    {
                        "timestamp": timestamp,
                        "run": run,
                        "distance_km": info["distance_km"],
                        **{name: summary[name] for name in ADVISOR_METRICS},
                        **{name: used_params[name] for name in ADVISOR_PARAMS},
                    },
                    ADVISOR_FIELDS,
                )
                if args.adaptive_heuristic:
                    append_log(
                        adaptive_log,
                        {
                            "timestamp": timestamp,
                            "run": run,
                            "distance_km": info["distance_km"],
                            **{name: summary[name] for name in ADVISOR_METRICS},
                            "params_json": json.dumps(used_params, sort_keys=True),
                            "next_params_json": json.dumps(asdict(next_params), sort_keys=True),
                        },
                        ADAPTIVE_FIELDS,
                    )
                    advisor.params = next_params
                    print(
                        "Advisor update: "
                        f"strip_value={next_params.strip_value:.2f}, "
                        f"strip_reach_s={next_params.strip_reach_s:.2f}, "
                        f"strip_switch_hold_s={next_params.strip_switch_hold_s:.2f}, "
                        f"strip_late_switch_s={next_params.strip_late_switch_s:.2f}, "
                        f"early_trail_value={next_params.early_trail_value:.2f}, "
                        f"trail_min_s={next_params.trail_min_s:.2f}, "
                        f"trail_exit_s={next_params.trail_exit_s:.2f}"
                    )
            if info["finished"] and info["run_time_s"] is not None:
                best_time = info["run_time_s"] if best_time is None else min(best_time, info["run_time_s"])
            if args.leg2_vault and "error" not in info:
                leg2_reward = leg2_vault_reward(reached_leg2, leg2_charge)
                checks = "; ".join(f"{name}={count}" for name, count in sorted(advisor.vault_checks.items()))
                append_log(
                    LEG2_VAULT_LOG,
                    {
                        "timestamp": timestamp, "run": run, "arm_ms": leg2_arm, "outcome": outcome,
                        "distance_km": info["distance_km"], "run_time_s": info["run_time_s"],
                        "reached_leg2": reached_leg2, "charge_at_124_5_s": leg2_charge, "vaults": vaults,
                        "reward": "" if leg2_reward is None else leg2_reward,
                        "enter_slack_ms": fuzzy_point.get("enter_slack_ms", ""),
                        "land_clear_ms": fuzzy_point.get("land_clear_ms", ""),
                        "strip_clear_ms": fuzzy_point.get("strip_clear_ms", ""),
                        "vault_checks": checks,
                        "min_lead_ms": fuzzy_point.get("min_lead_ms", ""),
                    },
                    LEG2_VAULT_FIELDS,
                )
                print(
                    f"Leg-2 vault: arm {leg2_arm} ms, {vaults} vault(s), charge at "
                    f"{LEG2_VAULT_REWARD_TIME_S:g} s {leg2_charge}, reward {leg2_reward}; checks: {checks or 'none'}",
                    flush=True,
                )
            if args.feed_loop and "error" not in info:
                hud_end = env.hud_state
                charge_end = None if hud_end is None else (
                    hud_end.charge_fine_pct if hud_end.charge_fine_pct is not None else hud_end.charge_pct
                )
                score = feed_score(
                    info["distance_km"], info["run_time_s"], bool(info["finished"]), charge_end,
                    late_charge_pct=leg2_charge,
                )
                append_log(
                    FEED_LOG,
                    {
                        "timestamp": timestamp, "run": run, "outcome": outcome, "distance_km": info["distance_km"],
                        "run_time_s": info["run_time_s"], "finished": bool(info["finished"]),
                        "score": round(score, 2), "vaults": vaults, **feed_point,
                    },
                    FEED_FIELDS,
                )
                rows = load_leg2_vault_rows(FEED_LOG)
                best = max((float(row["score"]) for row in rows if row.get("score")), default=score)
                print(f"Feed: score {score:.1f} (best of {len(rows)} logged runs: {best:.1f})", flush=True)
            print(
                f"Run {run}: {outcome}, distance={info['distance_km']} km, "
                f"time={info['run_time_s']} s, reward={total_reward:.2f}"
            )
            print("Driving: " + ", ".join(f"{name}={value}" for name, value in summary.items()))
            if info.get("result_text"):
                print(f"Result panel: {info['result_text']!r}")
            if info.get("telemetry"):
                print(f"Telemetry: {info['telemetry']}")
            if args.keep_open_on_finish and outcome == "finished":
                print("Finished: no more runs; the browser stays open until its window is closed.", flush=True)
                env.wait_until_closed()
                break
            if args.result_dwell_s > 0 and "error" not in info and outcome in ("finished", "ended"):
                time.sleep(args.result_dwell_s)
                shown = result_panel_text(env)
                print(f"Result panel after {args.result_dwell_s:g} s: {shown!r}")
            if "error" in info:
                consecutive_errors += 1
                if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                    print(
                        f"Stopping this batch after {consecutive_errors} environment errors in a row: {info['error']}",
                        file=sys.stderr,
                    )
                    break
                # The run was abandoned through the game's restart prompt (or by closing the browser): go on to the next.
                print(f"Environment error, restarting the game: {info['error']}", file=sys.stderr)
            else:
                consecutive_errors = 0
    finally:
        env.close()

    print(f"Best finish time: {best_time} s" if best_time is not None else "No finished runs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
