"""Prints, frame by frame before a run's first hit, what each lane holds and the tracker's windows.

usage: hit_view.py <stem> [seconds_before]
LANE_OPTS=1 adds the lane options of the live batches, OPENING=14 adds --opening-vault-s 14 and AT=<t> ends the listing
at wall time t instead of at the first hit (the frame at t is then marked HIT).
"""
import json
import math
import os
import sys
from dataclasses import replace

import numpy as np

from analysis_paths import TELE  # noqa: E402  (also puts the harness and lead_times on sys.path)
import config  # noqa: E402
from evaluate import load_advisor_params  # noqa: E402
from lead_times import live_canvas_height  # noqa: E402
from strategy import JUMP, MOVE_DOWN, MOVE_UP, StrategyAdvisor, build_lane_view  # noqa: E402
from vision_utils import HudState  # noqa: E402

NAMES = {MOVE_UP: "UP", MOVE_DOWN: "DOWN", JUMP: "JUMP"}

stem = sys.argv[1]
before = float(sys.argv[2]) if len(sys.argv) > 2 else 1.6
params = replace(load_advisor_params(config.LOG_DIR / "advisor-learning.csv", True), ground_long_px=34.0,
                 manual_vault=True, side_vault_s=0.06)
if os.environ.get("LANE_OPTS"):
    params = replace(params, trail_join_hold_s=0.6, trail_rival_margin_s=0.05, trail_late_switch_s=0.0,
                     ahead_cone_cost=0.5, trail_reach_lanes=2, trail_cone_jump=True)
if os.environ.get("OPENING"):
    params = replace(params, opening_vault_s=float(os.environ["OPENING"]))
data = json.load(open(os.path.join(TELE, stem + ".json"), encoding="utf-8"))
npz = np.load(os.path.join(TELE, stem + ".npz"), allow_pickle=True)
t, cap, lane, scroll, divs = npz["t"], npz["capture"], npz["player_lane"], npz["scroll_px_s"], npz["dividers"]
hud = data["hud"]
n = min(len(t), len(hud))
height = live_canvas_height(npz, data)
hits = [j for j in range(1, n) if hud[j].get("spare_hits") is not None and hud[j - 1].get("spare_hits") is not None
        and hud[j]["spare_hits"] < hud[j - 1]["spare_hits"]]
end = hits[0] if hits else n - 1
if os.environ.get("AT"):
    end = next(i for i in range(n) if float(t[i]) >= float(os.environ["AT"]))
advisor = StrategyAdvisor(params)
for i in range(min(n, end + 3)):
    state = HudState(**hud[i])
    view = build_lane_view(cap[i], None, 0, height, tuple(float(v) for v in divs[i]))
    pl, sc = int(lane[i]), float(scroll[i])
    view = replace(view, player_lane=None if pl < 0 else pl, scroll_px_s=None if math.isnan(sc) else sc)
    action = advisor.act(view, state, float(t[i]))
    now = float(t[i])
    if now < float(t[end]) - before:
        continue
    tr = advisor.obstacles
    parts = []
    for k, ln in enumerate(view.lanes):
        seen = ",".join(f"{g:.0f}/{length:.0f}" for g, length in ln.obstacles) or "-"
        wins = ",".join(f"{a - now:+.2f}..{b - now:+.2f}" for a, b in tr.windows(k)) or "-"
        parts.append(f"L{k}[seen {seen} | win {wins} | here {ln.obstacle_here:.2f}]")
    mark = " HIT" if i == end else ""
    key = NAMES.get(action, "")
    print(f"{now:6.2f} hud={hud[i]['run_time_s']:6.2f} v={hud[i]['velocity_kmh']:5.0f} lane={pl} "
          f"{key:4s}{mark} {advisor.note or ''}")
    for p in parts:
        print("        " + p)
