"""Replay each run with the batch options and with extra options side by side; print the looks where they differ.

Usage: batch_diff.py <stem prefixes, comma-separated> [option=value ...]
An option is an AdvisorParams field; True and False set a flag, anything else is a number.
"""
import glob, json, math, os, sys
from dataclasses import replace
import numpy as np
from analysis_paths import TELE
import config
from evaluate import load_advisor_params
from lead_times import live_canvas_height
import strategy
from strategy import StrategyAdvisor, build_lane_view
from vision_utils import HudState
stems = sorted(
    {os.path.basename(path)[:-5] for prefix in sys.argv[1].split(",") for path in glob.glob(os.path.join(TELE, prefix + "*.json"))}
)
base = replace(load_advisor_params(config.LOG_DIR / "advisor-learning.csv", True), ground_long_px=34.0,
               manual_vault=True, side_vault_s=0.06, trail_join_hold_s=0.6, trail_rival_margin_s=0.05,
               trail_late_switch_s=0.0, ahead_cone_cost=0.5, trail_reach_lanes=2, trail_cone_jump=True,
               opening_vault_s=14.0)
extra = {}
for a in sys.argv[2:]:
    k, v = a.split("=")
    extra[k] = (v == "True") if v in ("True", "False") else float(v)
names = {strategy.MOVE_UP: "UP", strategy.MOVE_DOWN: "DOWN", strategy.JUMP: "JUMP", strategy.STAY: "stay"}
total = {}
for stem in stems:
    data = json.load(open(os.path.join(TELE, stem + ".json"), encoding="utf-8"))
    npz = np.load(os.path.join(TELE, stem + ".npz"), allow_pickle=True)
    t, cap, lane, scroll, divs = npz["t"], npz["capture"], npz["player_lane"], npz["scroll_px_s"], npz["dividers"]
    hud = data["hud"]; n = min(len(t), len(hud)); height = live_canvas_height(npz, data)
    a0, a1 = StrategyAdvisor(base), StrategyAdvisor(replace(base, **extra))
    quiet = 0.0
    for i in range(n):
        now = float(t[i])
        view = build_lane_view(cap[i], None, 0, height, tuple(float(v) for v in divs[i]))
        pl, sc = int(lane[i]), float(scroll[i])
        view = replace(view, player_lane=None if pl < 0 else pl, scroll_px_s=None if math.isnan(sc) else sc)
        state = HudState(**hud[i])
        x0, x1 = a0.act(view, state, now), a1.act(view, state, now)
        if (x0 != x1 or abs(a0.press_delay_s - a1.press_delay_s) > 1e-6) and now >= quiet:
            kind = a1.note or ("commit" if x1 == strategy.JUMP and x0 == strategy.STAY else "other")
            total[kind] = total.get(kind, 0) + 1
            km = hud[i].get("distance_km")
            print(f"{stem[9:]} {now:7.2f} {km}km base={names[x0]}/{a0.press_delay_s:.3f} new={names[x1]}/{a1.press_delay_s:.3f} {a1.note or ''}")
            quiet = now + 0.6  # skip the looks that follow on from a different key
print(total)
