"""Lists the advisor's keys in the 3 s before each hit of stored runs, with the call chain that sent each key.

usage: hit_keys.py <stem_prefix>
Replays act() over each run (manual vault and side vault 0.06 on) and prints for every hit the keys sent, the recorded
lane read and the call chain in strategy.py, so a hand-made lane change can be told from the advisor's own.
LANE_OPTS=1 adds the lane options of the live batches; OPENING=14 adds --opening-vault-s 14.
"""
import glob
import json
import math
import os
import sys
from dataclasses import replace

import numpy as np

from analysis_paths import TELE  # noqa: E402  (also puts the harness and lead_times on sys.path)
import config  # noqa: E402
import strategy  # noqa: E402
from evaluate import load_advisor_params  # noqa: E402
from lead_times import live_canvas_height  # noqa: E402
from strategy import JUMP, MOVE_DOWN, MOVE_UP, StrategyAdvisor, air_time_s, build_lane_view  # noqa: E402
from vision_utils import HudState  # noqa: E402

STRATEGY_FILE = os.path.abspath(strategy.__file__)
NAMES = {MOVE_UP: "UP", MOVE_DOWN: "DOWN", JUMP: "JUMP"}


def chain_from(frame):
    out = []
    while frame is not None and frame.f_code.co_name != "act":
        if os.path.abspath(frame.f_code.co_filename) == STRATEGY_FILE:
            out.append(f"{frame.f_code.co_name}@{frame.f_lineno}")
        frame = frame.f_back
    return " < ".join(out)


for name in ("_move", "_air_move", "_jump"):
    original = getattr(StrategyAdvisor, name)

    def traced(self, *args, _original=original, **kwargs):
        self._trace = chain_from(sys._getframe(1))
        return _original(self, *args, **kwargs)

    setattr(StrategyAdvisor, name, traced)

prefix = sys.argv[1] if len(sys.argv) > 1 else ""
params = replace(load_advisor_params(config.LOG_DIR / "advisor-learning.csv", True), ground_long_px=34.0,
                 manual_vault=True, side_vault_s=0.06)
if os.environ.get("LANE_OPTS"):
    params = replace(params, trail_join_hold_s=0.6, trail_rival_margin_s=0.05, trail_late_switch_s=0.0,
                     ahead_cone_cost=0.5, trail_reach_lanes=2, trail_cone_jump=True)
if os.environ.get("OPENING"):
    params = replace(params, opening_vault_s=float(os.environ["OPENING"]))
for path in sorted(glob.glob(os.path.join(TELE, prefix + "*.json"))):
    stem = os.path.basename(path)[:-5]
    data = json.load(open(path, encoding="utf-8"))
    npz = np.load(os.path.join(TELE, stem + ".npz"), allow_pickle=True)
    t, cap, lane, scroll, divs = npz["t"], npz["capture"], npz["player_lane"], npz["scroll_px_s"], npz["dividers"]
    hud = data["hud"]
    n = min(len(t), len(hud))
    height = live_canvas_height(npz, data)
    advisor = StrategyAdvisor(params)
    keys = []
    for i in range(n):
        state = HudState(**hud[i])
        view = build_lane_view(cap[i], None, 0, height, tuple(float(v) for v in divs[i]))
        pl, sc = int(lane[i]), float(scroll[i])
        view = replace(view, player_lane=None if pl < 0 else pl, scroll_px_s=None if math.isnan(sc) else sc)
        advisor._trace = None
        action = advisor.act(view, state, float(t[i]))
        if action in NAMES:
            air = air_time_s(params, state.velocity_kmh) if action == JUMP else None
            keys.append((float(t[i]), NAMES[action], pl, state.velocity_kmh, air, advisor._trace or "",
                         advisor.note or ""))
    hits = [j for j in range(1, n) if hud[j].get("spare_hits") is not None and hud[j - 1].get("spare_hits") is not None
            and hud[j]["spare_hits"] < hud[j - 1]["spare_hits"]]
    print(f"== {stem}: {len(hits)} hits")
    for j in hits:
        ct = float(t[j])
        print(f"-- hit t={ct:.2f} hud={hud[j]['run_time_s']} lane read {int(lane[j])} v={hud[j]['velocity_kmh']}")
        for kt, k, pl, v, air, chain, note in keys:
            if ct - 3.0 <= kt <= ct:
                land = f" lands {kt + air:.2f}" if air else ""
                print(f"   {kt:6.2f} {k:4s} from lane {pl} v={v}{land}  {chain}  {note}")
