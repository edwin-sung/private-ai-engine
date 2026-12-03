"""Replays the advisor over the opening of stored runs and shows, look by look, the rival cars the obstacle tracker
holds per lane, the strips in sight, the key chosen and what the side vault made of each rival beside the car.

usage: opening_replay.py <stem> [<to_run_time_s>]
"""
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
from strategy import JUMP, MOVE_DOWN, MOVE_UP, StrategyAdvisor, build_lane_view  # noqa: E402
from vision_utils import HudState  # noqa: E402

NAMES = {MOVE_UP: "UP", MOVE_DOWN: "DOWN", JUMP: "JUMP"}
stem = sys.argv[1]
to_rt = float(sys.argv[2]) if len(sys.argv) > 2 else 14.0

params = replace(load_advisor_params(config.LOG_DIR / "advisor-learning.csv", True), ground_long_px=34.0,
                 manual_vault=True, side_vault_s=0.06, trail_join_hold_s=0.6, trail_rival_margin_s=0.05,
                 trail_late_switch_s=0.0, ahead_cone_cost=0.5, trail_reach_lanes=2, trail_cone_jump=True)
if os.environ.get("OPENING"):
    params = replace(params, opening_vault_s=float(os.environ["OPENING"]))

log = []
orig_safe = StrategyAdvisor._side_vault_safe


def safe(self, view, current, now, start, jump, step_s):
    ok = orig_safe(self, view, current, now, start, jump, step_s)
    log.append(f"side-safe jump+{jump - now:.2f} -> {ok}")
    return ok


StrategyAdvisor._side_vault_safe = safe
orig_side = StrategyAdvisor._side_vault


def side(self, view, state, current, now, wait, start, step_s):
    out = orig_side(self, view, state, current, now, wait, start, step_s)
    air = self._air_s()
    cands = []
    for s in (current - 1, current + 1):
        if 0 <= s < self.obstacles.lanes:
            for enter, clears in self.obstacles.rivals(s):
                cands.append(f"L{s} ideal{clears - self.params.side_vault_s - air - now:+.2f} enter{enter - now:+.2f}")
    log.append(f"SV reached air={air:.2f} -> {out} [{', '.join(cands)}]")
    return out


StrategyAdvisor._side_vault = side
STRATEGY_FILE = os.path.abspath(strategy.__file__)


def chain_from(frame):
    out = []
    while frame is not None and frame.f_code.co_name != "act":
        if os.path.abspath(frame.f_code.co_filename) == STRATEGY_FILE:
            out.append(f"{frame.f_code.co_name}@{frame.f_lineno}")
        frame = frame.f_back
    return " < ".join(out)


for _name in ("_move", "_air_move", "_jump"):
    _original = getattr(StrategyAdvisor, _name)

    def _traced(self, *args, _original=_original, **kwargs):
        log.append("via " + chain_from(sys._getframe(1)))
        return _original(self, *args, **kwargs)

    setattr(StrategyAdvisor, _name, _traced)
COMPACT = os.environ.get("COMPACT")
FROM_T = float(os.environ.get("FROM_T", "0"))

data = json.load(open(os.path.join(TELE, stem + ".json"), encoding="utf-8"))
npz = np.load(os.path.join(TELE, stem + ".npz"), allow_pickle=True)
t, cap, lane, scroll, divs = npz["t"], npz["capture"], npz["player_lane"], npz["scroll_px_s"], npz["dividers"]
hud = data["hud"]
n = min(len(t), len(hud))
height = live_canvas_height(npz, data)
advisor = StrategyAdvisor(params)
recorded = {round(e["t"], 2): e["event"][4:] for e in data["events"] if e["event"].startswith("key")}
for i in range(n):
    rt = hud[i].get("run_time_s") or 0.0
    if rt > to_rt:
        break
    state = HudState(**hud[i])
    view = build_lane_view(cap[i], None, 0, height, tuple(float(v) for v in divs[i]))
    pl, sc = int(lane[i]), float(scroll[i])
    view = replace(view, player_lane=None if pl < 0 else pl, scroll_px_s=None if math.isnan(sc) else sc)
    log.clear()
    now = float(t[i])
    action = advisor.act(view, state, now)
    rivals = []
    for ln in range(3):
        ws = [f"{a - now:+.2f}..{b - now:+.2f}" for a, b in advisor.obstacles.rivals(ln) if b > now]
        cones = [f"{a - now:+.2f}..{b - now:+.2f}" for a, b in advisor.obstacles.windows(ln) if b > now]
        rivals.append(f"L{ln} R[{' '.join(ws)}] W[{' '.join(cones[:3])}]")
    strips = " ".join(
        f"s{ln}:{'%.0f' % l.strip_gap if l.strip_gap is not None else '-'}/{l.strip_here:.1f}/tr{l.trail:.1f}"
        for ln, l in enumerate(view.lanes)
    )
    key = NAMES.get(action, "")
    rec = [k for kt, k in recorded.items() if abs(kt - now) < 0.07]
    if COMPACT:
        nb = [r for k, r in enumerate(rivals) if pl >= 0 and abs(k - pl) == 1 and "R[]" not in r]
        if key or rec or nb or log:
            print(f"{now:6.2f} rt={rt:5.2f} v={state.velocity_kmh} lane={pl} {key:4s} {advisor.note or ''} rec={rec} "
                  f"{' | '.join(nb)} {' ; '.join(log)}")
        continue
    if now < FROM_T:
        continue
    print(f"{now:6.2f} rt={rt:5.2f} v={state.velocity_kmh} lane={pl} {key:4s} {advisor.note or ''} rec={rec}")
    print(f"        {' | '.join(rivals)}")
    print(f"        {strips} {' ; '.join(log)}")
