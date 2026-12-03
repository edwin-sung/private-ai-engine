"""Replay a run and log, look by look in [t0, t1], the results of the main helpers of _decide.

Usage: decide_trace.py <stem> <t0> <t1> [option=value ...] [force=T:L]
t0 and t1 are wall times; an option is an AdvisorParams field (True/False or a number); force=T:L takes the car to be
in lane L from wall time T on, to follow a key the recorded run did not send.
"""
import json, math, os, sys
from dataclasses import replace
import numpy as np
from analysis_paths import TELE
import config
from evaluate import load_advisor_params
from lead_times import live_canvas_height
import strategy
from strategy import StrategyAdvisor, build_lane_view
from vision_utils import HudState

stem, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
params = replace(load_advisor_params(config.LOG_DIR / "advisor-learning.csv", True), ground_long_px=34.0,
                 manual_vault=True, side_vault_s=0.06, trail_join_hold_s=0.6, trail_rival_margin_s=0.05,
                 trail_late_switch_s=0.0, ahead_cone_cost=0.5, trail_reach_lanes=2, trail_cone_jump=True,
                 opening_vault_s=14.0)
FORCE = None
for a in sys.argv[4:]:
    k, v = a.split("=")
    if k == "force":
        FORCE = (float(v.split(":")[0]), int(v.split(":")[1]))
        continue
    params = replace(params, **{k: (v == "True") if v in ("True", "False") else float(v)})
LOG = []
ON = [False]
def wrap(name):
    orig = getattr(StrategyAdvisor, name)
    def w(self, *args, **kw):
        r = orig(self, *args, **kw)
        if ON[0]:
            LOG.append(f"{name}->{r if not isinstance(r, tuple) else tuple(round(x, 3) if isinstance(x, float) else x for x in r)}")
        return r
    setattr(StrategyAdvisor, name, w)
for n in sys.argv[0:0] or ("_trail_detour", "_strip_plan", "_follow", "_evade", "_cross", "_busy", "_through_middle", "_opening_vault", "_side_vault", "_trail_cone_jump", "_air_key", "_hop_exit", "_hop_jump"):
    wrap(n)
data = json.load(open(os.path.join(TELE, stem + ".json"), encoding="utf-8"))
npz = np.load(os.path.join(TELE, stem + ".npz"), allow_pickle=True)
t, cap, lane, scroll, divs = npz["t"], npz["capture"], npz["player_lane"], npz["scroll_px_s"], npz["dividers"]
hud = data["hud"]; n = min(len(t), len(hud)); height = live_canvas_height(npz, data)
adv = StrategyAdvisor(params)
names = {strategy.MOVE_UP: "UP", strategy.MOVE_DOWN: "DOWN", strategy.JUMP: "JUMP"}
for i in range(n):
    now = float(t[i])
    if now > t1:
        break
    ON[0] = now >= t0
    LOG.clear()
    view = build_lane_view(cap[i], None, 0, height, tuple(float(v) for v in divs[i]))
    pl, sc = int(lane[i]), float(scroll[i])
    if FORCE is not None and now >= FORCE[0]:
        pl = FORCE[1]
    view = replace(view, player_lane=None if pl < 0 else pl, scroll_px_s=None if math.isnan(sc) else sc)
    a = adv.act(view, HudState(**hud[i]), now)
    if ON[0]:
        tr = adv.obstacles
        until = [tr.until(k, now + 0.04) for k in range(3)]
        print(f"{now:7.2f} lane={pl} {names.get(a, 'stay'):4s} d={adv.press_delay_s:.3f} until={[round(u, 2) for u in until]} len={[round(tr.length(k)) for k in range(3)]} trail={[round(max(l.trail, l.trail_here), 2) for l in view.lanes]} strip={[(round(l.strip_here, 2), None if l.strip_gap is None else round(l.strip_gap)) for l in view.lanes]} {adv.note or ''}")
        print("        " + " | ".join(LOG))
