"""Replay the advisor over a HUD run-time window of one run (default use: the Calais boarding).

Usage: ferry_replay.py <stem> <rt_from> <rt_to>      prints per-look decisions and obstacle windows
Import: replay_window(stem, rt_from, rt_to) yields dicts with i, t, rt, lane, act, rec, chain, view, advisor.
"""
import json
import math
import os
import sys
from dataclasses import replace

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = [sys.argv[0], "NO-SUCH-STEM"]
import advisor_replay as ar  # noqa: E402  (module-level code runs over an empty selection)

NAMES = {0: "-", 1: "UP", 2: "DOWN", 3: "JUMP"}


def replay_window(stem, rt_from, rt_to):
    data = json.load(open(os.path.join(ar.base, stem + ".json"), encoding="utf-8"))
    npz = np.load(os.path.join(ar.base, stem + ".npz"), allow_pickle=True)
    t, cap, lane, scroll, divs = npz["t"], npz["capture"], npz["player_lane"], npz["scroll_px_s"], npz["dividers"]
    recorded = npz["action"]
    hud = data["hud"]
    n = min(len(t), len(hud))
    height = ar.live_canvas_height(npz, data)
    advisor = ar.StrategyAdvisor(ar.params)
    for i in range(n - 1):
        state = ar.HudState(**hud[i])
        view = ar.build_lane_view(cap[i], None, 0, height, tuple(float(v) for v in divs[i]))
        pl, sc = int(lane[i]), float(scroll[i])
        view = replace(view, player_lane=None if pl < 0 else pl, scroll_px_s=None if math.isnan(sc) else sc)
        advisor._trace = None
        action = advisor.act(view, state, float(t[i]))
        rt = state.run_time_s
        if rt is None or not (rt_from <= rt <= rt_to):
            continue
        chain = ar.label(advisor._trace) if getattr(advisor, "_trace", None) else ""
        yield {"i": i, "t": float(t[i]), "rt": rt, "lane": pl, "sc": sc, "act": int(action),
               "rec": int(recorded[i + 1]), "chain": chain, "view": view, "advisor": advisor}


def main():
    stem, rt_from, rt_to = _ARGS[0], float(_ARGS[1]), float(_ARGS[2])
    for row in replay_window(stem, rt_from, rt_to):
        now, view, advisor = row["t"], row["view"], row["advisor"]
        print(f"i={row['i']} t={now:.2f} rt={row['rt']:.2f} lane={row['lane']} sc={row['sc']:.0f}"
              f" act={NAMES[row['act']]} rec={NAMES[row['rec']]} {row['chain']}")
        for k in range(len(view.lanes)):
            obs = [(round(g, 0), round(ln_, 0)) for g, ln_ in view.lanes[k].obstacles[:3]]
            win = [(round(en - now, 2), round(lv - now, 2)) for en, lv in advisor.obstacles.windows(k)
                   if lv > now - 0.3 and en < now + 2.0]
            print(f"      L{k} obs={obs} win={win}")


if __name__ == "__main__":
    main()
