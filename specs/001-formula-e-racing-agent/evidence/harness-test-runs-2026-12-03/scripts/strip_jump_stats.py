"""Replays stored runs and, for every JUMP the advisor decides through _jump_after_strip, prints the estimated lead from
the key reaching the game to the obstacle reaching the car, the speed, whether a strip forced the late timing, and
whether a hit followed within HIT_S of the recorded jump key.

usage: strip_jump_stats.py <stem-prefix> [...]
"""
import glob
import json
import math
import os
import sys
from collections import defaultdict
from dataclasses import replace

import numpy as np

from analysis_paths import TELE  # noqa: E402  (also puts the harness and lead_times on sys.path)
import config  # noqa: E402
from evaluate import load_advisor_params  # noqa: E402
from lead_times import live_canvas_height  # noqa: E402
from strategy import JUMP, StrategyAdvisor, build_lane_view  # noqa: E402
from vision_utils import HudState  # noqa: E402

HIT_S = 0.30
params = replace(load_advisor_params(config.LOG_DIR / "advisor-learning.csv", True), ground_long_px=34.0,
                 manual_vault=True, side_vault_s=0.06, trail_join_hold_s=0.6, trail_rival_margin_s=0.05,
                 trail_late_switch_s=0.0, ahead_cone_cost=0.5, trail_reach_lanes=2, trail_cone_jump=True)

calls = []
orig = StrategyAdvisor._jump_after_strip


def traced(self, lead, now, wait, step_s, clear_at):
    action = orig(self, lead, now, wait, step_s, clear_at)
    if action == JUMP:
        p = self.params
        target = lead - p.strip_jump_lead_s
        forced = clear_at is not None and clear_at - (now + wait + p.input_latency_s) > target
        # Lead left from the key reaching the game to the obstacle: lead counts from now + wait + latency.
        left = lead - (self.press_delay_s - wait)
        calls.append((now, left, forced, self._kmh))
    return action


StrategyAdvisor._jump_after_strip = traced
rows = []
for prefix in sys.argv[1:]:
    for path in sorted(glob.glob(os.path.join(TELE, prefix + "*.json"))):
        stem = os.path.basename(path)[:-5]
        data = json.load(open(path, encoding="utf-8"))
        npz = np.load(os.path.join(TELE, stem + ".npz"), allow_pickle=True)
        t, cap, lane, scroll, divs = npz["t"], npz["capture"], npz["player_lane"], npz["scroll_px_s"], npz["dividers"]
        hud = data["hud"]
        n = min(len(t), len(hud))
        height = live_canvas_height(npz, data)
        advisor = StrategyAdvisor(params)
        calls.clear()
        for i in range(n):
            state = HudState(**hud[i])
            view = build_lane_view(cap[i], None, 0, height, tuple(float(v) for v in divs[i]))
            pl, sc = int(lane[i]), float(scroll[i])
            view = replace(view, player_lane=None if pl < 0 else pl, scroll_px_s=None if math.isnan(sc) else sc)
            advisor.act(view, state, float(t[i]))
        jumps = [e["t"] for e in data["events"] if e["event"] == "key JUMP"]
        moves = [e["t"] for e in data["events"] if e["event"] in ("key MOVE UP", "key MOVE DOWN")]
        hits = [float(t[j]) for j in range(1, n) if hud[j].get("spare_hits") is not None
                and hud[j - 1].get("spare_hits") is not None and hud[j]["spare_hits"] < hud[j - 1]["spare_hits"]]
        for now, left, forced, kmh in calls:
            key = next((jt for jt in jumps if 0.0 <= jt - now <= 0.25), None)
            if key is None:
                continue  # the replay diverged from the run here
            hit = any(0.0 <= h - key <= HIT_S for h in hits)
            prior = [key - m for m in moves if 0.0 < key - m <= 1.0]
            gap = min(prior) if prior else None
            rows.append((stem, now, left, forced, kmh or 0.0, hit, gap, key - now))

print(f"{len(rows)} matched jumps after strips")
bins = defaultdict(lambda: [0, 0])
for stem, now, left, forced, kmh, hit, gap, delay in rows:
    band = "<350" if kmh < 350 else ">=350"
    key = (band, forced, round(math.floor(left / 0.02) * 0.02, 2))
    bins[key][0] += 1
    bins[key][1] += hit
for key in sorted(bins):
    total, hit = bins[key]
    print(f"  speed {key[0]:5s} strip-forced {str(key[1]):5s} lead {key[2]:+.2f}: {total:3d} jumps, {hit} hits")
gaps = defaultdict(lambda: [0, 0])
for row in rows:
    gap = row[6]
    band = "none<=1.0" if gap is None else f"{math.floor(gap / 0.1) * 0.1:.1f}"
    gaps[band][0] += 1
    gaps[band][1] += row[5]
print("lane key before the jump key (s):")
for band in sorted(gaps):
    print(f"  {band}: {gaps[band][0]} jumps, {gaps[band][1]} hits")
for stem, now, left, forced, kmh, hit, gap, delay in rows:
    if hit:
        g = "-" if gap is None else f"{gap:.2f}"
        print(f"  HIT {stem} t={now:.2f} lead={left:+.3f} forced={forced} v={kmh} move-gap={g} key-delay={delay:.2f}")
