"""Do runs with a stall at the 120 s mark get more hits in the 118.5-122.5 s window than runs without one?

usage: stall_vs_nostall.py [since_stem_prefix]
Control windows of the same width are counted for every run too (rt 58.5-62.5, 88-92, 98-102, 108-112 s, and the
two windows either side of 120 s) so that the base hit rate per window can be compared.
"""
import glob
import json
import os
import sys

import numpy as np

from analysis_paths import TELE

prefix = sys.argv[1] if len(sys.argv) > 1 else ""
base = str(TELE)
windows = {"58.5-62.5": (58.5, 62.5), "88-92": (88.0, 92.0), "98-102": (98.0, 102.0), "108-112": (108.0, 112.0),
           "114-118": (114.0, 118.0), "118.5-122.5": (118.5, 122.5), "123-127": (123.0, 127.0)}
stall_runs, calm_runs = [], []
for path in sorted(glob.glob(os.path.join(base, prefix + "*.json"))):
    stem = os.path.basename(path)[:-5]
    try:
        data = json.load(open(path, encoding="utf-8"))
        t = np.load(os.path.join(base, stem + ".npz"), allow_pickle=True)["t"]
    except Exception:  # noqa: BLE001
        continue
    hud = data.get("hud") or []
    n = min(len(t), len(hud))
    if n < 200 or (hud[n - 1].get("run_time_s") or 0) < 127:
        continue
    rts = [h.get("run_time_s") or 0.0 for h in hud[:n]]
    gaps = np.diff(t[:n])
    stalled = any(gaps[i] > 0.4 and 114.0 <= rts[i + 1] <= 124.0 for i in range(len(gaps)))
    hits = []  # run times of crash events (decrements closer than 1 s count once)
    last = -9.0
    for j in range(1, n):
        a, b = hud[j - 1].get("spare_hits"), hud[j].get("spare_hits")
        if a is None or b is None or b >= a:
            continue
        if rts[j] - last >= 1.0:
            hits.append(rts[j])
        last = rts[j]
    counts = {name: sum(1 for h in hits if lo <= h <= hi) for name, (lo, hi) in windows.items()}
    (stall_runs if stalled else calm_runs).append((stem, counts))

for label, group in (("with a stall at 114-124 s", stall_runs), ("without", calm_runs)):
    print(f"\n{label}: {len(group)} runs (reaching 127 s)")
    for name in windows:
        runs_with = sum(1 for _, c in group if c[name] > 0)
        total = sum(c[name] for _, c in group)
        print(f"   window {name:>11}: runs with a hit {runs_with:2d}/{len(group)} "
              f"({100 * runs_with / max(1, len(group)):4.1f} %), hits {total}")
