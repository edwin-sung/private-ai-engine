"""Per-day stall rate at the page's 60 s and 120 s refresh windows, and the request burst that goes with it.

For every run: did it reach the window, did a step interval > 0.4 s end inside it, and how many requests were in
the burst of page requests that started near it (the requests clock).
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

from analysis_paths import TELE

base = str(TELE)
stats = defaultdict(lambda: defaultdict(int))
burst_vs_stall = defaultdict(lambda: [0, 0])  # burst size -> [runs, runs with a stall]

for path in sorted(glob.glob(os.path.join(base, "*.json"))):
    stem = os.path.basename(path)[:-5]
    day = stem[:8]
    try:
        data = json.load(open(path, encoding="utf-8"))
        t = np.load(os.path.join(base, stem + ".npz"), allow_pickle=True)["t"]
    except Exception:  # noqa: BLE001
        continue
    hud = data.get("hud") or []
    n = min(len(t), len(hud))
    if n < 50:
        continue
    rts = [h.get("run_time_s") for h in hud[:n]]
    last = max((r for r in rts if r is not None), default=0)
    gaps = np.diff(t[:n])
    stall_rts = [hud[i + 1].get("run_time_s") for i in range(len(gaps)) if gaps[i] > 0.4 and hud[i + 1].get("run_time_s") is not None]
    reqs = sorted(data.get("requests", []), key=lambda r: r["t"])
    for window, label in ((60, "60s"), (120, "120s")):
        if last < window + 1:
            continue
        stats[day][f"{label}_reached"] += 1
        stalled = any(window - 2.0 <= r <= window + 1.0 for r in stall_rts)
        stats[day][f"{label}_stalled"] += int(stalled)
        burst = [r for r in reqs if window - 1.0 <= r["t"] <= window + 0.6]
        size = len(burst)
        burst_vs_stall[(label, size)][0] += 1
        burst_vs_stall[(label, size)][1] += int(stalled)

print("per day:")
for day in sorted(stats):
    s = stats[day]
    print(f"  {day}: 60s reached={s['60s_reached']:3d} stalled={s['60s_stalled']:3d} | 120s reached={s['120s_reached']:3d} stalled={s['120s_stalled']:3d}")
print("burst size near the window -> runs, runs with a stall:")
for key in sorted(burst_vs_stall):
    runs, stalled = burst_vs_stall[key]
    print(f"  {key[0]:>4} n_requests={key[1]}: runs={runs:3d} stalled={stalled:3d}")
