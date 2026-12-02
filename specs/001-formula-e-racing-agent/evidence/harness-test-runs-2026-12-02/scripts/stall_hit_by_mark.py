"""Hits right after a page stall, by the run-time mark of the stall and by the route position.

usage: stall_hit_by_mark.py [since_stem_prefix]
A stall is a step longer than 0.4 s. A hit counts when spare_hits drops within 0.8 s after the stall end
(a crash during the blind spell shows up in the first frame after it). The 60 s / 120 s marks are +-6 s windows.
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

from analysis_paths import TELE

prefix = sys.argv[1] if len(sys.argv) > 1 else ""
base = str(TELE)
rows = []  # (stem, run_time, km, stall_len, hit_after)
for path in sorted(glob.glob(os.path.join(base, prefix + "*.json"))):
    stem = os.path.basename(path)[:-5]
    try:
        data = json.load(open(path, encoding="utf-8"))
        t = np.load(os.path.join(base, stem + ".npz"), allow_pickle=True)["t"]
    except Exception:  # noqa: BLE001
        continue
    hud = data.get("hud") or []
    n = min(len(t), len(hud))
    if n < 200 or (hud[n - 1].get("run_time_s") or 0) < 100:
        continue
    hit_times = []
    for j in range(1, n):
        a, b = hud[j - 1].get("spare_hits"), hud[j].get("spare_hits")
        if a is not None and b is not None and b < a:
            hit_times.append(float(t[j]))
    gaps = np.diff(t[:n])
    for i in np.nonzero(gaps > 0.4)[0]:
        end = float(t[i + 1])
        hit = any(0 <= h - end <= 0.8 for h in hit_times)
        rows.append((stem, hud[i + 1].get("run_time_s") or 0.0, hud[i + 1].get("distance_km") or 0.0,
                     float(gaps[i]), hit))


def mark(rt):
    for name, centre in (("60 s", 60.0), ("120 s", 120.0)):
        if abs(rt - centre) <= 6.0:
            return name
    return "other"


groups = defaultdict(list)
for row in rows:
    groups[mark(row[1])].append(row)
print(f"{len(rows)} stalls over 0.4 s in {len({r[0] for r in rows})} runs")
for name in ("60 s", "120 s", "other"):
    g = groups.get(name, [])
    if not g:
        continue
    hits = sum(1 for r in g if r[4])
    lens = [r[3] for r in g]
    kms = [r[2] for r in g]
    print(f"{name:>6}: {len(g):3d} stalls, {hits:2d} followed by a hit ({100 * hits / len(g):4.1f} %), "
          f"stall length {np.median(lens):.2f} s (max {max(lens):.2f}), position {min(kms):.0f}-{max(kms):.0f} km")

print("\n120 s stalls by position (clock fixed, position varies):")
for r in sorted(groups.get("120 s", []), key=lambda r: r[2]):
    print(f"  {r[0]} rt={r[1]:6.1f} km={r[2]:7.1f} stall={r[3]:.2f} s  hit_after={r[4]}")
