"""When exactly does the heavy-refresh stall start and how long is it, on the HUD run clock and the step clock?"""
import glob
import json
import os

import numpy as np

from analysis_paths import TELE

base = str(TELE)
rows = []
for path in sorted(glob.glob(os.path.join(base, "*.json"))):
    stem = os.path.basename(path)[:-5]
    try:
        data = json.load(open(path, encoding="utf-8"))
        t = np.load(os.path.join(base, stem + ".npz"), allow_pickle=True)["t"]
    except Exception:  # noqa: BLE001
        continue
    hud = data.get("hud") or []
    n = min(len(t), len(hud))
    if n < 50:
        continue
    gaps = np.diff(t[:n])
    reqs = sorted(data.get("requests", []), key=lambda r: r["t"])
    for i in range(len(gaps)):
        if gaps[i] <= 0.4:
            continue
        rt_start = hud[i].get("run_time_s")
        rt_end = hud[i + 1].get("run_time_s")
        near = [r for r in reqs if t[i] - 1.2 <= r["t"] <= t[i + 1]]
        first_req = min((r["t"] for r in near), default=None)
        rows.append(
            dict(
                stem=stem,
                gap=float(gaps[i]),
                t_start=float(t[i]),
                t_end=float(t[i + 1]),
                rt_start=rt_start,
                rt_end=rt_end,
                req=first_req,
                n_req=len(near),
            )
        )

def q(values):
    v = np.array([x for x in values if x is not None], dtype=float)
    return f"min {v.min():.2f} p25 {np.percentile(v, 25):.2f} med {np.median(v):.2f} p75 {np.percentile(v, 75):.2f} max {v.max():.2f} (n={len(v)})"

for label, lo, hi in (("60 s mark", 55, 65), ("120 s mark", 115, 125)):
    sel = [r for r in rows if r["rt_start"] is not None and lo <= r["rt_start"] <= hi]
    print(f"== {label}: {len(sel)} stalls")
    if not sel:
        continue
    print("   gap length (s):          ", q([r["gap"] for r in sel]))
    print("   HUD rt at stall start:   ", q([r["rt_start"] for r in sel]))
    print("   HUD rt at stall end:     ", q([r["rt_end"] for r in sel]))
    print("   step clock at stall start", q([r["t_start"] for r in sel]))
    print("   first request (req clock)", q([r["req"] for r in sel]))
    print("   requests inside the stall:", sorted({r["n_req"] for r in sel}))
other = [r for r in rows if not (55 <= (r["rt_start"] or 0) <= 65 or 115 <= (r["rt_start"] or 0) <= 125)]
print("stalls elsewhere:", [(r["stem"], round(r["rt_start"] or -1, 1), round(r["gap"], 2), r["n_req"]) for r in other])
print("stall length by day and by hour (60/120 s marks only):")
marks = [r for r in rows if r["rt_start"] is not None and (55 <= r["rt_start"] <= 65 or 115 <= r["rt_start"] <= 125)]
for key_len, label in ((8, "day"), (11, "hour")):
    groups = {}
    for r in marks:
        groups.setdefault(r["stem"][:key_len], []).append(r["gap"])
    for k in sorted(groups):
        g = groups[k]
        print(f"   {label} {k}: n={len(g):3d} median {np.median(g):.2f} s  min {min(g):.2f}  max {max(g):.2f}")
