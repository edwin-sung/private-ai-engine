"""When does the stall begin relative to the /api/events + /api/leaderboard requests of a 5-request burst?"""
from __future__ import annotations

import json

import numpy as np

from analysis_paths import TELE as D
rows = []
for jp in sorted(D.glob("*.json")):
    npz = jp.with_suffix(".npz")
    if not npz.exists():
        continue
    meta = json.loads(jp.read_text(encoding="utf-8"))
    t = np.asarray(np.load(npz)["t"], dtype=float)
    reqs = meta.get("requests", [])
    ev = [r["t"] for r in reqs if r["path"] == "/api/events" and r["method"] == "GET" and r["t"] > 20]
    lb = [r["t"] for r in reqs if r["path"] == "/api/leaderboard" and r["t"] > 20]
    poll = [r["t"] for r in reqs if r["path"] == "/api/telemetry-status" and r["t"] > 20]
    if not ev or len(t) < 50:
        continue
    dt = np.diff(t)
    for e in ev:
        p = min(poll, key=lambda x: abs(x - e)) if poll else float("nan")
        lbt = min(lb, key=lambda x: abs(x - e)) if lb else float("nan")
        cand = [(i, float(t[i]), float(dt[i])) for i in np.where(dt > 0.4)[0] if -1.0 <= t[i] - e <= 2.0]
        for i, a, g in cand:
            rows.append((jp.stem, e, e - p, lbt - e, a - e, (a + g) - e, g))
print("stem             t_events  events-poll  lb-events  look_before-events  look_after-events   gap")
for r in rows[:80]:
    print(f"{r[0]}  {r[1]:7.2f}   {r[2]:6.3f}      {r[3]:6.3f}     {r[4]:7.3f}          {r[5]:7.3f}        {r[6]:.3f}")
a = np.array([r[4] for r in rows])
b = np.array([r[5] for r in rows])
g = np.array([r[6] for r in rows])
print(f"\n{len(rows)} stalls with a preceding events request")
print(f"look before the gap, relative to the /api/events request: median {np.median(a):.3f} s, min {a.min():.3f}, max {a.max():.3f}")
print(f"look after the gap: median {np.median(b):.3f} s, min {b.min():.3f}, max {b.max():.3f}")
print(f"gap: median {np.median(g):.3f}, min {g.min():.3f}, max {g.max():.3f}")
