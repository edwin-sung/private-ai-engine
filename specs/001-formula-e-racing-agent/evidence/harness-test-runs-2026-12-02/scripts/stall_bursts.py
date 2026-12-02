"""For each recording: recorder-to-HUD offset, and what the burst near HUD 60 s / 120 s looks like (3 or 5 requests)."""
from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np

from analysis_paths import TELE as D


def bursts_of(reqs):
    out = []
    for r in sorted(reqs, key=lambda r: r["t"]):
        if out and r["t"] - out[-1][-1]["t"] <= 1.0:
            out[-1].append(r)
        else:
            out.append([r])
    return out


rows = []
for jp in sorted(D.glob("*.json")):
    npz = jp.with_suffix(".npz")
    if not npz.exists():
        continue
    try:
        meta = json.loads(jp.read_text(encoding="utf-8"))
        t = np.asarray(np.load(npz)["t"], dtype=float)
    except Exception:  # noqa: BLE001
        continue
    hud = meta.get("hud", [])
    if len(t) < 50 or len(hud) != len(t):
        continue
    rs = np.array([np.nan if h.get("run_time_s") is None else float(h["run_time_s"]) for h in hud])
    ok = np.isfinite(rs) & (rs > 1.0)
    if ok.sum() < 20:
        continue
    # offset = recorder time - HUD run time, median over the first 40 valid looks after 1 s of run time
    sel = np.where(ok)[0][:40]
    off = float(np.median(t[sel] - rs[sel]))
    last_run = float(np.nanmax(rs))
    dt = np.diff(t)
    stalls = [(float(t[i]), float(dt[i])) for i in np.where(dt > 0.4)[0]]
    marks = {}
    for b in bursts_of(meta.get("requests", [])):
        k = b[0]["t"]
        for mark in (60, 120):
            if abs((k - off) - mark) < 4.0:
                paths = sorted({r["path"] for r in b})
                marks[mark] = (len(b), k - off, paths)
    rows.append(dict(stem=jp.stem, off=off, last_run=last_run, reason=meta.get("reason"), marks=marks,
                     stalls=stalls, n=len(t)))

print(len(rows), "recordings with a HUD clock")
print()
print("offset (recorder t - HUD run time) distribution by day:")
by_day = defaultdict(list)
for r in rows:
    by_day[r["stem"][:8]].append(r["off"])
for day, v in sorted(by_day.items()):
    v = np.array(v)
    print(f"  {day}: n={len(v):3d} median {np.median(v):5.2f}  min {v.min():5.2f}  max {v.max():5.2f}")
print()
for mark in (60, 120):
    c = Counter()
    for r in rows:
        if r["last_run"] < mark + 3:
            continue
        m = r["marks"].get(mark)
        c[(r["stem"][:8] >= "20261201", m[0] if m else 0)] += 1
    print(f"runs reaching HUD {mark + 3} s -> (on/after 1 Dec?, burst size at the mark): {dict(sorted(c.items()))}")
print()
print("2 Dec runs reaching HUD 63 s: stem, offset, size of burst at 60 s, stalled near it, reason")
for r in rows:
    if r["stem"][:8] != "20261202" or r["last_run"] < 63:
        continue
    m = r["marks"].get(60)
    tt = (m[1] + r["off"]) if m else None
    near = [(a, g) for a, g in r["stalls"] if tt is not None and -1.0 <= a - tt <= 1.5]
    print(f"  {r['stem']} off {r['off']:5.2f} burst60 {m[0] if m else '-'} stalled {bool(near)!s:5} "
          f"reason {r['reason']} last_run {r['last_run']:.1f}")
