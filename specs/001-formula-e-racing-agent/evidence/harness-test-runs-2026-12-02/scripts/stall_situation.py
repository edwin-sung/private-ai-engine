"""For each stall that follows an /api/events burst: the car's situation at the look before the stall and any hit."""
from __future__ import annotations

import json
import sys

import numpy as np

only = sys.argv[1] if len(sys.argv) > 1 else "20261202T"
from analysis_paths import TELE as D  # noqa: E402
import ferry_replay_new as fr  # noqa: E402  (it rewrites sys.argv, so the argument is read first)

out = []
for jp in sorted(D.glob(only + "*.json")):
    npz = np.load(jp.with_suffix(".npz"), allow_pickle=True)
    t = np.asarray(npz["t"], float)
    meta = json.loads(jp.read_text(encoding="utf-8"))
    hud = meta["hud"]
    ev = [r["t"] for r in meta["requests"] if r["path"] == "/api/events" and r["method"] == "GET" and r["t"] > 20]
    if not ev:
        continue
    dt = np.diff(t)
    for e in ev:
        idx = [i for i in np.where(dt > 0.4)[0] if 0 <= t[i] - e <= 1.5]
        if not idx:
            continue
        i0 = int(idx[0])
        rt0 = hud[i0].get("run_time_s")
        if rt0 is None:
            continue
        hits = [float(t[j]) for j in range(1, len(t)) if hud[j].get("spare_hits") is not None
                and hud[j - 1].get("spare_hits") is not None and hud[j]["spare_hits"] < hud[j - 1]["spare_hits"]]
        hit_after = [h - float(t[i0 + 1]) for h in hits if float(t[i0]) - 0.5 <= h <= float(t[i0 + 1]) + 3.0]
        rows = list(fr.replay_window(jp.stem, rt0 - 2.0, rt0 + 2.5))
        before = [r for r in rows if r["i"] == i0]
        if not before:
            continue
        r = before[0]
        now, adv, view = r["t"], r["advisor"], r["view"]
        lane = r["lane"]
        wins = {}
        for k in range(len(view.lanes)):
            wins[k] = [(round(en - now, 2), round(lv - now, 2)) for en, lv in adv.obstacles.windows(k)
                       if lv > now - 0.25 and en < now + 1.6]
        keys = [(round(float(t[j]) - now, 2), fr.NAMES[int(npz["action"][j])]) for j in range(max(0, i0 - 8), min(len(t), i0 + 6))
                if int(npz["action"][j]) != 0]
        out.append(dict(stem=jp.stem, e=e, i0=i0, t0=now, rt=rt0, gap=float(dt[i0]), lane=lane, sc=r["sc"],
                        wins=wins, keys=keys, hit_after=hit_after,
                        scroll_after=[float(npz['scroll_px_s'][j]) for j in range(i0, min(len(t), i0 + 4))]))

for o in out:
    print(f"{o['stem']} t={o['t0']:.2f} rt={o['rt']:.2f} gap={o['gap']:.2f} lane={o['lane']} sc={o['sc']:.0f}"
          f"  hit_after_stall_end={['%.2f' % h for h in o['hit_after']]}")
    for k, w in o["wins"].items():
        mark = "*" if k == o["lane"] else " "
        print(f"   {mark}L{k} {w}")
    print(f"    keys(rel to look): {o['keys']}")
print(len(out), "stalls;", sum(1 for o in out if o["hit_after"]), "with a hit within -0.5..+3 s of the stall")
