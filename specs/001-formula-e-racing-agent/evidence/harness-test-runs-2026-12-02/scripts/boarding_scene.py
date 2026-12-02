"""Boarding scene across all recordings: which object does each hit belong to? (version 2, reference look)

Boat and crate come from the first look at HUD 77.75 s or later (0.5 s before the boat edge); hits are attributed with
the windows the tracker had at the look just before the contact. Output: JSON, one record per run.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

PREFIX = sys.argv[1] if len(sys.argv) > 1 else ""
OUT_ARG = sys.argv[2] if len(sys.argv) > 2 else None
from analysis_paths import OUT as OUT_DIR, TELE as D  # noqa: E402
import ferry_replay_new as fr  # noqa: E402  (it rewrites sys.argv, so the arguments are read first)

OUT = Path(OUT_ARG) if OUT_ARG else OUT_DIR / "boarding_all.json"
RISE, LAND = 0.14, 0.57  # a jump key at tk: the car is clear of the ground from tk + RISE to tk + LAND

records = []
t_start = time.time()
stems = sorted(p.stem for p in D.glob(PREFIX + "*.json"))
for n, stem in enumerate(stems):
    try:
        meta = json.loads((D / f"{stem}.json").read_text(encoding="utf-8"))
        hud = meta["hud"]
        rts = [h.get("run_time_s") for h in hud]
        if not any(r is not None and r >= 79.0 for r in rts):
            continue
        npz = np.load(D / f"{stem}.npz", allow_pickle=True)
        t = np.asarray(npz["t"], float)
        lane = np.asarray(npz["player_lane"], int)
        looks = []  # (now, rt, [(lane, enter, leave)])
        for r in fr.replay_window(stem, 76.0, 80.6):
            adv, now = r["advisor"], r["t"]
            ws = []
            for k in range(3):
                for en, lv in adv.obstacles.windows(k):
                    if lv > now - 0.3 and en < now + 3.0:
                        ws.append((k, en, lv))
            looks.append((now, r["rt"], ws))
        cands = []  # (distance of the look from the target of 0.45 s before the edge, look, window)
        for lk in looks:
            now_, rt_, ws_ = lk
            off_ = now_ - rt_
            for w in ws_:
                lead = w[1] - now_
                if w[2] - w[1] >= 0.33 and 77.6 <= w[1] - off_ <= 79.6 and 0.1 <= lead <= 1.3:
                    cands.append((abs(lead - 0.45) if lead >= 0.2 else 1.0 + (0.2 - lead), lk, w))
        if not cands:
            records.append(dict(stem=stem, boat=None))
            continue
        earliest = min(c[2][1] - (c[1][0] - c[1][1]) for c in cands)
        cands = [c for c in cands if c[2][1] - (c[1][0] - c[1][1]) <= earliest + 0.35]
        _, ref, boatw = min(cands, key=lambda c: c[0])
        now0, rt0, ws0 = ref
        offset = now0 - rt0
        bk, ben, blv = boatw
        crates = [w for w in ws0 if w[0] == bk and ben + 0.1 <= w[1] <= ben + 0.9 and w[2] - w[1] <= 0.32]
        crate = min(crates, key=lambda w: w[1]) if crates else None
        keys = [(e["t"], e["event"].replace("key ", "")) for e in meta["events"] if e["event"].startswith("key ")]
        jumps = [tk for tk, name in keys if name == "JUMP"]

        def lane_at(tt: float) -> int:
            i = int(np.searchsorted(t, tt))
            return int(lane[min(max(i, 0), len(lane) - 1)])

        def in_air(tt: float) -> bool:
            return any(tk + RISE <= tt <= tk + LAND for tk in jumps)

        def presence(w: tuple) -> dict:
            ground = air = 0.0
            for tt in np.arange(w[1], w[2], 0.02):
                if lane_at(tt) == w[0]:
                    if in_air(tt):
                        air += 0.02
                    else:
                        ground += 0.02
            return dict(ground=round(ground, 2), air=round(air, 2), length=round(w[2] - w[1], 2))

        rec = dict(
            stem=stem,
            boat=dict(lane=bk, rt=round(ben - offset, 2), **presence((bk, ben, blv))),
            crate=None if crate is None else dict(lane=crate[0], rel=round(crate[1] - ben, 2),
                                                  **presence(crate)),
            lane_at_boat=lane_at(ben),
            keys=[(round(tk - ben, 2), name) for tk, name in keys if ben - 1.2 <= tk <= ben + 1.4],
            hits=[],
        )
        for j in range(1, len(t)):
            a, b = hud[j - 1].get("spare_hits"), hud[j].get("spare_hits")
            if a is None or b is None or b >= a or not (ben - 0.5 <= t[j] <= ben + 1.6):
                continue
            ta, tb = float(t[j - 1]), float(t[j])
            before = [lk for lk in looks if lk[0] <= ta + 0.001]
            ws = before[-1][2] if before else []
            la, lb = lane_at(ta), lane_at(tb)
            near = [dict(lane=k, enter=round(en - ben, 2), leave=round(lv - ben, 2))
                    for k, en, lv in ws if en - 0.06 <= tb and lv + 0.06 >= ta and k in (la, lb)]
            rec["hits"].append(dict(a=round(ta - ben, 2), b=round(tb - ben, 2), lane_a=la, lane_b=lb,
                                    air_a=in_air(ta), air_b=in_air(tb), objects=near))
        records.append(rec)
    except Exception as exc:  # keep going; note the run
        records.append(dict(stem=stem, error=repr(exc)))
    if (n + 1) % 25 == 0:
        print(f"{n + 1}/{len(stems)} {time.time() - t_start:.0f}s", flush=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(records, indent=1), encoding="utf-8")
seen = [r for r in records if r.get("boat")]
print(f"recordings {len(stems)}; boat found: {len(seen)}; no boat at the reference look: "
      f"{sum(1 for r in records if 'boat' in r and not r['boat'])}; errors {sum(1 for r in records if 'error' in r)}")
