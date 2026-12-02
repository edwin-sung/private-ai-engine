"""Hit rate of every jump key by the rule that sent it, and by the lead before the nearest object reaches the car.

Usage: jump_sites.py [stem_prefix] [out.json]
A jump is 'early-hit' if the HUD spare-hit count drops within 0.35 s after the look (the key was too late), and
'late-hit' if it drops 0.35-1.0 s after the look (landed on something).
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

PREFIX = sys.argv[1] if len(sys.argv) > 1 else "20261202"
OUT = sys.argv[2] if len(sys.argv) > 2 else None
import ferry_replay_new as fr  # noqa: E402  (it rewrites sys.argv, so the arguments are read first)

BASE = fr.ar.base


def hit_times(stem):
    data = json.load(open(os.path.join(BASE, stem + ".json"), encoding="utf-8"))
    t = np.load(os.path.join(BASE, stem + ".npz"), allow_pickle=True)["t"]
    hud = data["hud"]
    n = min(len(t), len(hud))
    out = []
    for j in range(1, n):
        a, b = hud[j - 1].get("spare_hits"), hud[j].get("spare_hits")
        if a is not None and b is not None and b < a:
            out.append(float(t[j]))
    return out


def main():
    stems = sorted(f[:-5] for f in os.listdir(BASE) if f.endswith(".json") and f.startswith(PREFIX))
    rows = []
    for k, stem in enumerate(stems):
        try:
            hits = hit_times(stem)
            for row in fr.replay_window(stem, 0.0, 400.0):
                if row["act"] != 3 or row["rec"] != 3:
                    continue
                now, lane, view, advisor = row["t"], row["lane"], row["view"], row["advisor"]
                if not 0 <= lane < len(view.lanes):
                    continue
                wins = [(en - now, lv - now) for en, lv in advisor.obstacles.windows(lane) if lv > now]
                enter = wins[0][0] if wins else None
                length = advisor.obstacles.length(lane)
                first = next((h - now for h in hits if -0.1 < h - now <= 1.0), None)
                rows.append({"stem": stem, "rt": row["rt"], "lane": lane, "site": row["chain"].split(" < ")[0],
                             "enter": enter, "length": float(length) if length is not None else None,
                             "hit": first, "press_delay": float(getattr(advisor, "press_delay_s", 0.0) or 0.0)})
        except (OSError, ValueError, KeyError) as error:
            print("skip", stem, error)
        if (k + 1) % 20 == 0:
            print(f"... {k + 1} runs", flush=True)
    if OUT:
        json.dump(rows, open(OUT, "w"))
    print(f"runs scanned: {len(stems)}  jump keys reproduced: {len(rows)}")
    sites = defaultdict(list)
    for r in rows:
        sites[r["site"]].append(r)
    print(f"{'site':<36} {'n':>4} {'early<=.35':>10} {'late.35-1':>10}")
    for site, items in sorted(sites.items(), key=lambda kv: -len(kv[1])):
        early = sum(1 for r in items if r["hit"] is not None and r["hit"] <= 0.35)
        late = sum(1 for r in items if r["hit"] is not None and r["hit"] > 0.35)
        print(f"{site:<36} {len(items):4d} {early:10d} {late:10d}")
    print()
    for site, items in sorted(sites.items(), key=lambda kv: -len(kv[1])):
        if len(items) < 8:
            continue
        print(site)
        for lo, hi in ((-9, 0.10), (0.10, 0.16), (0.16, 0.22), (0.22, 0.30), (0.30, 0.45), (0.45, 9)):
            sel = [r for r in items if r["enter"] is not None and lo <= r["enter"] < hi]
            if sel:
                early = sum(1 for r in sel if r["hit"] is not None and r["hit"] <= 0.35)
                late = sum(1 for r in sel if r["hit"] is not None and r["hit"] > 0.35)
                print(f"   enter lead [{lo:+.2f},{hi:.2f}) s: jumps {len(sel):3d}  early hits {early:3d}  late hits {late:3d}")


if __name__ == "__main__":
    main()
