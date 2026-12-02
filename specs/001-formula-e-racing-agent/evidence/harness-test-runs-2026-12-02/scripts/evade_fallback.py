"""Outcome of every last-resort jump (_evade@1554) against the lead before the nearest object reaches the car.

Usage: evade_fallback.py [stem_prefix]
A jump 'hits' if the HUD spare-hit count drops within 1.2 s after the look. Lead = tracker window enter - look time.
"""
import json
import os
import sys

import numpy as np

PREFIX = sys.argv[1] if len(sys.argv) > 1 else "20261202"

import ferry_replay_new as fr  # noqa: E402  (rewrites sys.argv, so the prefix is read first)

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
    for stem in stems:
        try:
            hits = hit_times(stem)
            for row in fr.replay_window(stem, 0.0, 400.0):
                if row["act"] != 3 or not row["chain"].startswith("_evade@1554"):
                    continue
                now, lane, view, advisor = row["t"], row["lane"], row["view"], row["advisor"]
                if not 0 <= lane < len(view.lanes):
                    continue
                obs = view.lanes[lane].obstacles
                length = obs[0][1] if obs else None
                wins = [(en - now, lv - now) for en, lv in advisor.obstacles.windows(lane) if lv > now]
                enter = wins[0][0] if wins else None
                hit = next((h - now for h in hits if 0.0 < h - now <= 1.2), None)
                rows.append((stem, row["rt"], lane, length, enter, hit))
        except (OSError, ValueError, KeyError):
            continue
    print(f"runs scanned: {len(stems)}  last-resort jumps: {len(rows)}")
    print(f"{'stem':<18} {'rt':>6} {'lane':>4} {'len px':>6} {'enter s':>8} {'hit after s':>11}")
    for stem, rt, lane, length, enter, hit in rows:
        print(f"{stem:<18} {rt:6.2f} {lane:4d} {'-' if length is None else round(length):>6} "
              f"{'-' if enter is None else format(enter, '.2f'):>8} {'-' if hit is None else format(hit, '.2f'):>11}")
    print()
    bins = [(-9, 0.15), (0.15, 0.25), (0.25, 0.35), (0.35, 9)]
    for lo, hi in bins:
        sel = [r for r in rows if r[4] is not None and lo <= r[4] < hi]
        print(f"enter lead [{lo:+.2f}, {hi:.2f}) s: jumps {len(sel):3d}  hits {sum(r[5] is not None for r in sel):3d}")
    long_ = [r for r in rows if r[3] is not None and r[3] >= 30]
    short = [r for r in rows if r[3] is not None and r[3] < 30]
    print(f"object >= 30 px: jumps {len(long_)} hits {sum(r[5] is not None for r in long_)}; "
          f"< 30 px: jumps {len(short)} hits {sum(r[5] is not None for r in short)}")


if __name__ == "__main__":
    main()
