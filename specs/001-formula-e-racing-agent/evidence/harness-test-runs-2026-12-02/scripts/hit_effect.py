"""Effect of a hit on speed, surge chain and charge, from the HUD readings of the 40-run loop.

A hit is a drop of the HUD spare-hit count between two looks (see loop_hit_zones.py). For each hit this prints the
speed before it and the lowest speed within 1 s after it, the surge chain before and after, and the charge shortfall:
the fine charge reading 1.0 s after the hit minus the reading extrapolated from the straight line through the
readings 3.0-0.4 s before it. Hits within 4 s of another hit or of a strip pickup are skipped for the charge figure.
Usage: hit_effect.py [first_stem] [last_stem]
"""
import json
import os
import statistics
import sys

import numpy as np

from analysis_paths import TELE

BASE = str(TELE)
FIRST = sys.argv[1] if len(sys.argv) > 1 else "20261202T031100Z"
LAST = sys.argv[2] if len(sys.argv) > 2 else "20261202T051500Z"


def series(hud, key):
    """(run time, value) pairs, one per change of the HUD run time."""
    out, last_rt = [], None
    for state in hud:
        rt, value = state.get("run_time_s"), state.get(key)
        if rt is None or value is None or rt == last_rt:
            continue
        out.append((rt, value))
        last_rt = rt
    return out


def main():
    stems = sorted(f[:-5] for f in os.listdir(BASE) if f.endswith(".json") and FIRST <= f[:-5] <= LAST)
    speed_before, speed_min, chain_before, chain_after, shortfall = [], [], [], [], []
    for stem in stems:
        hud = json.load(open(os.path.join(BASE, stem + ".json"), encoding="utf-8"))["hud"]
        spare = [(i, s.get("spare_hits")) for i, s in enumerate(hud) if s.get("spare_hits") is not None]
        hit_idx = [b[0] for a, b in zip(spare, spare[1:]) if b[1] < a[1]]
        hit_rts = [hud[i].get("run_time_s") for i in hit_idx]
        charge = series(hud, "charge_fine_pct")
        for i, rt in zip(hit_idx, hit_rts):
            if rt is None:
                continue
            v0 = [s["velocity_kmh"] for s in hud[max(0, i - 5):i] if s.get("velocity_kmh") is not None]
            v1 = [s["velocity_kmh"] for s in hud[i:i + 9] if s.get("velocity_kmh") is not None]
            c0 = [s["chain"] for s in hud[max(0, i - 4):i] if s.get("chain") is not None]
            c1 = [s["chain"] for s in hud[i:i + 4] if s.get("chain") is not None]
            if v0 and v1:
                speed_before.append(statistics.median(v0))
                speed_min.append(min(v1))
            if c0 and c1:
                chain_before.append(max(c0))
                chain_after.append(min(c1))
            alone = all(abs(rt - other) > 4.0 for other in hit_rts if other is not None and other != rt)
            line = ""
            if alone:
                before = [(t, c) for t, c in charge if rt - 3.0 <= t <= rt - 0.4]
                after = [(t, c) for t, c in charge if t >= rt + 1.0]
                if len(before) >= 6 and after:
                    slope, intercept = np.polyfit([t for t, _ in before], [c for _, c in before], 1)
                    t_after, c_after = after[0]
                    short = c_after - (slope * t_after + intercept)
                    shortfall.append(short)
                    line = f"  charge shortfall at +{t_after - rt:.2f} s: {short:+.2f} (drain {slope:+.2f} %/s)"
            print(f"{stem} rt={rt:6.2f} speed {statistics.median(v0) if v0 else None} -> min {min(v1) if v1 else None}"
                  f"  chain {max(c0) if c0 else None} -> {min(c1) if c1 else None}{line}")
    print()
    print(f"hits {len(speed_before)}")
    print(f"speed before (median of looks) median {statistics.median(speed_before):.0f} km/h; "
          f"lowest within 1 s after: median {statistics.median(speed_min):.0f}, min {min(speed_min):.0f}, "
          f"max {max(speed_min):.0f}")
    print(f"chain before median {statistics.median(chain_before):.1f}, after median {statistics.median(chain_after):.1f}")
    if shortfall:
        ordered = sorted(shortfall)
        print(f"charge shortfall 1 s after an isolated hit: n={len(ordered)} median {statistics.median(ordered):+.2f} "
              f"quartiles {ordered[len(ordered) // 4]:+.2f} .. {ordered[3 * len(ordered) // 4]:+.2f} (percent points)")


if __name__ == "__main__":
    main()
