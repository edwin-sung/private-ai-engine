"""Hits of the 40-run loop (stems 20261202T0311.. to 20261202T0515) by HUD run-time zone.

A hit is a drop of the HUD spare-hit count between two looks; its time is the HUD run time of the later look, so the
true hit is up to one look (about 0.12 s, HUD clock steps 0.25 s) earlier.
Usage: loop_hit_zones.py [first_stem] [last_stem]
"""
import json
import os
import sys

from analysis_paths import TELE

BASE = str(TELE)
FIRST = sys.argv[1] if len(sys.argv) > 1 else "20261202T031100Z"
LAST = sys.argv[2] if len(sys.argv) > 2 else "20261202T051500Z"

ZONES = [
    (0.0, 70.6, "early, before Calais (< 1,195 km)"),
    (70.6, 77.9, "Calais city stop, crawl"),
    (77.9, 79.6, "Calais boarding"),
    (79.6, 83.7, "ferry, before the crossing"),
    (83.7, 89.0, "ferry crossing"),
    (89.0, 96.0, "Dover exit"),
    (96.0, 114.0, "road, 96-114 s"),
    (114.0, 123.0, "114-123 s (the ~120 s page stall)"),
    (123.0, 130.8, "road, 123-130.8 s"),
    (130.8, 999.0, "final stretch"),
]


def hits_of(stem):
    data = json.load(open(os.path.join(BASE, stem + ".json"), encoding="utf-8"))
    out = []
    previous = None
    for state in data["hud"]:
        spare = state.get("spare_hits")
        if spare is None:
            continue
        if previous is not None and spare < previous:
            out.append((state.get("run_time_s"), state.get("distance_km"), previous - spare))
        previous = spare
    return out


def main():
    stems = sorted(f[:-5] for f in os.listdir(BASE) if f.endswith(".json") and FIRST <= f[:-5] <= LAST)
    zone_hits = {z[2]: [] for z in ZONES}
    total = 0
    runs_with = 0
    for stem in stems:
        hits = hits_of(stem)
        total += sum(h[2] for h in hits)
        runs_with += bool(hits)
        label = " ".join(f"{h[0]:.2f}s/{h[1]:.0f}km" + (f"x{h[2]}" if h[2] > 1 else "") for h in hits if h[0] is not None)
        print(f"{stem} hits={sum(h[2] for h in hits)}  {label}")
        for rt, km, n in hits:
            if rt is None:
                continue
            for lo, hi, name in ZONES:
                if lo <= rt < hi:
                    zone_hits[name].append((stem, rt, km, n))
                    break
    print()
    print(f"runs {len(stems)}  runs with a hit {runs_with}  hits {total}")
    print(f"{'zone':<40} {'hits':>5} {'runs':>5}")
    for lo, hi, name in ZONES:
        rows = zone_hits[name]
        print(f"{name:<40} {sum(r[3] for r in rows):5d} {len({r[0] for r in rows}):5d}   [{lo:g}, {hi:g}) s")


if __name__ == "__main__":
    main()
