"""For every 2 Dec run that reached the Calais boarding at speed, list what the advisor did about the boat.

Usage: ferry_chains.py [stem_prefix]
Per run: the car's lane and the boat's lane at the first look that shows a long object (>=30 px) in 76.5-78.3 s,
the replayed keys 76.5-78.9 s with their call chains, and the boarding hit time (first spare-hit drop 78.1-79.6 s).
"""
import json
import os
import sys

import numpy as np

PREFIX = sys.argv[1] if len(sys.argv) > 1 else "20261202"

import ferry_replay_new as fr  # noqa: E402  (rewrites sys.argv, so the prefix is read first)

BASE = fr.ar.base
NAMES = fr.NAMES


def boarding_status(stem):
    """(reached, hit_rt): reached = passed 80 s at 300 km/h or more at 77 s; hit_rt = first spare-hit drop 78.1-79.6 s."""
    data = json.load(open(os.path.join(BASE, stem + ".json"), encoding="utf-8"))
    hud = data["hud"]
    rts = np.array([h.get("run_time_s") if h.get("run_time_s") is not None else np.nan for h in hud], dtype=float)
    kmh = np.array([h.get("velocity_kmh") if h.get("velocity_kmh") is not None else np.nan for h in hud], dtype=float)
    if len(hud) < 300 or not np.isfinite(rts).any() or np.nanmax(rts) < 80.0:
        return False, None
    if not kmh[int(np.nanargmin(np.abs(rts - 77.0)))] >= 300:
        return False, None
    for j in range(1, len(hud)):
        a, b = hud[j - 1].get("spare_hits"), hud[j].get("spare_hits")
        if a is not None and b is not None and b < a and rts[j] == rts[j] and 78.1 <= rts[j] <= 79.6:
            return True, float(rts[j])
    return True, None


def main():
    stems = sorted(f[:-5] for f in os.listdir(BASE) if f.endswith(".json") and f.startswith(PREFIX))
    for stem in stems:
        try:
            reached, hit = boarding_status(stem)
        except (OSError, ValueError):
            continue
        if not reached:
            continue
        first = None
        keys = []
        for row in fr.replay_window(stem, 76.5, 78.9):
            view = row["view"]
            if first is None and 76.5 <= row["rt"] <= 78.3:
                for k, ln in enumerate(view.lanes):
                    if any(length >= 30 for _, length in ln.obstacles):
                        first = (row["rt"], row["lane"], k)
                        break
            if row["act"] != 0:
                keys.append(f"{NAMES[row['act']]}@{row['rt']:.2f}{'' if row['act'] == row['rec'] else '(!rec ' + NAMES[row['rec']] + ')'}"
                            f" [{row['chain']}]")
        head = "none" if first is None else f"rt {first[0]:.2f} car L{first[1]} boat L{first[2]}"
        print(f"{stem} hit={hit} first_long_object: {head}")
        for k in keys:
            print(f"      {k}")


if __name__ == "__main__":
    main()
