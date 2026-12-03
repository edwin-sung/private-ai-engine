"""Per-run summary of live batches: how each run ended, the first hit, the time at the last kilometres and the
opening-vault notes ("opening vault N wait/hold" and "side vault ... opening") the advisor logged.

usage: opening_batch_stats.py <stem_prefix> [<stem_prefix> ...]
"""
import glob
import json
import os
import sys

from analysis_paths import TELE  # noqa: E402

MARKS = (1470, 1478, 1479)

for prefix in sys.argv[1:]:
    paths = sorted(glob.glob(os.path.join(TELE, prefix + "*.json")))
    print(f"== {prefix}: {len(paths)} runs")
    for path in paths:
        stem = os.path.basename(path)[:-5]
        data = json.load(open(path, encoding="utf-8"))
        hud = [s for s in data["hud"] if s.get("run_time_s") is not None and s.get("distance_km") is not None]
        at = []
        for mark in MARKS:
            first = next((s["run_time_s"] for s in hud if s["distance_km"] >= mark), None)
            at.append("   -  " if first is None else f"{first:6.2f}")
        hit = next((b for a, b in zip(data["hud"], data["hud"][1:]) if a.get("spare_hits") is not None
                    and b.get("spare_hits") is not None and b["spare_hits"] < a["spare_hits"]), None)
        where = f"hit {hit['distance_km']:>6} km {hit['run_time_s']:6.2f} s" if hit else "no hit".ljust(24)
        events = data.get("events") or []
        opening = [e for e in events if "opening" in str(e.get("event", ""))]
        kinds = {}
        for e in opening:
            text = str(e["event"])
            kind = "jump" if "side vault" in text else text.split()[-1]
            kinds[kind] = kinds.get(kind, 0) + 1
        summary = " ".join(f"{k}x{v}" for k, v in sorted(kinds.items())) or "-"
        print(f"{stem} {str(data.get('reason')):10s} {where} at {'/'.join(map(str, MARKS))} km: {' '.join(at)}"
              f"  opening: {summary}")
