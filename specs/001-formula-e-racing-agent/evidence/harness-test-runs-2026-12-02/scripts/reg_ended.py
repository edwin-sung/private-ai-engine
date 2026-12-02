"""Ended runs with and without a POST /api/events at the end: distance, run time, last requests.

Usage: reg_ended.py [stem_prefix]    (default 20261202)
"""
import csv
import datetime as dt
import json
import os
import sys

from analysis_paths import LOGS

PREFIX = sys.argv[1] if len(sys.argv) > 1 else "20261202"
TELE = os.path.join(LOGS, "telemetry")


def stem_time(stem):
    return dt.datetime.strptime(stem, "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc)


def main():
    stems = sorted(f[:-5] for f in os.listdir(TELE) if f.endswith(".json") and f.startswith(PREFIX))
    starts = {s: stem_time(s) for s in stems}
    rows = {}
    with open(os.path.join(LOGS, "evaluation.csv"), encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            end = dt.datetime.fromisoformat(row["timestamp"])
            best = None
            for stem, start in starts.items():
                if 0 <= (end - start).total_seconds() <= 260 and (best is None or start > starts[best]):
                    best = stem
            if best is not None and best not in rows:
                rows[best] = row
    print(f"{'stem':<18} {'outcome':<9} {'km':>7} {'time s':>7} {'POST events':>11} {'final cfg t':>11} {'hits?':>5}")
    for stem in stems:
        row = rows[stem]
        data = json.load(open(os.path.join(TELE, stem + ".json"), encoding="utf-8"))
        requests = data["requests"]
        posts = [r for r in requests if r["method"] == "POST" and r["path"] == "/api/events"]
        cfg = [r for r in requests if r["path"] == "/data/full-charge-config.json"]
        hud = data["hud"]
        last = next((h for h in reversed(hud) if h.get("distance_km") is not None), {})
        print(f"{stem:<18} {row['outcome']:<9} {float(row['distance_km']):7.1f} {float(row['run_time_s']):7.2f} "
              f"{len(posts):>11d} {(cfg[-1]['t'] if cfg else float('nan')):11.1f} "
              f"{'-' if last.get('spare_hits') is None else last['spare_hits']:>5}")


if __name__ == "__main__":
    main()
