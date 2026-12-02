"""What the page requests at the end of a run, by outcome (finished / ended), for the runs of one day.

Usage: reg_evidence.py [stem_prefix]    (default 20261202)
A run's outcome comes from logs\\evaluation.csv: the row whose timestamp falls 0-260 s after the run's start stem.
"""
import csv
import datetime as dt
import json
import os
import sys
from collections import Counter

from analysis_paths import LOGS

PREFIX = sys.argv[1] if len(sys.argv) > 1 else "20261202"
TELE = os.path.join(LOGS, "telemetry")


def stem_time(stem):
    return dt.datetime.strptime(stem, "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc)


def main():
    stems = sorted(f[:-5] for f in os.listdir(TELE) if f.endswith(".json") and f.startswith(PREFIX))
    starts = {s: stem_time(s) for s in stems}
    outcome = {}
    with open(os.path.join(LOGS, "evaluation.csv"), encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            end = dt.datetime.fromisoformat(row["timestamp"])
            best = None
            for stem, start in starts.items():
                if 0 <= (end - start).total_seconds() <= 260 and (best is None or start > starts[best]):
                    best = stem
            if best is not None and best not in outcome:
                outcome[best] = (row["outcome"], float(row["distance_km"]), float(row["run_time_s"]))
    tally = Counter()
    gaps = []
    odd = []
    for stem in stems:
        kind = outcome.get(stem, ("unmatched", 0.0, 0.0))[0]
        requests = json.load(open(os.path.join(TELE, stem + ".json"), encoding="utf-8"))["requests"]
        starts_run = [r for r in requests if r["method"] == "POST" and r["path"] == "/api/runs/start"]
        tail = requests[-2:]
        ends_with_events = (
            len(tail) == 2
            and tail[0]["method"] == "GET" and tail[0]["path"] == "/data/full-charge-config.json"
            and tail[1]["method"] == "POST" and tail[1]["path"] == "/api/events"
        )
        events_posts = [r for r in requests if r["method"] == "POST" and r["path"] == "/api/events"]
        tally[(kind, "starts" if starts_run else "no start", "ends config+events" if ends_with_events else "other end")] += 1
        if ends_with_events:
            gaps.append(tail[1]["t"] - tail[0]["t"])
        else:
            odd.append((stem, kind, [f"{r['method']} {r['path']} @{r['t']:.1f}" for r in requests[-3:]],
                        len(events_posts)))
    for key, count in sorted(tally.items()):
        print(f"{count:3d}  {key[0]:<10} {key[1]:<9} {key[2]}")
    if gaps:
        gaps.sort()
        print(f"config fetch -> events POST: n={len(gaps)} min {gaps[0]:.3f} median {gaps[len(gaps) // 2]:.3f} "
              f"max {gaps[-1]:.3f} s")
    print(f"runs {len(stems)}  matched to evaluation.csv {len(outcome)}")
    print("runs not ending with config + events:")
    for stem, kind, last, n_events in odd:
        print(f"  {stem} {kind:<9} POST /api/events in run: {n_events}  last requests: {last}")


if __name__ == "__main__":
    main()
