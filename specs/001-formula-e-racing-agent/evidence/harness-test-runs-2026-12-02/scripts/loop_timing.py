"""Look-loop timing per run of the 40-run loop, grouped in tens: is the later part of the loop slower?

For each run: number of looks, median and 95th percentile of the step between looks (s), number of gaps over 0.4 s
(stalls) and number of gaps of 0.25-0.4 s. Then the same per group of ten consecutive runs, with the finished count.
Usage: loop_timing.py [first_stem] [last_stem]
"""
import csv
import datetime as dt
import os
import statistics
import sys

import numpy as np

from analysis_paths import LOGS

BASE = os.path.join(LOGS, "telemetry")
FIRST = sys.argv[1] if len(sys.argv) > 1 else "20261202T031100Z"
LAST = sys.argv[2] if len(sys.argv) > 2 else "20261202T051500Z"


def stem_time(stem):
    return dt.datetime.strptime(stem, "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc)


def outcomes(stems):
    starts = {s: stem_time(s) for s in stems}
    found = {}
    with open(os.path.join(LOGS, "evaluation.csv"), encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            end = dt.datetime.fromisoformat(row["timestamp"])
            best = None
            for stem, start in starts.items():
                if 0 <= (end - start).total_seconds() <= 260 and (best is None or start > starts[best]):
                    best = stem
            if best is not None and best not in found:
                found[best] = row["outcome"]
    return found


def main():
    stems = sorted(f[:-4] for f in os.listdir(BASE) if f.endswith(".npz") and FIRST <= f[:-4] <= LAST)
    result = outcomes(stems)
    rows = []
    for stem in stems:
        t = np.load(os.path.join(BASE, stem + ".npz"))["t"]
        dts = np.diff(t)
        rows.append({
            "stem": stem, "looks": len(t), "median": float(np.median(dts)), "p95": float(np.percentile(dts, 95)),
            "stalls": int((dts > 0.4).sum()), "slow": int(((dts > 0.25) & (dts <= 0.4)).sum()),
            "outcome": result.get(stem, "?"),
        })
        r = rows[-1]
        print(f"{stem} {r['outcome']:<9} looks {r['looks']:5d} median {r['median']:.3f} p95 {r['p95']:.3f} "
              f"stalls {r['stalls']} slow(0.25-0.4) {r['slow']}")
    print()
    for lo in range(0, len(rows), 10):
        group = rows[lo:lo + 10]
        finished = sum(r["outcome"] == "finished" for r in group)
        print(f"runs {lo + 1:2d}-{lo + len(group):2d} ({group[0]['stem'][9:15]}-{group[-1]['stem'][9:15]}): "
              f"finished {finished}/{len(group)}  median step {statistics.median(r['median'] for r in group):.3f} s  "
              f"p95 step {statistics.median(r['p95'] for r in group):.3f} s  "
              f"stalls/run {sum(r['stalls'] for r in group) / len(group):.2f}  "
              f"slow steps/run {sum(r['slow'] for r in group) / len(group):.1f}")


if __name__ == "__main__":
    main()
