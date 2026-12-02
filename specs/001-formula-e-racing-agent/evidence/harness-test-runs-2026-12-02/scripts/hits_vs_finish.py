"""Hits per run (route position) against the outcome, for the telemetry stems at or after a start stem.

usage: hits_vs_finish.py [since_stem] [until_stem]
A hit is a drop in the HUD's spare_hits. A run is `finished` if the last HUD distance reached 1,479.5 km.
"""
import json
import sys

from analysis_paths import TELE

DOVER_KM = 1240.0
since = sys.argv[1] if len(sys.argv) > 1 else "20261202T031100Z"
until = sys.argv[2] if len(sys.argv) > 2 else "99999999T999999Z"


def hits_of(hud):
    hits, last = [], None
    for step in hud:
        spare = step.get("spare_hits")
        if spare is not None and last is not None and spare < last:
            hits.append((step.get("distance_km"), step.get("run_time_s")))
        if spare is not None:
            last = spare
    return hits


def main():
    rows = []
    for path in sorted(TELE.glob("*.json")):
        stem = path.stem
        if not since <= stem <= until:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        hud = [h for h in data["hud"] if h.get("distance_km") is not None]
        if not hud:
            continue
        end = hud[-1]
        hits = hits_of(data["hud"])
        rows.append((stem, end["distance_km"] >= 1479.5, end["distance_km"], end.get("run_time_s"), hits))
    print(f"{'stem':<18}{'result':<10}{'km':>8}{'time':>8}  hits (km @ run time s)")
    for stem, finished, km, time_s, hits in rows:
        print(f"{stem:<18}{'finished' if finished else 'ended':<10}{km:>8.1f}{time_s or 0:>8.2f}  "
              f"{', '.join(f'{h[0]:.0f}@{h[1]:.1f}' for h in hits) if hits else '-'}")
    finished = [r for r in rows if r[1]]
    ended = [r for r in rows if not r[1]]

    def after(row):
        return [h[0] for h in row[4] if h[0] >= DOVER_KM]

    print()
    print(f"{len(rows)} runs: {len(finished)} finished, {len(ended)} ended")
    print(f"finished with no hit at all: {sum(not r[4] for r in finished)}; "
          f"finished with a hit after {DOVER_KM:.0f} km: {sum(bool(after(r)) for r in finished)} "
          f"(hits after: {[after(r) for r in finished if after(r)]})")
    print(f"ended with no hit after {DOVER_KM:.0f} km: {sum(not after(r) for r in ended)} of {len(ended)}; "
          f"ended with no hit at all: {sum(not r[4] for r in ended)}")
    for label, group in (("no hit", [r for r in rows if not r[4]]), ("1 hit", [r for r in rows if len(r[4]) == 1]),
                         ("2 hits", [r for r in rows if len(r[4]) == 2]), ("3+ hits", [r for r in rows if len(r[4]) >= 3])):
        print(f"  {label}: {sum(r[1] for r in group)} of {len(group)} finished")


if __name__ == "__main__":
    main()
