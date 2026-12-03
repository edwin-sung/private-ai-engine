"""For every finished run of the given stem prefixes, the HUD run time at 1,479 km and at the last reading before the
result panel, and the gap between them, to turn a run closed at the 134 s stop into an estimated finish time.

usage: finish_gap.py <stem_prefix> [<stem_prefix> ...]
"""
import glob
import json
import os
import sys

from analysis_paths import TELE  # noqa: E402

rows = []
for prefix in sys.argv[1:]:
    for path in sorted(glob.glob(os.path.join(TELE, prefix + "*.json"))):
        data = json.load(open(path, encoding="utf-8"))
        if data.get("reason") != "finished":
            continue
        hud = [s for s in data["hud"] if s.get("run_time_s") is not None and s.get("distance_km") is not None]
        at = next((s["run_time_s"] for s in hud if s["distance_km"] >= 1479), None)
        going = [s for s in hud if not s.get("result_visible")]
        if at is None or not going:
            continue
        last = going[-1]["run_time_s"]
        rows.append((os.path.basename(path)[:-5], at, last, last - at))

rows.sort(key=lambda row: row[2])
for stem, at, last, gap in rows:
    print(f"{stem} 1479 km {at:6.2f} s  last {last:6.2f} s  gap {gap:4.2f} s")
gaps = sorted(row[3] for row in rows)
if gaps:
    print(f"{len(gaps)} finished runs: gap min {gaps[0]:.2f} median {gaps[len(gaps) // 2]:.2f} max {gaps[-1]:.2f} s")
