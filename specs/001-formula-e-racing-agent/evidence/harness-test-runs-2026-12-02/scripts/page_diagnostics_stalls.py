"""Page long tasks against look-loop stalls, in the runs recorded with --page-diagnostics.

Usage: page_diagnostics_stalls.py [stem_prefix] [first_stem]
A stall is a step between two looks over 0.4 s; a long task is one of 0.3 s or more in the page's own timing entries.
For every telemetry file with a `page` record (and a stem of first_stem or later, if given) it lists the stalls, the
long tasks inside the run, which long task overlaps each stall and which page request finished just before that task
began. Times are recorder seconds. It reads the telemetry only.
"""
from __future__ import annotations

import json
import sys
from collections import Counter

import numpy as np

from analysis_paths import TELE

PREFIX = sys.argv[1] if len(sys.argv) > 1 else ""
FIRST = sys.argv[2] if len(sys.argv) > 2 else ""
STALL_S, LONG_S, JOIN_S = 0.4, 0.3, 0.1

rows = []
for jp in sorted(TELE.glob(PREFIX + "*.json")):
    if jp.stem < FIRST or not jp.with_suffix(".npz").exists():
        continue
    meta = json.loads(jp.read_text(encoding="utf-8"))
    page = meta.get("page")
    if not page:
        continue
    t = np.asarray(np.load(jp.with_suffix(".npz"))["t"], dtype=float)
    dt = np.diff(t)
    stalls = [(float(t[i]), float(t[i + 1]), float(dt[i])) for i in np.where(dt > STALL_S)[0]]
    longs = [(s, d) for s, d in page["long_tasks"] if d >= LONG_S and t[0] <= s <= t[-1]]
    pairs = []
    for a, b, gap in stalls:
        hit = [(s, d) for s, d in longs if s <= b and s + d >= a]
        task = max(hit, key=lambda x: x[1]) if hit else None
        before = None
        if task:
            near = [r for r in page["resources"] if abs(r[1] - task[0]) <= JOIN_S]
            before = min(near, key=lambda r: abs(r[1] - task[0])) if near else None
        pairs.append((a, b, gap, task, before))
    rows.append(dict(stem=jp.stem, stalls=stalls, longs=longs, pairs=pairs, resources=page["resources"]))

print(f"{len(rows)} runs with a page record")
for row in rows:
    print(f"\n{row['stem']}: {len(row['stalls'])} stalls, {len(row['longs'])} long tasks of {LONG_S} s or more")
    for a, b, gap, task, before in row["pairs"]:
        if task is None:
            print(f"  stall {a:7.2f}-{b:7.2f} gap {gap:.3f}: no long task overlaps it")
            continue
        end = "no request finished within %.1f s" % JOIN_S if before is None else (
            f"after {before[2]} {before[4]} finished at {before[1]:.3f} (fetch took {before[1] - before[0]:.2f} s, "
            f"task began {task[0] - before[1]:+.3f} s later)")
        print(f"  stall {a:7.2f}-{b:7.2f} gap {gap:.3f}: long task {task[0]:.3f} for {task[1]:.3f} s, {end}")
    for s, d in row["longs"]:
        if not any(p[3] is not None and p[3][0] == s for p in row["pairs"]):
            print(f"  long task {s:7.2f} for {d:.3f} s overlaps no stall")

stalls = [p for r in rows for p in r["pairs"]]
matched = [p for p in stalls if p[3]]
orphans = [(r["stem"], s, d) for r in rows for s, d in r["longs"]
           if not any(p[3] is not None and p[3][0] == s for p in r["pairs"])]
print(f"\nstalls {len(stalls)}; with an overlapping long task {len(matched)}; without {len(stalls) - len(matched)}")
print(f"long tasks of {LONG_S} s or more inside runs without a stall: {len(orphans)}")
if matched:
    durations = np.array([p[3][1] for p in matched])
    gaps = np.array([p[2] for p in matched])
    print(f"matched long task duration: median {np.median(durations):.3f} s, min {durations.min():.3f}, "
          f"max {durations.max():.3f}; stall gap median {np.median(gaps):.3f}")
    kinds = Counter(p[4][4] if p[4] else "(no request within %.1f s)" % JOIN_S for p in matched)
    print("request that finished just before the long task:", dict(kinds.most_common()))
    lag = [p[3][0] - p[4][1] for p in matched if p[4]]
    if lag:
        print(f"long task start minus the end of that request: median {np.median(lag):+.3f} s, "
              f"min {min(lag):+.3f}, max {max(lag):+.3f}")
board = [r[1] - r[0] for row in rows for r in row["resources"] if r[4] == "/api/leaderboard"]
if board:
    board = np.array(board)
    print(f"/api/leaderboard fetches {len(board)}: duration median {np.median(board):.2f} s, "
          f"90th percentile {np.percentile(board, 90):.2f}, max {board.max():.2f}")
