"""Wall-clock look time minus HUD run time, per run: a constant offset is a late start of the race clock, a rise during
the run is a stall of the page (the looks go on, the game clock does not).

usage: wall_offset.py <stem_prefix> [<stem_prefix> ...]
For each run: the offset at the 21st reading and at the last one, the largest rise within 5 s of HUD time, and every
rise of more than 0.3 s between two readings in a row.
"""
import glob
import json
import os
import sys

import numpy as np

from analysis_paths import TELE  # noqa: E402

for prefix in sys.argv[1:]:
    for path in sorted(glob.glob(os.path.join(TELE, prefix + "*.json"))):
        stem = os.path.basename(path)[:-5]
        data = json.load(open(path, encoding="utf-8"))
        t = np.load(path[:-5] + ".npz", allow_pickle=True)["t"]
        hud = data["hud"]
        n = min(len(t), len(hud))
        offs = [(hud[i]["run_time_s"], float(t[i]) - hud[i]["run_time_s"]) for i in range(n) if hud[i].get("run_time_s")]
        if not offs:
            continue
        rise, span, j = 0.0, None, 0
        for i in range(len(offs)):
            while offs[i][0] - offs[j][0] > 5:
                j += 1
            if offs[i][1] - offs[j][1] > rise:
                rise, span = offs[i][1] - offs[j][1], (offs[j][0], offs[i][0])
        steps = [(a[0], b[0], b[1] - a[1]) for a, b in zip(offs, offs[1:]) if b[1] - a[1] > 0.3]
        where = "-" if span is None else f"{span[0]:.2f}-{span[1]:.2f}"
        jumps = ", ".join(f"{a:.2f}->{b:.2f} +{d:.2f}" for a, b, d in steps) or "-"
        print(f"{stem} {str(data.get('reason')):10s} offset start {offs[min(20, len(offs) - 1)][1]:5.2f} "
              f"end {offs[-1][1]:5.2f} (hud {offs[-1][0]:6.2f})  max 5 s rise {rise:.2f} over {where}  steps: {jumps}")
