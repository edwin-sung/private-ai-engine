"""Lane agreement of strips at the same route position between pairs of runs.

usage: layout_lanes.py <tolerance_km> <stem> [stem ...]
A strip in one run is matched to the nearest strip (by HUD distance) of another run within the tolerance. If the
layout were fixed the lanes would agree on every match; independent random lanes agree on a third of them.
"""
import itertools
import sys

import numpy as np

from layout_compare import advisor_strips

tolerance = float(sys.argv[1])
stems = sys.argv[2:]
strips = {stem: advisor_strips(stem) for stem in stems}
for stem in stems:
    print(f"{stem}: {len(strips[stem])} strips, last at {strips[stem][-1][2]:.0f} km")

same = total = 0
offsets = []
for a, b in itertools.combinations(stems, 2):
    kms_b = np.array([s[2] for s in strips[b]])
    if not len(kms_b):
        continue
    for rt, lane, km in strips[a]:
        j = int(np.argmin(np.abs(kms_b - km)))
        if abs(kms_b[j] - km) <= tolerance:
            total += 1
            same += lane == strips[b][j][1]
            offsets.append(kms_b[j] - km)
print(f"\nmatched strip pairs within {tolerance:g} km: {total}; same lane {same} ({100 * same / max(1, total):.1f} %)")
if offsets:
    print(f"position offset of matched pairs: median {np.median(np.abs(offsets)):.2f} km, "
          f"p90 {np.percentile(np.abs(offsets), 90):.2f} km")
