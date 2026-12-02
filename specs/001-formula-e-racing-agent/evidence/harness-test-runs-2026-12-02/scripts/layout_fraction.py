"""How many strips of one run have a strip at the same route position in another run, by tolerance?

usage: layout_fraction.py <stem> [stem ...]
For every ordered pair of runs, the share of run A's strip centre passes with a strip of run B within each tolerance,
and the share expected if run B's strips were at random positions (strips per km x 2 x tolerance), per route third.
"""
import itertools
import sys

import numpy as np

from layout_compare import advisor_strips

stems = sys.argv[1:]
strips = {stem: advisor_strips(stem) for stem in stems}
for stem in stems:
    kms = [s[2] for s in strips[stem]]
    print(f"{stem}: {len(kms)} strips, km {min(kms):.0f}-{max(kms):.0f}")

for tolerance in (0.05, 0.15, 0.5, 2.0):
    hit = total = 0
    for a, b in itertools.permutations(stems, 2):
        kms_b = np.array([s[2] for s in strips[b]])
        for _, _, km in strips[a]:
            total += 1
            hit += bool(len(kms_b)) and float(np.min(np.abs(kms_b - km))) <= tolerance
    density = np.mean([len(strips[s]) / 1480.0 for s in stems])
    expected = min(1.0, density * 2 * tolerance)
    print(f"tolerance {tolerance:4.2f} km: {hit}/{total} strips ({100 * hit / total:.1f} %) have a strip of the other run "
          f"within it; random positions would give about {100 * expected:.1f} %")

# Where the matches are: strips within 0.05 km of a strip in another run, by 250 km bin
bins = np.arange(0, 1500, 250)
counts = np.zeros(len(bins), int)
totals = np.zeros(len(bins), int)
for a, b in itertools.permutations(stems, 2):
    kms_b = np.array([s[2] for s in strips[b]])
    for _, _, km in strips[a]:
        i = min(int(km // 250), len(bins) - 1)
        totals[i] += 1
        counts[i] += bool(len(kms_b)) and float(np.min(np.abs(kms_b - km))) <= 0.05
for lo, c, t in zip(bins, counts, totals):
    print(f"km {lo:4d}-{lo + 250:4d}: {c:3d}/{t:3d} matched within 0.05 km")
