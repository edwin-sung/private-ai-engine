"""Boarding scene summary: the car's state in the boat and crate windows, and what each hit belongs to.

Usage: boarding_scene_summary.py <boarding_all.json>   (the file written by boarding_scene.py)
`boat:ground` / `boat:air` is the car on the ground / in the air for at least 0.1 s of the boat window in the boat's
lane, `boat:off` is the car in another lane; the crate states use 0.05 s, and `crate:none` is no crate window found.
The count of runs with a hit looks at hits from 0.5 s before to 1.6 s after the boat's edge reaches the car.
"""
import json
import sys
from collections import Counter

recs = json.load(open(sys.argv[1], encoding="utf-8"))
seen = [r for r in recs if r.get("boat")]
print("runs with boat:", len(seen), "without:", sum(1 for r in recs if "boat" in r and not r["boat"]))
print()


def tag(r):
    b, c = r["boat"], r["crate"]
    boat_state = "boat:ground" if b["ground"] >= 0.1 else ("boat:air" if b["air"] >= 0.1 else "boat:off")
    if c is None:
        crate_state = "crate:none"
    else:
        crate_state = "crate:ground" if c["ground"] >= 0.05 else ("crate:air" if c["air"] >= 0.05 else "crate:off")
    return boat_state, crate_state


groups = Counter()
hit_groups = Counter()
for r in seen:
    key = tag(r)
    groups[key] += 1
    if r["hits"]:
        hit_groups[key] += 1
print("boat state / crate state: runs, runs with a hit in [-0.5, +1.6] s of the boat entry")
for key in sorted(groups):
    print(f"  {key[0]:12} {key[1]:13} runs {groups[key]:3}  hit {hit_groups[key]}")
print()
print("every hit: contact interval relative to boat entry; car lane; air; boat lane/crate lane+rel; objects around")
for r in seen:
    for h in r["hits"]:
        b, c = r["boat"], r["crate"]
        print(f"{r['stem']} hit [{h['a']:+.2f},{h['b']:+.2f}] car lane {h['lane_a']}->{h['lane_b']} air {h['air_a']}/{h['air_b']}"
              f" | boat lane {b['lane']} len {b['length']} g{b['ground']} a{b['air']}"
              f" | crate {None if c is None else (c['lane'], c['rel'], c['length'], 'g%s a%s' % (c['ground'], c['air']))}"
              f" | objs {[(o['lane'], o['enter'], o['leave']) for o in h['objects']]}")
        print(f"      keys {r['keys']}")
