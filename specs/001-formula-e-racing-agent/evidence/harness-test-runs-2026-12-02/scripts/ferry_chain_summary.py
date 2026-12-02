"""Summarise ferry_chains.txt: boarding outcome by the mechanism of the first jump before the boat arrives.

Usage: ferry_chain_summary.py <ferry_chains.txt>
"""
import re
import sys
from collections import defaultdict

runs = []
cur = None
for line in open(sys.argv[1], encoding="utf-8"):
    m = re.match(r"(\d{8}T\d{6}Z) hit=(\S+) first_long_object: (.*)", line)
    if m:
        cur = {"stem": m.group(1), "hit": None if m.group(2) == "None" else float(m.group(2)),
               "first": m.group(3).strip(), "keys": []}
        runs.append(cur)
        continue
    k = re.match(r"\s+(UP|DOWN|JUMP)@([\d.]+)(?:\(!rec \S+\))? \[(.*)\]", line)
    if k and cur is not None:
        cur["keys"].append((k.group(1), float(k.group(2)), k.group(3)))

print(f"runs: {len(runs)}  boarding hits: {sum(r['hit'] is not None for r in runs)}")

groups = defaultdict(list)
for r in runs:
    jumps = [k for k in r["keys"] if k[0] == "JUMP" and k[1] <= 78.3]
    if not jumps:
        groups["no jump before 78.3 s (lane changes only)"].append(r)
        continue
    first = jumps[0]
    tag = re.sub(r"@\d+", "", first[2].split(" < ")[0])
    early = "early (<=77.9 s)" if first[1] <= 77.9 else "late (>77.9 s)"
    groups[f"first jump {early} via {tag}"].append(r)

print(f"{'mechanism of the first jump in 76.5-78.3 s':<62} {'runs':>4} {'hits':>4}")
for name in sorted(groups):
    rs = groups[name]
    hits = [r for r in rs if r["hit"] is not None]
    print(f"{name:<62} {len(rs):4d} {len(hits):4d}  {', '.join(r['stem'][-7:] + '@' + str(r['hit']) for r in hits)}")

print()
print("Late first jump from _evade@1554 (the last-resort fallback) as the only jump before the boat:")
for r in runs:
    jumps = [k for k in r["keys"] if k[0] == "JUMP" and k[1] <= 78.3]
    if jumps and jumps[0][1] > 77.9:
        print(f"  {r['stem']} jump {jumps[0][1]:.2f} {jumps[0][2]} hit={r['hit']}")

print()
print("Lane change DOWN at 78.6-79.0 s after an early boarding jump (the post-landing move):")
for r in runs:
    for k in r["keys"]:
        if k[0] == "DOWN" and 78.6 <= k[1] <= 79.0:
            print(f"  {r['stem']} DOWN@{k[1]:.2f} [{k[2]}] hit={r['hit']}")
