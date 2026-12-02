"""Which obstacle lengths the last-resort jump in `_evade` is made over, from replays of the 2 Dec runs.

Usage: lastresort_len.py [stem_prefix] [out.json]
Wraps StrategyAdvisor._evade, and for every look at which the advisor jumps from the last-resort call site records
the length of the obstacle in the car's lane (what `ground_long_px` is compared with) and the HUD run time.
"""
import json
import os
import sys

PREFIX = sys.argv[1] if len(sys.argv) > 1 else "20261202"
OUT = sys.argv[2] if len(sys.argv) > 2 else None
import ferry_replay_new as fr  # noqa: E402  (it rewrites sys.argv, so the arguments are read first)

import strategy  # noqa: E402

BASE = fr.ar.base
ROWS = []
CURRENT = {"stem": None}
original = strategy.StrategyAdvisor._evade


def wrapped(self, *args, **kwargs):
    current = args[0] if args else kwargs.get("current")
    length = self.obstacles.length(current) if isinstance(current, int) else None
    short = self._short(current) if isinstance(current, int) else None
    action = original(self, *args, **kwargs)
    ROWS.append({"stem": CURRENT["stem"], "length": length, "short": short, "action": int(action),
                 "trace": [str(x) for x in (getattr(self, "_trace", None) or [])][-4:]})
    return action


strategy.StrategyAdvisor._evade = wrapped


def main():
    stems = sorted(f[:-5] for f in os.listdir(BASE) if f.endswith(".json") and f.startswith(PREFIX))
    found = []
    for k, stem in enumerate(stems):
        CURRENT["stem"] = stem
        try:
            for row in fr.replay_window(stem, 0.0, 400.0):
                label = row["chain"]
                if row["act"] == strategy.JUMP and "_evade@" in label:
                    last = ROWS[-1] if ROWS else None
                    found.append({"stem": stem, "rt": row["rt"], "t": row["t"], "chain": label,
                                  "length": None if last is None else last["length"],
                                  "short": None if last is None else last["short"]})
        except (OSError, ValueError, KeyError) as error:
            print("skip", stem, error)
        if (k + 1) % 20 == 0:
            print(f"... {k + 1} runs", flush=True)
    if OUT:
        json.dump(found, open(OUT, "w"))
    by_site = {}
    for f in found:
        by_site.setdefault(f["chain"].split("<")[0].strip() if "<" in f["chain"] else f["chain"], []).append(f)
    print("jumps decided inside _evade, by call chain:")
    for chain, rows in sorted(by_site.items(), key=lambda kv: -len(kv[1])):
        lengths = sorted(r["length"] for r in rows if r["length"] is not None)
        print(f"   {chain:50s} n={len(rows):4d} length min {lengths[0]:.0f} median {lengths[len(lengths) // 2]:.0f}"
              f" max {lengths[-1]:.0f}  >=34 px: {sum(1 for x in lengths if x >= 34.0)}" if lengths else
              f"   {chain:50s} n={len(rows):4d} (no length)")


if __name__ == "__main__":
    main()
