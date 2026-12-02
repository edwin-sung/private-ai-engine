"""Does a jump key that reaches the game soon after a strip's end still collect the strip? From replays of 2 Dec runs.

Usage: clip_study.py [stem_prefix] [out.json]
For every look at which `_jump_after_strip` sends the key (default params) it takes the offset of the key's arrival
from the moment the strip's end passes the car's front (clear_at - strip_clear_s) and whether the HUD chain went up
shortly around the key (a pickup).
"""
import json
import os
import sys

PREFIX = sys.argv[1] if len(sys.argv) > 1 else "20261202"
OUT = sys.argv[2] if len(sys.argv) > 2 else None
import numpy as np  # noqa: E402

import ferry_replay_new as fr  # noqa: E402  (it rewrites sys.argv, so the arguments are read first)

import strategy  # noqa: E402

BASE = fr.ar.base
PARAMS = fr.ar.params
CALLS = []
CURRENT = {"stem": None}
original = strategy.StrategyAdvisor._jump_after_strip


def wrapped(self, lead, now, wait, step_s, clear_at):
    action = original(self, lead, now, wait, step_s, clear_at)
    CALLS.append({"stem": CURRENT["stem"], "now": now, "lead": lead, "clear_at": clear_at, "action": int(action),
                  "delay": float(self.press_delay_s) if action == strategy.JUMP else None})
    return action


strategy.StrategyAdvisor._jump_after_strip = wrapped


def chain_series(stem):
    data = json.load(open(os.path.join(BASE, stem + ".json"), encoding="utf-8"))
    npz = np.load(os.path.join(BASE, stem + ".npz"), allow_pickle=True)
    t = npz["t"]
    hud = data["hud"]
    n = min(len(t), len(hud))
    return [(float(t[i]), int(hud[i].get("chain") or 0)) for i in range(n)]


def main():
    stems = sorted(f[:-5] for f in os.listdir(BASE) if f.endswith(".json") and f.startswith(PREFIX))
    chains = {}
    for k, stem in enumerate(stems):
        CURRENT["stem"] = stem
        try:
            chains[stem] = chain_series(stem)
            for _ in fr.replay_window(stem, 0.0, 400.0):
                pass
        except (OSError, ValueError, KeyError) as error:
            print("skip", stem, error)
        if (k + 1) % 20 == 0:
            print(f"... {k + 1} runs", flush=True)
    latency = PARAMS.input_latency_s
    clear = PARAMS.strip_clear_s
    episodes = []
    for call in CALLS:
        if call["action"] != strategy.JUMP or call["clear_at"] is None:
            continue
        key = call["now"] + call["delay"]
        arrival = key + latency
        passes = call["clear_at"] - clear
        series = chains[call["stem"]]
        rises = [(t, c - series[j - 1][1]) for j, (t, c) in enumerate(series)
                 if j and key - 0.4 <= t <= key + 0.8 and c > series[j - 1][1]]
        resets = [t for j, (t, c) in enumerate(series)
                  if j and key - 0.4 <= t <= key + 0.8 and c < series[j - 1][1]]
        episodes.append({"stem": call["stem"], "now": call["now"], "key": key, "offset": arrival - passes,
                         "lead": call["lead"], "rises": rises, "resets": resets,
                         "first_rise_after_pass": (rises[0][0] - passes) if rises else None})
    if OUT:
        json.dump(episodes, open(OUT, "w"))
    print(f"episodes with a strip beside the car that ended in a jump: {len(episodes)}")
    bins = [(-9.0, -0.15), (-0.15, -0.05), (-0.05, 0.0), (0.0, 0.03), (0.03, 0.06), (0.06, 0.09), (0.09, 0.11),
            (0.11, 0.15), (0.15, 9.0)]
    print("offset of the key's arrival after the strip's end passed the car's front, against a chain rise within"
          " [-0.4, +0.8] s of the key (no reset in that window):")
    for lo, hi in bins:
        sel = [e for e in episodes if lo <= e["offset"] < hi and not e["resets"]]
        rose = sum(1 for e in sel if e["rises"])
        share = f"{100.0 * rose / len(sel):.0f} %" if sel else "-"
        print(f"   [{lo:+.2f}, {hi:+.2f}) n={len(sel):4d} rose={rose:4d} {share}")


if __name__ == "__main__":
    main()
