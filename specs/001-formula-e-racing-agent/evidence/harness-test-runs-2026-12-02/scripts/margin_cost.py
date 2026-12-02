"""What jump_lead_margin_s would do to the jumps after a strip, from replays of the 2 Dec runs.

Usage: margin_cost.py [stem_prefix] [margin_s] [out.json]
Wraps StrategyAdvisor._jump_after_strip, logs each call, then for every episode that ended in a jump (default
params) works out the key the margin arm would have sent at the first look where it sends one.
"""
import json
import os
import sys

PREFIX = sys.argv[1] if len(sys.argv) > 1 else "20261202"
MARGIN = float(sys.argv[2]) if len(sys.argv) > 2 else 0.10
OUT = sys.argv[3] if len(sys.argv) > 3 else None
import ferry_replay_new as fr  # noqa: E402  (it rewrites sys.argv, so the arguments are read first)

import strategy  # noqa: E402

BASE = fr.ar.base
CALLS = []
CURRENT = {"stem": None, "rt": None}
original = strategy.StrategyAdvisor._jump_after_strip


def wrapped(self, lead, now, wait, step_s, clear_at):
    action = original(self, lead, now, wait, step_s, clear_at)
    CALLS.append({"stem": CURRENT["stem"], "now": now, "lead": lead, "wait": wait, "step": step_s,
                  "clear_at": clear_at, "action": int(action),
                  "delay": float(self.press_delay_s) if action == strategy.JUMP else None})
    return action


strategy.StrategyAdvisor._jump_after_strip = wrapped


def targets(params, call, margin):
    lead, now, wait, clear_at = call["lead"], call["now"], call["wait"], call["clear_at"]
    if lead < params.jump_rise_s / 2:
        return None
    target = lead - params.strip_jump_lead_s - margin
    if clear_at is not None:
        target = max(target, clear_at - (now + wait + params.input_latency_s))
    target = min(target, lead - params.min_jump_lead_s - margin)
    if target >= 1.5 * call["step"]:
        return None
    return wait + max(0.0, target)


def main():
    stems = sorted(f[:-5] for f in os.listdir(BASE) if f.endswith(".json") and f.startswith(PREFIX))
    params = fr.ar.params
    for k, stem in enumerate(stems):
        CURRENT["stem"] = stem
        try:
            for _ in fr.replay_window(stem, 0.0, 400.0):
                pass
        except (OSError, ValueError, KeyError) as error:
            print("skip", stem, error)
        if (k + 1) % 20 == 0:
            print(f"... {k + 1} runs", flush=True)
    episodes = []
    stem_calls = {}
    for call in CALLS:
        stem_calls.setdefault(call["stem"], []).append(call)
    for stem, calls in stem_calls.items():
        group = []
        for call in calls:
            if group and call["now"] - group[-1]["now"] > 0.3:
                group = []
            group.append(call)
            if call["action"] == strategy.JUMP:
                base_key = call["now"] + call["delay"]
                margin_key = None
                for earlier in group:
                    delay_m = targets(params, earlier, MARGIN)
                    if delay_m is not None:
                        margin_key = earlier["now"] + delay_m
                        break
                latency = params.input_latency_s
                clear = call["clear_at"]
                clear_m = next((g["clear_at"] for g in group if targets(params, g, MARGIN) is not None), None)
                episodes.append({
                    "stem": stem, "now": call["now"], "lead": call["lead"], "base_key": base_key,
                    "margin_key": margin_key,
                    "shift": None if margin_key is None else base_key - margin_key,
                    "clear_at": clear, "clear_at_margin_look": clear_m,
                    "base_clips": clear is not None and base_key + latency < clear - 1e-9,
                    "margin_clips": (clear_m is not None and margin_key is not None
                                     and margin_key + latency < clear_m - 1e-9),
                })
                group = []
    if OUT:
        json.dump(episodes, open(OUT, "w"))
    n = len(episodes)
    shifts = sorted(e["shift"] for e in episodes if e["shift"] is not None)
    print(f"calls {len(CALLS)}  episodes ending in a jump {n}")
    if shifts:
        print(f"key moved earlier by (s): min {shifts[0]:.3f}  median {shifts[len(shifts) // 2]:.3f}  "
              f"max {shifts[-1]:.3f}  (n {len(shifts)})")
    with_strip = [e for e in episodes if e["clear_at"] is not None or e["clear_at_margin_look"] is not None]
    print(f"episodes with a strip beside the car: {len(with_strip)}")
    print(f"clipping with defaults: {sum(e['base_clips'] for e in episodes)}  "
          f"clipping with margin {MARGIN:.2f}: {sum(e['margin_clips'] for e in episodes)}")
    newly = [e for e in episodes if e["margin_clips"] and not e["base_clips"]]
    print(f"strips newly clipped by the margin: {len(newly)}")
    for e in newly[:15]:
        print(f"   {e['stem']} now {e['now']:.2f} lead {e['lead']:.3f} base key +{e['base_key'] - e['now']:.3f}"
              f" margin key {e['margin_key'] - e['now']:+.3f}  clear_at {e['clear_at_margin_look'] - e['now']:+.3f}")
    for lo, hi in ((0.0, 0.14), (0.14, 0.18), (0.18, 0.22), (0.22, 0.30), (0.30, 9.0)):
        sel = [e for e in episodes if lo <= e["lead"] < hi]
        print(f"   lead at the sending look [{lo:.2f},{hi:.2f}): {len(sel)}")


if __name__ == "__main__":
    main()
