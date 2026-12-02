"""Replays StrategyAdvisor.act over stored runs and attributes each lane-change key to the rule that sent it.

usage: advisor_replay.py <stem_prefix> [crashes|table|check]
Each look is rebuilt from the stored capture, the recorded player_lane and scroll_px_s (the live values) and the
stored HUD state, and act() is called in order with the recorded step times, as evaluate.py does live. The look i
gives the action recorded at step i + 1. "check" only reports how many recorded keys the replay reproduces;
"crashes" lists the lane changes followed by a crash within 0.3 s; "table" groups all lane changes by the call
chain that returned them and tabulates their crash rate by when the object beside the entered lane clears.
"""
import glob
import json
import linecache
import math
import os
import sys
from collections import defaultdict
from dataclasses import replace

import numpy as np

from analysis_paths import TELE  # noqa: E402  (also puts this folder and the harness on sys.path)
import config  # noqa: E402
import strategy  # noqa: E402
from evaluate import load_advisor_params  # noqa: E402
from lead_times import live_canvas_height  # noqa: E402
from strategy import JUMP, MOVE_DOWN, MOVE_UP, StrategyAdvisor, build_lane_view  # noqa: E402
from vision_utils import HudState  # noqa: E402

prefix = sys.argv[1] if len(sys.argv) > 1 else ""
mode = sys.argv[2] if len(sys.argv) > 2 else "check"
base = str(TELE)
CRASH_WITHIN_S = 0.3
STRATEGY_FILE = os.path.abspath(strategy.__file__)


def chain_from(frame):
    """Call sites from the frame that returned a lane key up to act(), as (function, line) pairs."""
    out = []
    while frame is not None and frame.f_code.co_name != "act":
        if os.path.abspath(frame.f_code.co_filename) == STRATEGY_FILE:
            out.append((frame.f_code.co_name, frame.f_lineno))
        frame = frame.f_back
    return out


def install_tracing():
    for name in ("_move", "_air_move", "_jump"):
        original = getattr(StrategyAdvisor, name)

        def traced(self, *args, _original=original, **kwargs):
            self._trace = chain_from(sys._getframe(1))
            return _original(self, *args, **kwargs)

        setattr(StrategyAdvisor, name, traced)


def label(chain):
    return " < ".join(f"{fn}@{ln}" for fn, ln in chain)


def source_of(chain):
    fn, ln = chain[0] if chain else ("", 0)
    return linecache.getline(STRATEGY_FILE, ln).strip()[:70]


def hit_times(hud, t, n):
    return [float(t[j]) for j in range(1, n)
            if hud[j].get("spare_hits") is not None and hud[j - 1].get("spare_hits") is not None
            and hud[j]["spare_hits"] < hud[j - 1]["spare_hits"]]


def replay(stem, params):
    data = json.load(open(os.path.join(base, stem + ".json"), encoding="utf-8"))
    npz = np.load(os.path.join(base, stem + ".npz"), allow_pickle=True)
    t, cap, lane, scroll, divs = npz["t"], npz["capture"], npz["player_lane"], npz["scroll_px_s"], npz["dividers"]
    feats, recorded = npz["features"], npz["action"]
    hud = data["hud"]
    n = min(len(t), len(hud))
    height = live_canvas_height(npz, data)
    advisor = StrategyAdvisor(params)
    rows = []
    feature_gap = 0.0
    for i in range(n - 1):
        state = HudState(**hud[i])
        view = build_lane_view(cap[i], None, 0, height, tuple(float(v) for v in divs[i]))
        pl, sc = int(lane[i]), float(scroll[i])
        view = replace(view, player_lane=None if pl < 0 else pl, scroll_px_s=None if math.isnan(sc) else sc)
        if i % 25 == 0:
            feature_gap = max(feature_gap, float(np.nanmax(np.abs(view.features() - feats[i]))))
        advisor._trace = None
        action = advisor.act(view, state, float(t[i]))
        row = {"i": i, "t": float(t[i]), "action": int(action), "recorded": int(recorded[i + 1]),
               "delay": advisor.press_delay_s, "trace": getattr(advisor, "_trace", None), "stem": stem,
               "rt": state.run_time_s, "km": state.distance_km, "kmh": state.velocity_kmh}
        if action in (MOVE_UP, MOVE_DOWN) and advisor._pending is not None and pl >= 0 and advisor._trace:
            target, pressed = advisor._pending
            row["target"], row["pressed"] = target, pressed
            near = [lv for en, lv in advisor.obstacles.windows(target) if en < pressed + 0.25 and lv > pressed - 0.2]
            row["leave"] = (max(near) - pressed) if near else None
            row["src_next"] = advisor.obstacles.next_arrival(pl, pressed) if pl >= 0 else None
        elif action == JUMP and advisor._trace and advisor._last_jump_at is not None:
            land = advisor._last_jump_at + advisor._air_s()
            ll = int(lane[min(n - 1, int(np.searchsorted(t[:n], land + 0.05)))])
            row["jump"], row["pressed"], row["land"], row["land_lane"] = True, advisor._last_jump_at, land, ll
            row["land_w"] = ([(round(en - land, 3), round(lv - land, 3)) for en, lv in advisor.obstacles.windows(ll)
                              if lv > land - 0.5 and en < land + 0.5] if ll >= 0 else [])
        rows.append(row)
    stall_ends = [float(t[i + 1]) for i in np.nonzero(np.diff(t[:n]) > 0.4)[0]]
    return rows, hit_times(hud, t, n), n, feature_gap, stall_ends


install_tracing()
params = load_advisor_params(config.LOG_DIR / "advisor-learning.csv", True)
paths = sorted(glob.glob(os.path.join(base, prefix + "*.json")))
total = defaultdict(int)
moves = []
jumps = []
partition = []
for path in paths:
    stem = os.path.basename(path)[:-5]
    try:
        rows, crashes, n, feature_gap, stall_ends = replay(stem, params)
    except Exception as exc:  # noqa: BLE001
        print(f"{stem}: skipped ({type(exc).__name__}: {exc})", file=sys.stderr)
        continue
    if n < 200:
        continue
    same = {1: 0, 2: 0, 3: 0}
    seen = {1: 0, 2: 0, 3: 0}
    near_same = {1: 0, 2: 0, 3: 0}
    by_i = {r["i"]: r for r in rows}
    for r in rows:
        a = r["recorded"]
        if a in seen:
            seen[a] += 1
            same[a] += r["action"] == a
            near_same[a] += any(by_i.get(r["i"] + d, {}).get("action") == a for d in (-1, 0, 1))
    emitted = sum(1 for r in rows if r["action"] in (1, 2, 3))
    for a in seen:
        total[f"seen{a}"] += seen[a]
        total[f"same{a}"] += same[a]
        total[f"near{a}"] += near_same[a]
    total["emitted"] += emitted
    total["runs"] += 1
    print(f"{stem}: looks={n} recorded keys up/down/jump={seen[1]}/{seen[2]}/{seen[3]} exact={same[1]}/{same[2]}/{same[3]}"
          f" within1={near_same[1]}/{near_same[2]}/{near_same[3]} replay keys={emitted} feature_gap={feature_gap:.1e}",
          file=sys.stderr)
    keys = [r for r in rows if r.get("pressed") is not None and r["action"] in (MOVE_UP, MOVE_DOWN, JUMP)]
    for ct in crashes:
        near_row = min(rows, key=lambda r: abs(r["t"] - ct))
        if any(0.0 <= ct - e <= 0.8 for e in stall_ends):
            cls, chain = "stall", ""
        else:
            lanes_before = [r for r in keys if r["action"] != JUMP and 0.0 < ct - r["pressed"] <= 0.3]
            jumps_before = [r for r in keys if r["action"] == JUMP and 0.0 < ct - r["pressed"] <= 1.1]
            if lanes_before:
                cls, chain = "lane change", label(max(lanes_before, key=lambda r: r["pressed"])["trace"])
            elif jumps_before:
                last = max(jumps_before, key=lambda r: r["pressed"])
                cls, chain = ("jump landing" if ct - last["pressed"] > 0.3 else "jump rise"), label(last["trace"])
            else:
                cls, chain = "no key near", ""
        partition.append({"stem": stem, "rt": near_row["rt"], "km": near_row["km"], "cls": cls, "chain": chain})
    for r in rows:
        if r["action"] in (MOVE_UP, MOVE_DOWN) and "pressed" in r and (r["kmh"] or 0) >= 300:
            r["crashed"] = any(0.0 < ct - r["pressed"] <= CRASH_WITHIN_S for ct in crashes)
            r["matched"] = r["recorded"] == r["action"]
            moves.append(r)
        elif r.get("jump") and (r["kmh"] or 0) >= 300:
            later = [ct - r["pressed"] for ct in crashes if 0.3 < ct - r["pressed"] <= 1.1]
            r["crashed"], r["crash_after"] = bool(later), (later[0] if later else None)
            r["stall_crash"] = any(0.3 < ct - r["pressed"] <= 1.1 and any(0.0 <= ct - e <= 0.8 for e in stall_ends)
                                   for ct in crashes)
            r["clean"] = r["crashed"] and not r["stall_crash"]
            jumps.append(r)

print(f"{total['runs']} runs replayed")
for a, name in ((1, "MOVE UP"), (2, "MOVE DOWN"), (3, "JUMP")):
    print(f"{name}: recorded {total[f'seen{a}']}, replay reproduced exactly {total[f'same{a}']}"
          f" ({100 * total[f'same{a}'] / max(1, total[f'seen{a}']):.1f} %), within one look {total[f'near{a}']}"
          f" ({100 * total[f'near{a}'] / max(1, total[f'seen{a}']):.1f} %)")
print(f"replay emitted {total['emitted']} keys in all")

if mode == "crashes":
    for r in (m for m in moves if m["crashed"]):
        leave = "none" if r["leave"] is None else f"{r['leave']:+.3f}"
        print(f"{r['stem']} rt={r['rt']:6.1f} km={r['km']:7.1f} matched={r['matched']} leave={leave}"
              f" src_next={r['src_next']:.2f}" if r["src_next"] is not None and math.isfinite(r["src_next"])
              else f"{r['stem']} rt={r['rt']:6.1f} km={r['km']:7.1f} matched={r['matched']} leave={leave}")
        print(f"    {label(r['trace'])}")
        print(f"    {source_of(r['trace'])}")

if mode == "table":
    groups = defaultdict(list)
    for r in moves:
        if r["trace"]:
            groups[label(r["trace"])].append(r)
    print("\nlane changes at 300 km/h and over, by the call chain that returned them "
          "(n, with an object beside the entered lane clearing 0.075 s or more after the key, crashes within 0.3 s):")
    for key, group in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        late = [r for r in group if r["leave"] is not None and r["leave"] >= 0.075]
        print(f"  n={len(group):5d} late={len(late):4d} crashes={sum(r['crashed'] for r in group):3d}"
              f" (late: {sum(r['crashed'] for r in late):2d})  {key}")
        print(f"        {source_of(group[0]['trace'])}")
    bins = [(None, None), (-0.5, 0.0), (0.0, 0.025), (0.025, 0.05), (0.05, 0.075), (0.075, 0.1), (0.1, 0.15), (0.15, 9)]
    print("\nreplayed lane changes by when the object beside the entered lane clears the rear (s after the key):")
    for lo, hi in bins:
        grp = [r for r in moves if (r["leave"] is None if lo is None else r["leave"] is not None and lo <= r["leave"] < hi)]
        c = sum(r["crashed"] for r in grp)
        print(f"  {'nothing beside' if lo is None else f'[{lo:+.3f},{hi:+.3f})':<18} n={len(grp):5d} crashes={c:3d}"
              f" ({100 * c / max(1, len(grp)):5.1f} %)")

if mode in ("partition", "all"):
    print(f"\n{len(partition)} hits in {total['runs']} runs, each in one class (stall first, then the latest key before it):")
    by_cls = defaultdict(list)
    for h in partition:
        by_cls[h["cls"]].append(h)
    for cls in ("lane change", "jump landing", "jump rise", "stall", "no key near"):
        group = by_cls.get(cls, [])
        in_band = sum(1 for h in group if 1195 <= (h["km"] or 0) < 1285)
        print(f"  {cls:<13} {len(group):3d}  (of which 1195-1285 km: {in_band})")
        chains = defaultdict(int)
        for h in group:
            chains[h["chain"]] += 1
        for chain, count in sorted(chains.items(), key=lambda kv: -kv[1]):
            if chain:
                print(f"        {count:3d}  {chain}")

if mode in ("jumps", "all"):
    def band(r):
        return "1195-1285" if 1195 <= (r["km"] or 0) < 1285 else "elsewhere"

    def on_object(r):
        """An object is beside the car in the landing lane at the moment the car comes down."""
        return any(en < 0.0 < lv for en, lv in r["land_w"])

    print("\njumps at 300 km/h and over: a crash 0.3-1.1 s after the key (stall = within 0.8 s after a >0.4 s step):")
    groups = defaultdict(list)
    for r in jumps:
        groups[label(r["trace"])].append(r)
    for key, group in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        parts = []
        for b in ("1195-1285", "elsewhere"):
            g = [r for r in group if band(r) == b]
            parts.append(f"{b}: n={len(g):4d} crashes={sum(r['clean'] for r in g):3d}"
                         f" (+{sum(r['stall_crash'] for r in g)} stall)")
        print(f"  {parts[0]}   {parts[1]}   {key}")
        print(f"        {source_of(group[0]['trace'])}")
    print("\nall jumps by 20 km of route:")
    by_km = defaultdict(lambda: [0, 0, 0, 0])
    for r in jumps:
        cell = by_km[int((r["km"] or 0) // 20) * 20]
        cell[0] += 1
        cell[1] += r["clean"]
        cell[2] += on_object(r)
        cell[3] += r["stall_crash"]
    for k in sorted(by_km):
        count, crashed, on_obj, stalled = by_km[k]
        if crashed or stalled:
            print(f"  {k:5d}-{k + 20:5d} km: n={count:4d} crashes={crashed:3d} ({100 * crashed / count:4.1f} %)"
                  f" +{stalled} after a stall; landing beside an object: {on_obj}")
    band_all = [r for r in jumps if band(r) == "1195-1285"]
    other = [r for r in jumps if band(r) != "1195-1285"]
    for name, group in (("1195-1285 km", band_all), ("elsewhere", other)):
        crashed = [r for r in group if r["clean"]]
        print(f"{name}: {len(group)} jumps, {len(crashed)} crashes not after a stall"
              f" ({100 * len(crashed) / max(1, len(group)):.1f} %), {sum(r['stall_crash'] for r in group)} after a stall;"
              f" landing beside an object: all {sum(on_object(r) for r in group)}"
              f" ({100 * sum(on_object(r) for r in group) / max(1, len(group)):.1f} %), crashed"
              f" {sum(on_object(r) for r in crashed)} of {len(crashed)}")
    print(f"all: {len(jumps)} jumps, {sum(r['clean'] for r in jumps)} crashes not after a stall,"
          f" {sum(r['stall_crash'] for r in jumps)} after a stall")
    print("\nthe jumps followed by a crash that was not after a stall (windows (enter, leave) s from the landing):")
    for r in jumps:
        if r["clean"]:
            print(f"{r['stem']} rt={r['rt']:6.1f} km={r['km']:7.1f} air={r['land'] - r['pressed']:.2f} s crash at"
                  f" +{r['crash_after']:.2f} s lane {r['land_lane']} {label(r['trace'])}")
            print(f"    {r['land_w']}")
