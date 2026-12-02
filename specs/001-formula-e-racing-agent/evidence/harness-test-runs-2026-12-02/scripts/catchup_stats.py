"""How far does the world jump right after a stall? Scroll between consecutive captures and HUD clock deltas.

usage: catchup_stats.py [min_gap_s]
For every stall (step gap > min_gap_s, default 0.5) prints the scroll in px between captures at the stall step and the
three steps after it, next to the run's normal per-step scroll, then the medians.
"""
import glob
import json
import os
import sys

import numpy as np

from analysis_paths import TELE

base = str(TELE)
min_gap = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
MAX_SHIFT = 150


def shift(a, b):
    """Horizontal scroll (px) that best maps frame a onto frame b, on the grey image."""
    best_s, best_e = 0, None
    width = a.shape[1]
    for s in range(0, MAX_SHIFT):
        if s >= width - 30:
            break
        e = np.abs(a[:, s:] - b[:, : width - s]).mean()
        if best_e is None or e < best_e:
            best_s, best_e = s, e
    return best_s, best_e


rows = []
for path in sorted(glob.glob(os.path.join(base, "*.json"))):
    stem = os.path.basename(path)[:-5]
    try:
        data = json.load(open(path, encoding="utf-8"))
        z = np.load(os.path.join(base, stem + ".npz"), allow_pickle=True)
        t = z["t"]
    except Exception:  # noqa: BLE001
        continue
    hud = data.get("hud") or []
    n = min(len(t), len(hud))
    if n < 50:
        continue
    gaps = np.diff(t[:n])
    stalls = [i for i in range(len(gaps)) if gaps[i] > min_gap]
    if not stalls:
        continue
    cap = z["capture"]
    grey = lambda j: cap[j][..., :3].astype(np.float32).mean(axis=2)  # noqa: E731
    # Normal scroll per step in this run, from a few quiet steps well before the first stall.
    ref_idx = [j for j in range(20, min(n - 1, stalls[0] - 5), 9)][:12]
    ref = [shift(grey(j), grey(j + 1))[0] for j in ref_idx] if ref_idx else []
    normal = float(np.median(ref)) if ref else float("nan")
    for i in stalls:
        row = dict(stem=stem, i=i, gap=float(gaps[i]), rt=hud[i + 1].get("run_time_s"), normal=normal, shifts=[], drt=[])
        for k in range(0, 4):
            j = i + k  # capture j -> j+1; k=0 is the stall step itself (j=i -> i+1)
            if j + 1 >= n:
                break
            s, e = shift(grey(j), grey(j + 1))
            row["shifts"].append((s, round(float(e), 1)))
            a, b = hud[j].get("run_time_s"), hud[j + 1].get("run_time_s")
            row["drt"].append(None if a is None or b is None else round(b - a, 2))
        rows.append(row)
        print(
            f"{stem} i={i} gap={gaps[i]:.2f} rt={row['rt']} normal={normal:.0f}px "
            f"scroll(stall,+1,+2,+3)={[s for s, _ in row['shifts']]} err={[e for _, e in row['shifts']]} dRT={row['drt']}",
            flush=True,
        )

if rows:
    for k, label in enumerate(("stall step", "+1", "+2", "+3")):
        vals = [r["shifts"][k][0] for r in rows if len(r["shifts"]) > k]
        extra = [r["shifts"][k][0] - r["normal"] for r in rows if len(r["shifts"]) > k and r["normal"] == r["normal"]]
        drt = [r["drt"][k] for r in rows if len(r["drt"]) > k and r["drt"][k] is not None]
        print(
            f"{label:>10}: scroll px median {np.median(vals):5.1f} (p10 {np.percentile(vals, 10):.0f}, p90 {np.percentile(vals, 90):.0f});"
            f" extra vs normal median {np.median(extra):5.1f};  dRT median {np.median(drt):.2f} s  n={len(vals)}"
        )
