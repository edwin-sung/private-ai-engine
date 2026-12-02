"""Does the strip layout repeat from run to run? Strip arrivals (lane, run time of the centre pass) per run.

usage: layout_compare.py <t_limit_s> <stem> [stem ...]
The advisor's strips come from the stored captures as in lead_times.episodes() but without needing a lane key; the
owner's from episodes_run{A,B,C}.csv (his lanes are 1-3, the harness's 0-2, so 1 is subtracted).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from lead_times import AHEAD_START, PLAYER_FRONT, PLAYER_WIDTH, TELE, lane_arrays

OWNER = Path(__file__).resolve().parents[2] / "owner-finish-runs-2026-11-30"  # next to harness-test-runs-2026-12-02
limit = float(sys.argv[1]) if __name__ == "__main__" else 0.0
stems = sys.argv[2:] if __name__ == "__main__" else []


def advisor_strips(stem):
    """(run time, lane, distance km) of every strip's centre pass, from the stored captures."""
    data = json.loads((TELE / f"{stem}.json").read_text(encoding="utf-8"))
    npz = np.load(TELE / f"{stem}.npz", allow_pickle=True)
    arrays = lane_arrays(stem)
    gap, length = arrays["gap"], arrays["length"]
    n = len(gap)
    t = npz["t"][:n]
    scroll = npz["scroll_px_s"][:n]
    hud = data["hud"][:n]
    rts = np.array([np.nan if h.get("run_time_s") is None else float(h["run_time_s"]) for h in hud])
    kms = np.array([np.nan if h.get("distance_km") is None else float(h["distance_km"]) for h in hud])
    ok, ok_km = np.isfinite(rts), np.isfinite(kms)
    run_time = np.interp(t, t[ok], rts[ok])
    distance = np.interp(t, t[ok_km], kms[ok_km])
    out = []
    for k in range(3):
        for i in range(2, n):
            if not (gap[i, k] <= AHEAD_START - PLAYER_FRONT + 1.5 and gap[i - 1, k] > 4 and gap[i - 1, k] - gap[i, k] < 60):
                continue
            if gap[i - 2, k] <= AHEAD_START - PLAYER_FRONT + 1.5:
                continue
            s = float(scroll[i]) if scroll[i] > 50 else 195.0
            dt = t[i] - t[i - 1]
            t_front = t[i - 1] + min((gap[i - 1, k] - 1.0) / s, dt)
            seen = [length[j, k] for j in range(max(0, i - 6), i) if length[j, k] > 8]
            if not seen:
                continue
            centre = t_front + (PLAYER_WIDTH / 2 + float(np.median(seen)) / 2) / s
            out.append((float(np.interp(centre, t, run_time)), k, float(np.interp(centre, t, distance))))
    return sorted(out)


def owner_strips(name):
    with open(OWNER / f"episodes_run{name}.csv", encoding="utf-8") as handle:
        return sorted((float(r["t_cross"]), int(r["lane"]) - 1) for r in csv.DictReader(handle))


def show(name, strips):
    kept = [(round(strip[0], 1), strip[1]) for strip in strips if strip[0] <= limit]
    print(f"{name:<18} {len(kept):3d}: " + " ".join(f"{lane}@{rt}" for rt, lane in kept))


if __name__ == "__main__":
    for run in "ABC":
        show(f"owner {run}", owner_strips(run))
    for stem in stems:
        show(stem, advisor_strips(stem))
