"""How much nearer than predicted a rival car (long obstacle in the car's own lane) reads at the next look.

rival_exit_margin_s exists because a plan that waits for a later look can find, at that look, that the rival is
nearer than the previous look predicted. For consecutive looks in the same lane, with a long obstacle ahead in both:
    delta = (arrival predicted at look i-1) - (arrival predicted at look i),   arrival = t + gap / (0.8 * scroll)
A positive delta is "nearer than it was". Uses the cached per-step obstacle arrays of rival_margin.py.
"""
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lead_times as lt  # noqa: E402
import rival_margin as rm  # noqa: E402

RATIO = 0.8
LONG_PX = 18.0


def quantiles(values, points):
    values = sorted(values)
    return {p: values[min(len(values) - 1, int(p / 100 * len(values)))] for p in points}


def main():
    stems = sys.argv[1:] or lt.session_stems()
    rows = []  # (delta, time to arrival at the previous look, dt)
    for stem in stems:
        npz = np.load(lt.TELE / f"{stem}.npz", allow_pickle=True)
        arrays = rm.obstacle_arrays(stem)
        ogap, olen = arrays["ogap"], arrays["olen"]
        t, lane, scroll = npz["t"][: len(ogap)], npz["player_lane"][: len(ogap)], npz["scroll_px_s"][: len(ogap)]
        for i in range(1, len(t)):
            k = int(lane[i])
            if int(lane[i - 1]) != k:
                continue
            g0, g1, l0, l1 = ogap[i - 1, k], ogap[i, k], olen[i - 1, k], olen[i, k]
            if np.isnan(g0) or np.isnan(g1) or l0 <= LONG_PX or l1 <= LONG_PX:
                continue
            s0 = float(scroll[i - 1]) if scroll[i - 1] > 50 else 195.0
            s1 = float(scroll[i]) if scroll[i] > 50 else 195.0
            if not (20 <= g1 <= 130 and 20 <= g0 <= 160):
                continue
            pred0 = t[i - 1] + g0 / (RATIO * s0)
            pred1 = t[i] + g1 / (RATIO * s1)
            rows.append((pred0 - pred1, pred0 - t[i - 1], t[i] - t[i - 1], stem))
    deltas = [r[0] for r in rows]
    print(f"consecutive looks with a long obstacle ahead in the car's lane (gap 20-130 px): {len(rows)}")
    print(f"  delta mean {statistics.mean(deltas):+.4f} sd {statistics.pstdev(deltas):.4f}")
    q = quantiles(deltas, (1, 5, 50, 90, 95, 99, 99.9))
    print("  delta quantiles (s, positive = nearer than predicted): " + ", ".join(f"p{p}={v:+.3f}" for p, v in q.items()))
    print(f"  max delta {max(deltas):+.3f}; share above 0.03: {sum(d > 0.03 for d in deltas) / len(deltas):.4f}, "
          f"above 0.05: {sum(d > 0.05 for d in deltas) / len(deltas):.4f}, above 0.08: {sum(d > 0.08 for d in deltas) / len(deltas):.4f}, "
          f"above 0.15: {sum(d > 0.15 for d in deltas) / len(deltas):.4f}")
    for low, high in ((0.0, 0.3), (0.3, 0.6), (0.6, 1.2)):
        part = [r[0] for r in rows if low <= r[1] < high]
        if len(part) > 20:
            qp = quantiles(part, (50, 95, 99))
            print(f"  time to arrival {low:.1f}-{high:.1f} s: n={len(part)} sd {statistics.pstdev(part):.4f} "
                  f"p95={qp[95]:+.3f} p99={qp[99]:+.3f} max={max(part):+.3f}")
    big = sorted(rows, key=lambda r: -r[0])[:8]
    print("  largest deltas (delta, time to arrival, dt, run):")
    for r in big:
        print(f"    {r[0]:+.3f}  {r[1]:.2f}  {r[2]:.3f}  {r[3]}")
    # Looks that were far apart (a stall) inflate delta: split by dt
    normal = [r[0] for r in rows if r[2] < 0.2]
    stalled = [r[0] for r in rows if r[2] >= 0.2]
    print(f"  dt < 0.2 s: n={len(normal)} p99={quantiles(normal, (99,))[99]:+.3f} max={max(normal):+.3f}; "
          f"dt >= 0.2 s (stalls): n={len(stalled)}" + (f" max={max(stalled):+.3f}" if stalled else ""))


if __name__ == "__main__":
    main()
