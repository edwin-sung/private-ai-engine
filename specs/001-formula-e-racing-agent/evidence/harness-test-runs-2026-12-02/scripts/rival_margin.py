"""For the advisor's drafting episodes: how long after the lane key the rival car (the trail's owner) would reach the
car, against the safety margin the planner keeps (leave_lane_s + plan_margin_s + rival_exit_margin_s + latency).
If most keys sit at that margin, the rival, not trail_late_switch_s, is what times the exit."""
import json
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lead_times as lt  # noqa: E402
from analysis_paths import OUT  # noqa: E402
from strategy import AdvisorParams, build_lane_view  # noqa: E402

CACHE = lt.CACHE
RIVAL_RATIO = 0.8
LONG_PX = 18.0
P = AdvisorParams()
DESIGN = P.leave_lane_s + P.plan_margin_s + P.rival_exit_margin_s + P.input_latency_s


def obstacle_arrays(stem):
    cache = CACHE / f"obst_{stem}.npz"
    if cache.exists():
        loaded = np.load(cache)
        return {name: loaded[name] for name in loaded.files}
    data = json.loads((lt.TELE / f"{stem}.json").read_text(encoding="utf-8"))
    npz = np.load(lt.TELE / f"{stem}.npz", allow_pickle=True)
    cap = npz["capture"]
    height = float(lt.lane_arrays(stem)["height"][0])
    fallback = tuple(f * height for f in lt.config.LANE_FALLBACK_DIVIDERS)
    stored = npz["dividers"]
    n = min(len(cap), len(data["hud"]))
    ogap = np.full((n, 3), np.nan)
    olen = np.zeros((n, 3))
    for i in range(n):
        ok = np.all(np.isfinite(stored[i])) and stored[i][0] < stored[i][1]
        used = tuple(float(v) for v in stored[i]) if ok else fallback
        view = build_lane_view(cap[i], None, 0, height, used)
        for k, lane in enumerate(view.lanes):
            if lane.obstacle_gap is not None:
                ogap[i, k] = lane.obstacle_gap
            olen[i, k] = lane.obstacle_length
    arrays = {"ogap": ogap, "olen": olen}
    np.savez_compressed(cache, **arrays)
    return arrays


def main():
    stems = sys.argv[1:] or lt.session_stems()
    rows = []
    for number, stem in enumerate(stems, 1):
        found = [e for e in lt.episodes(stem) if e["draft"] and e["lead"] < 1.2]
        if not found:
            continue
        npz = np.load(lt.TELE / f"{stem}.npz", allow_pickle=True)
        arrays = obstacle_arrays(stem)
        t, lane, scroll = npz["t"], npz["player_lane"], npz["scroll_px_s"]
        for e in found:
            i0 = max(int(np.searchsorted(t, e["t_key"], side="right")) - 1, 0)
            before = int(lane[i0])
            gap, length = arrays["ogap"][i0, before], arrays["olen"][i0, before]
            if np.isnan(gap):
                continue
            s = float(scroll[i0]) if scroll[i0] > 50 else 195.0
            ratio = RIVAL_RATIO if length > LONG_PX else 1.0
            arrival = t[i0] + gap / (ratio * s)
            rows.append({"stem": stem, "margin": arrival - e["t_key"], "rival_len": float(length),
                         "strip_after_rival": e["t_front"] - arrival, "lead": e["lead"], "gap_px": float(gap)})
        print(f"[{number}/{len(stems)}] {stem}", file=sys.stderr, flush=True)

    def show(name, values):
        if not values:
            print(f"  {name}: n=0")
            return
        values = sorted(values)
        q = statistics.quantiles(values, n=4) if len(values) >= 4 else [values[0], statistics.median(values), values[-1]]
        print(f"  {name}: n={len(values)} median={statistics.median(values):.3f} q25={q[0]:.3f} q75={q[2]:.3f} "
              f"min={values[0]:.3f} max={values[-1]:.3f}")

    print(f"drafting episodes with a rival gap known: {len(rows)}; planner margin (key to rival arrival, at least) = {DESIGN:.3f} s")
    long_rows = [r for r in rows if r["rival_len"] > LONG_PX]
    print(f"  of which rival longer than {LONG_PX:.0f} px: {len(long_rows)}")
    show("margin, long rival", [r["margin"] for r in long_rows])
    show("margin, short obstacle", [r["margin"] for r in rows if r["rival_len"] <= LONG_PX])
    show("strip front minus rival arrival, long rival", [r["strip_after_rival"] for r in long_rows])
    show("lead to centre, long rival", [r["lead"] for r in long_rows])
    for low, high in ((0.0, DESIGN + 0.03), (DESIGN + 0.03, DESIGN + 0.08), (DESIGN + 0.08, DESIGN + 0.2), (DESIGN + 0.2, 9.0)):
        subset = [r for r in long_rows if low <= r["margin"] < high]
        if subset:
            show(f"lead to centre where margin in [{low:.2f}, {high:.2f})", [r["lead"] for r in subset])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rival_margin_rows.json").write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
