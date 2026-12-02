"""The advisor's own lane-change and jump timing around strips, in the frame used for the owner's runs.

For every strip that the car then rode in a lane it had just moved into, measure from the stored captures (the
advisor's own perception, build_lane_view) and key events:
  t_front   when the strip's leading edge reaches the front of the car,
  t_centre  when the strip's centre passes the centre of the car (the owner's t_cross),
  lead      t_centre - key time of the last lane key that brought the car into the strip's lane.
usage: lead_times.py [stem ...]   (default: every run of the current session that went past 1,300 km)
"""
import json
import statistics
import sys

import numpy as np

from analysis_paths import CACHE, OUT, TELE  # noqa: E402  (also puts the harness on sys.path)
import config  # noqa: E402
from strategy import build_lane_view, _columns  # noqa: E402

CACHE.mkdir(parents=True, exist_ok=True)
WIDTH = config.LANE_CAPTURE_SIZE[0]
PLAYER_FRONT = _columns(config.PLAYER_ZONE_X[1], WIDTH)
PLAYER_WIDTH = PLAYER_FRONT - _columns(config.PLAYER_ZONE_X[0], WIDTH)
AHEAD_START = _columns(config.LOOKAHEAD_EDGES[0], WIDTH)
FULLY_VISIBLE_BELOW = WIDTH - PLAYER_FRONT - 3  # gap + length under this: the far end is in view
MIN_SPEED = 420.0


def session_stems():
    stems = []
    for path in sorted(TELE.glob("2026*.json")):
        if path.stem < "20261130T044536Z":  # strategy.py unchanged since this moment
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        hud = data.get("hud") or []
        if hud and (hud[-1].get("distance_km") or 0) >= 1300:
            stems.append(path.stem)
    return stems


def live_canvas_height(npz, data):
    """The canvas height the advisor saw during the run (the JSON value is the final layout, which can differ)."""
    cap, stored, divs = npz["capture"], npz["features"], npz["dividers"]
    steps = [int(len(cap) * f) for f in (0.12, 0.25, 0.37, 0.5, 0.62, 0.75, 0.88)]
    candidates = sorted({400.0, float(data["canvas_height"] or 400.0), *[float(h) for h in range(360, 481, 10)]})
    best = (9.9, 400.0)
    for height in candidates:
        err = 0.0
        for i in steps:
            used = tuple(float(v) for v in divs[i])
            view = build_lane_view(cap[i], None, 0, height, used)
            err += float(np.abs(view.features()[:36] - stored[i][:36]).mean())
        best = min(best, (err / len(steps), height))
    if best[0] > 2e-3:
        print(f"warning: {npz.zip.filename if hasattr(npz, 'zip') else ''} no exact canvas height (err {best[0]:.4f})")
    return best[1]


def lane_arrays(stem):
    cache = CACHE / f"lanes2_{stem}.npz"
    if cache.exists():
        loaded = np.load(cache)
        return {name: loaded[name] for name in loaded.files}
    data = json.loads((TELE / f"{stem}.json").read_text(encoding="utf-8"))
    npz = np.load(TELE / f"{stem}.npz", allow_pickle=True)
    cap = npz["capture"]
    canvas_height = live_canvas_height(npz, data)
    fallback = tuple(f * canvas_height for f in config.LANE_FALLBACK_DIVIDERS)
    stored = npz["dividers"]
    n = min(len(cap), len(data["hud"]))
    gap = np.full((n, 3), np.nan)
    length = np.zeros((n, 3))
    here = np.zeros((n, 3))
    trail = np.zeros((n, 3))
    for i in range(n):
        used = tuple(float(v) for v in stored[i]) if np.all(np.isfinite(stored[i])) and stored[i][0] < stored[i][1] else fallback
        view = build_lane_view(cap[i], None, 0, canvas_height, used)
        for k, lane in enumerate(view.lanes):
            if lane.strip_gap is not None:
                gap[i, k] = lane.strip_gap
            length[i, k] = lane.strip_length
            here[i, k] = lane.strip_here
            trail[i, k] = lane.trail
    arrays = {"gap": gap, "length": length, "here": here, "trail": trail, "height": np.array([canvas_height])}
    np.savez_compressed(cache, **arrays)
    return arrays


def episodes(stem):
    data = json.loads((TELE / f"{stem}.json").read_text(encoding="utf-8"))
    npz = np.load(TELE / f"{stem}.npz", allow_pickle=True)
    arrays = lane_arrays(stem)
    gap, length = arrays["gap"], arrays["length"]
    t = npz["t"][: len(gap)]
    lane = npz["player_lane"][: len(gap)]
    scroll = npz["scroll_px_s"][: len(gap)]
    hud = data["hud"][: len(gap)]
    keys = [e for e in data["events"] if e["event"] in ("key MOVE UP", "key MOVE DOWN")]
    jumps = [e["t"] for e in data["events"] if e["event"] == "key JUMP"]

    def step_before(time):
        index = int(np.searchsorted(t, time, side="right")) - 1
        return max(index, 0)

    def step_after(time):
        return min(int(np.searchsorted(t, time, side="left")), len(t) - 1)

    found = []
    for k in range(3):
        for i in range(1, len(t)):
            if not (gap[i, k] <= AHEAD_START - PLAYER_FRONT + 1.5 and gap[i - 1, k] > 4 and gap[i - 1, k] - gap[i, k] < 60):
                continue
            if i >= 2 and gap[i - 2, k] <= AHEAD_START - PLAYER_FRONT + 1.5:
                continue
            s = float(scroll[i]) if scroll[i] > 50 else 195.0
            dt = t[i] - t[i - 1]
            t_front = t[i - 1] + min((gap[i - 1, k] - 1.0) / s, dt)
            seen = [length[j, k] for j in range(max(0, i - 6), i)
                    if not np.isnan(gap[j, k]) and gap[j, k] + length[j, k] < FULLY_VISIBLE_BELOW and length[j, k] > 8]
            if not seen:
                continue
            strip_px = float(np.median(seen))
            t_centre = t_front + (PLAYER_WIDTH / 2 + strip_px / 2) / s
            if lane[step_after(t_front + 0.30)] != k:
                continue
            candidates = []
            for key in keys:
                if t_front - 3.2 <= key["t"] <= t_front + 0.3:
                    before = lane[step_before(key["t"])]
                    after = lane[step_after(key["t"] + 0.45)]
                    if after == k and before != k:
                        candidates.append(key["t"])
            if not candidates:
                continue
            t_key = candidates[-1]
            before_step = step_before(t_key)
            jump = [j - t_centre for j in jumps if t_centre - 0.3 <= j <= t_centre + 2.2]
            found.append({
                "stem": stem, "lane": k, "t_front": t_front, "t_centre": t_centre, "t_key": t_key,
                "lead": t_centre - t_key, "lead_front": t_front - t_key, "strip_px": strip_px, "scroll": s,
                "strip_s": strip_px / s, "speed": float(hud[before_step].get("velocity_kmh") or 0),
                "draft": bool(hud[before_step].get("drafting")), "jump_dt": jump[0] if jump else None,
            })
    return found


def describe(name, values):
    if not values:
        print(f"  {name}: n=0")
        return
    values = sorted(values)
    q = statistics.quantiles(values, n=4) if len(values) >= 4 else [values[0], statistics.median(values), values[-1]]
    print(f"  {name}: n={len(values)} median={statistics.median(values):.3f} q25={q[0]:.3f} q75={q[2]:.3f} "
          f"min={values[0]:.3f} max={values[-1]:.3f}")


if __name__ == "__main__":
    stems = sys.argv[1:] or session_stems()
    rows = []
    for number, stem in enumerate(stems, 1):
        found = episodes(stem)
        rows.extend(found)
        print(f"[{number}/{len(stems)}] {stem}: {len(found)} episodes", file=sys.stderr, flush=True)
    print(f"runs={len(stems)} lane-change strip episodes={len(rows)} "
          f"(player front col {PLAYER_FRONT}, width {PLAYER_WIDTH}px, far-edge limit {FULLY_VISIBLE_BELOW})")
    fast = [r for r in rows if r["speed"] >= MIN_SPEED]
    print(f"at >= {MIN_SPEED:.0f} km/h: {len(fast)}")
    describe("strip length (px)", [r["strip_px"] for r in fast])
    describe("strip length (s)", [r["strip_s"] for r in fast])
    for label, subset in (("drafting", [r for r in fast if r["draft"]]), ("open", [r for r in fast if not r["draft"]])):
        late = [r for r in subset if r["lead"] < 1.2]
        early = [r for r in subset if r["lead"] >= 1.2]
        print(f"{label}: {len(subset)} episodes; lead < 1.2 s: {len(late)}, earlier: {len(early)}")
        describe("lead to centre, <1.2 s (owner: drafting 0.384, open 0.834)", [r["lead"] for r in late])
        describe("lead to front, <1.2 s", [r["lead_front"] for r in late])
        describe("lead to centre, earlier", [r["lead"] for r in early])
    jumps = [r["jump_dt"] for r in fast if r["jump_dt"] is not None]
    near = [j for j in jumps if -0.21 <= j <= 0.5]
    print(f"jump within 0.3 s before to 2.2 s after the centre: {len(jumps)} of {len(fast)}; "
          f"within -0.21..+0.5 s: {len(near)}")
    describe("jump_dt in -0.21..+0.5 s (owner median 0.026)", near)
    describe("jump_dt all", jumps)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "lead_times_rows.json"
    out.write_text(json.dumps(rows), encoding="utf-8")
