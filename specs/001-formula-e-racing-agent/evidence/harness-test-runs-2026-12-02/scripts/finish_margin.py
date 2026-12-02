"""How marginal was each harness run at the end of the route? Reads logs\\telemetry\\<stem>.json (hud samples)."""
import json
import sys

from analysis_paths import TELE as TELEMETRY

STEMS = {
    "b1r1": "20261202T021049Z", "b1r2": "20261202T021317Z", "b1r3": "20261202T021552Z",
    "b1r4": "20261202T021828Z", "b1r5": "20261202T022105Z", "b2r1": "20261202T022408Z",
    "b2r2": "20261202T022638Z", "b2r3": "20261202T022910Z", "b2r4": "20261202T023138Z",
    "b2r5": "20261202T023420Z",
    "stopA": "20261202T015843Z", "stopB": "20261202T020056Z", "stopC": "20261202T020309Z",
}


def load(stem):
    data = json.loads((TELEMETRY / f"{stem}.json").read_text(encoding="utf-8"))
    return data["reason"], [s for s in data["hud"] if s.get("run_time_s") is not None and s.get("distance_km") is not None]


def at_distance(samples, km):
    for s in samples:
        if s["distance_km"] >= km:
            return s
    return None


def main(names):
    print(f"{'run':6} {'reason':9} {'end_t':>7} {'end_km':>8} | {'t@1300':>7} {'chg@1300':>8} | {'t@1400':>7} {'chg@1400':>8} | "
          f"{'empty_t':>7} {'empty_km':>8} {'v@empty':>7} | {'coast_s':>7}")
    for name in names:
        reason, samples = load(STEMS[name])
        last = samples[-1]
        a, b = at_distance(samples, 1300), at_distance(samples, 1400)
        empty = next((s for s in samples if s["charge_fine_pct"] is not None and s["charge_fine_pct"] <= 0.05), None)
        # time between the battery emptying and the end of the run: the part of the run spent coasting
        coast = (last["run_time_s"] - empty["run_time_s"]) if empty else 0.0

        def cell(s, key, width, fmt):
            return f"{s[key]:{width}{fmt}}" if s else " " * (width - 1) + "-"

        print(
            f"{name:6} {reason:9} {last['run_time_s']:7.2f} {last['distance_km']:8.1f} | "
            f"{cell(a, 'run_time_s', 7, '.2f')} {cell(a, 'charge_fine_pct', 8, '.1f')} | "
            f"{cell(b, 'run_time_s', 7, '.2f')} {cell(b, 'charge_fine_pct', 8, '.1f')} | "
            f"{cell(empty, 'run_time_s', 7, '.2f')} {cell(empty, 'distance_km', 8, '.1f')} "
            f"{cell(empty, 'velocity_kmh', 7, '.0f')} | {coast:7.2f}"
        )


if __name__ == "__main__":
    main(sys.argv[1:] or list(STEMS))
