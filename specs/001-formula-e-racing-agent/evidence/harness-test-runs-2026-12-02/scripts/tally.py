"""Tally of the harness runs since the finish loop started, per arm (the `model` label), from the two CSV logs."""
import csv
import statistics
import sys
from collections import defaultdict

from analysis_paths import LOGS

SINCE = sys.argv[1] if len(sys.argv) > 1 else "2026-12-02T03:11"


def rows(name):
    with (LOGS / name).open(newline="", encoding="utf-8") as file:
        return [row for row in csv.DictReader(file) if row["timestamp"] >= SINCE]


def number(row, key):
    try:
        return float(row[key])
    except (KeyError, ValueError):
        return float("nan")


def main():
    evaluation = {row["timestamp"]: row for row in rows("evaluation.csv")}
    metrics = {row["timestamp"]: row for row in rows("driving-metrics.csv")}
    joined = []
    for stamp, row in sorted(evaluation.items()):
        merged = dict(row)
        near = [key for key in metrics if abs(_secs(key) - _secs(stamp)) < 2.0]
        if near:
            merged.update({k: v for k, v in metrics[near[0]].items() if k not in merged})
        joined.append(merged)

    print(f"{'timestamp':<26}{'arm':<26}{'outcome':<10}{'km':>8}{'time':>8}{'hits':>5}{'h_lc':>5}{'strips':>7}"
          f"{'draft':>7}{'chg+':>6}{'vault':>6}{'trailx':>7}")
    for row in joined:
        print(f"{row['timestamp'][:19]:<26}{row['model']:<26}{row['outcome']:<10}{number(row, 'distance_km'):>8.1f}"
              f"{number(row, 'run_time_s'):>8.2f}{number(row, 'hits'):>5.0f}{number(row, 'hits_after_lane_change'):>5.0f}"
              f"{number(row, 'strip_pickups'):>7.0f}{number(row, 'drafting_s'):>7.2f}"
              f"{number(row, 'charge_gained_pct'):>6.0f}{number(row, 'vault_attempts'):>6.0f}"
              f"{number(row, 'trail_early_exits'):>7.0f}")

    print()
    by_arm = defaultdict(list)
    for row in joined:
        by_arm[row["model"]].append(row)
    for arm, group in by_arm.items():
        finished = [row for row in group if row["outcome"] == "finished"]
        times = [number(row, "run_time_s") for row in finished]
        no_hit = [row for row in finished if number(row, "hits") == 0]
        print(f"{arm}: {len(group)} runs, {len(finished)} finished ({100 * len(finished) / len(group):.0f} %), "
              f"best {min(times):.2f} s, mean finish {statistics.mean(times):.2f} s; "
              f"{len(no_hit)} finished without a hit; "
              f"mean hits {statistics.mean(number(r, 'hits') for r in group):.2f}, "
              f"mean drafting {statistics.mean(number(r, 'drafting_s') for r in group):.1f} s, "
              f"mean strips {statistics.mean(number(r, 'strip_pickups') for r in group):.1f}"
              if finished else f"{arm}: {len(group)} runs, none finished")


def _secs(stamp):
    hours, minutes, seconds = stamp[11:19].split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


if __name__ == "__main__":
    main()
