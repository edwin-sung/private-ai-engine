"""Offline log of what each recorded run passed, and the charge (and so time) it left on the road.

Replays a run's saved telemetry through the lane perception and the advisor's obstacle tracker, notes every look's
sprites per lane (cones, rival cars, trails, strips) and flags three kinds of missed opportunity:

- drafting: a rival car's trail in a lane the car could reach, with the rival inside the HUD's drafting reach but
  not yet too close to leave, while the car was not drafting and had no strip to ride;
- vaults: a rival car passing the car in a neighbouring lane with the car's own lane clear and no strip near,
  with no jump key sent for it (a vault gives +0.2 % charge);
- setbacks: hits and strips lost, as read from the HUD.

Charge after the Dover stop is what decides the finish, since the stop refills the car to about 70 % whatever it
had. The estimate of the time it is worth assumes the car slows by about 53 km/h per second once empty, which
costs about EMPTY_LOSS_S_PER_S2 * (seconds short of the line)^2 (fitted to the 2 Dec 2026 finishes).

Usage: python opportunities.py [--latest N | STAMP ...]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

import strategy
from strategy import AdvisorParams, HudState, StrategyAdvisor, bound_advisor_params

TELEMETRY_DIR = Path(__file__).parent / "logs" / "telemetry"
OUT_DIR = Path(__file__).parent / "logs" / "opportunities"

DOVER_KM = 1239.0
TRAIL_LEVEL = 0.3
DRAFT_REACH_S = 1.0  # the HUD shows drafting only behind a rival car this close
DRAFT_EXIT_S = 0.3  # the car has to leave a rival's lane about this long before reaching it
STRIP_PRIORITY_S = 1.0  # a strip in the car's lane this soon comes before any trail or vault
VAULT_CLEAR_S = 0.8  # the car's own lane must stay clear this long for a vault
VAULT_JUMP_LOOKBACK_S = 0.8  # a jump key this long before a pass counts as an attempt
VAULT_PCT = 0.2
# Charge saved per second of drafting, measured at full speed with no strip, hit or downhill (Dec 2026 runs).
DRAFT_SAVING_PCT_S = {1: 1.5, 2: 0.4}
DRAIN_PCT_S = 2.12  # charge use per second at full speed in the second leg
LINE_S = 134.4  # when a clean run that never ran out would cross the line
EMPTY_LOSS_S_PER_S2 = 0.06


@dataclass
class Look:
    t: float
    run_s: float
    km: float
    charge: float | None
    drafting: bool
    downhill: bool
    kmh: float
    lane: int
    trail: list[float]
    rival: list[bool]  # the nearest obstacle ahead in each lane is a rival car
    until: list[float]  # seconds until that obstacle reaches the car (inf if none)
    strip_s: list[float | None]  # seconds until the nearest strip ahead reaches the car
    strip_here: list[bool]
    obstacles: list[list[tuple[float, float]]] = field(default_factory=list)  # (gap px, length px) per lane


@dataclass
class Opportunity:
    kind: str  # "draft", "vault"
    run_s: float
    leg: int
    lane: int
    seconds: float = 0.0  # drafting time missed
    pct: float = 0.0  # charge it was worth


def leg_of(look: Look) -> int:
    return 2 if look.km >= DOVER_KM else 1


def missed_drafting(looks: list[Look]) -> list[Opportunity]:
    """Stretches of looks where a reachable trail had its rival inside drafting reach and the car was not drafting."""
    found: list[Opportunity] = []
    for previous, look in zip(looks, looks[1:]):
        dt = look.t - previous.t
        if dt <= 0 or dt > 0.5 or look.drafting:
            continue
        own = look.lane
        if look.strip_here[own] or (look.strip_s[own] is not None and look.strip_s[own] <= STRIP_PRIORITY_S):
            continue
        lanes = [
            k
            for k in range(len(look.trail))
            if k != own
            and look.rival[k]
            and look.trail[k] >= TRAIL_LEVEL
            and DRAFT_EXIT_S <= look.until[k] <= DRAFT_REACH_S
            and _reachable(look, own, k)
        ]
        if not lanes:
            continue
        leg = leg_of(look)
        seconds = min(dt, 0.25)
        if found and found[-1].kind == "draft" and found[-1].lane == lanes[0] and look.run_s - found[-1].run_s - found[-1].seconds < 0.3:
            found[-1].seconds += seconds
            found[-1].pct += seconds * DRAFT_SAVING_PCT_S[leg]
            continue
        found.append(Opportunity("draft", look.run_s, leg, lanes[0], seconds, seconds * DRAFT_SAVING_PCT_S[leg]))
    return found


def _reachable(look: Look, own: int, lane: int) -> bool:
    if abs(lane - own) == 1:
        return True
    middle = (lane + own) // 2
    return look.until[middle] >= 0.5


def missed_vaults(looks: list[Look], jumps: list[float]) -> list[Opportunity]:
    """Rival cars passing in a neighbouring lane with the car free to vault them, and no jump key sent for them."""
    found: list[Opportunity] = []
    for previous, look in zip(looks, looks[1:]):
        own = look.lane
        for k in (own - 1, own + 1):
            if not 0 <= k < len(look.trail):
                continue
            # The rival that was about to reach the car is beside or behind it at this look.
            if not (previous.rival[k] and 0.0 < previous.until[k] <= 0.6 and look.until[k] > previous.until[k] + 0.3):
                continue
            if look.downhill or look.kmh < 300 or look.until[own] < VAULT_CLEAR_S:
                continue
            if look.strip_here[own] or (look.strip_s[own] is not None and look.strip_s[own] <= STRIP_PRIORITY_S):
                continue
            if any(look.t - VAULT_JUMP_LOOKBACK_S <= jump <= look.t for jump in jumps):
                continue
            found.append(Opportunity("vault", look.run_s, leg_of(look), k, pct=VAULT_PCT))
    return found


def empty_loss_s(empty_at: float | None) -> float:
    """Time lost to rolling with no charge before the line."""
    if empty_at is None:
        return 0.0
    short = max(0.0, LINE_S - empty_at)
    return EMPTY_LOSS_S_PER_S2 * short * short


def time_value_s(empty_at: float | None, pct: float) -> float:
    """Finish time saved by `pct` more charge after the Dover stop, for a run that emptied at `empty_at`."""
    if empty_at is None:
        return 0.0
    return empty_loss_s(empty_at) - empty_loss_s(empty_at + pct / DRAIN_PCT_S)


def replay(stem: str, params: AdvisorParams) -> tuple[list[Look], dict]:
    data = np.load(TELEMETRY_DIR / f"{stem}.npz")
    meta = json.loads((TELEMETRY_DIR / f"{stem}.json").read_text())
    hud = meta["hud"]
    fields = set(HudState.__dataclass_fields__)
    advisor = StrategyAdvisor(params)
    looks: list[Look] = []
    for i, now in enumerate(data["t"]):
        now = float(now)
        view = strategy.build_lane_view(data["capture"][i], None, 0, meta["canvas_height"], tuple(data["dividers"][i]))
        scroll = float(data["scroll_px_s"][i])
        view = replace(view, player_lane=int(data["player_lane"][i]), scroll_px_s=scroll)
        row = hud[i]
        advisor.act(view, HudState(**{k: v for k, v in row.items() if k in fields}), now)
        if row.get("run_time_s") is None:
            continue
        until = [advisor.obstacles.until(k, now) for k in range(len(view.lanes))]
        looks.append(
            Look(
                t=now,
                run_s=float(row["run_time_s"]),
                km=float(row.get("distance_km") or 0.0),
                charge=row.get("charge_fine_pct"),
                drafting=bool(row.get("drafting")),
                downhill=bool(row.get("downhill")),
                kmh=float(row.get("velocity_kmh") or 0.0),
                lane=int(data["player_lane"][i]),
                trail=[round(max(lane.trail, lane.trail_here), 2) for lane in view.lanes],
                rival=[not advisor._short(k) and until[k] < 9 for k in range(len(view.lanes))],
                until=[round(u, 3) if u < 9 else float("inf") for u in until],
                strip_s=[
                    None if lane.strip_gap is None or not scroll else round(lane.strip_gap / scroll, 3)
                    for lane in view.lanes
                ],
                strip_here=[lane.strip_here >= 0.15 for lane in view.lanes],
                obstacles=[[(round(g, 1), round(n, 1)) for g, n in lane.obstacles] for lane in view.lanes],
            )
        )
    return looks, meta


def summarise(stem: str, looks: list[Look], meta: dict) -> dict:
    jumps = [e["t"] for e in meta["events"] if e["event"] == "key JUMP"]
    drafts = missed_drafting(looks)
    vaults = missed_vaults(looks, jumps)
    hud = meta["hud"]
    spare = [r.get("spare_hits") for r in hud if r.get("spare_hits") is not None]
    hits = sum(1 for a, b in zip(spare, spare[1:]) if b < a)
    empty_at = next(
        (l.run_s for l in looks if l.km >= DOVER_KM and l.charge is not None and l.charge <= 0.0), None
    )
    drafted = {leg: sum(b.t - a.t for a, b in zip(looks, looks[1:]) if b.drafting and leg_of(b) == leg) for leg in (1, 2)}
    leg2_pct = sum(o.pct for o in drafts + vaults if o.leg == 2)
    last = looks[-1] if looks else None
    return {
        "run": stem,
        "reason": meta.get("reason"),
        "km": last.km if last else None,
        "run_s": last.run_s if last else None,
        "hits": hits,
        "drafted_s": {str(k): round(v, 2) for k, v in drafted.items()},
        "missed_draft_s": {str(leg): round(sum(o.seconds for o in drafts if o.leg == leg), 2) for leg in (1, 2)},
        "missed_vaults": {str(leg): sum(1 for o in vaults if o.leg == leg) for leg in (1, 2)},
        "leg2_pct": round(leg2_pct, 2),
        "empty_at": empty_at,
        "time_value_s": round(time_value_s(empty_at, leg2_pct), 3),
        "opportunities": [o.__dict__ for o in drafts + vaults],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stamps", nargs="*", help="telemetry stamps, e.g. 20261204T210403Z")
    parser.add_argument("--latest", type=int, help="the latest N runs that reached the Dover stop")
    args = parser.parse_args()
    stamps = list(args.stamps)
    if args.latest:
        for path in sorted(TELEMETRY_DIR.glob("*.json"), reverse=True):
            hud = json.loads(path.read_text()).get("hud") or []
            if (TELEMETRY_DIR / f"{path.stem}.npz").exists() and any((r.get("distance_km") or 0) >= DOVER_KM for r in hud):
                stamps.append(path.stem)
            if len(stamps) >= args.latest:
                break
    params = bound_advisor_params(AdvisorParams())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for stem in stamps:
        looks, meta = replay(stem, params)
        summary = summarise(stem, looks, meta)
        record = {**summary, "looks": [l.__dict__ for l in looks]}
        (OUT_DIR / f"{stem}.json").write_text(json.dumps(record, default=lambda x: None if x == float("inf") else x))
        rows.append(summary)
        print(
            f"{stem} {summary['reason']:>13} {summary['km']:>6} km {summary['run_s']:>6} s hits {summary['hits']}"
            f" | drafted L1 {summary['drafted_s']['1']:5.1f}s L2 {summary['drafted_s']['2']:4.1f}s"
            f" | missed draft L1 {summary['missed_draft_s']['1']:4.1f}s L2 {summary['missed_draft_s']['2']:4.1f}s"
            f" | missed vaults L1 {summary['missed_vaults']['1']:2d} L2 {summary['missed_vaults']['2']:2d}"
            f" | L2 +{summary['leg2_pct']:4.2f}% -> {summary['time_value_s']:.2f}s (empty {summary['empty_at']})"
        )
    if rows:
        n = len(rows)
        print(
            f"mean over {n}: missed draft L2 {sum(r['missed_draft_s']['2'] for r in rows) / n:.2f}s,"
            f" missed vaults L2 {sum(r['missed_vaults']['2'] for r in rows) / n:.1f},"
            f" L2 charge {sum(r['leg2_pct'] for r in rows) / n:.2f}%, worth {sum(r['time_value_s'] for r in rows) / n:.2f}s"
        )


if __name__ == "__main__":
    main()
