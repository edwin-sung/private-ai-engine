"""Replays the lane tracker on stored runs with the landing lookback, and with a variant that also accepts the
landing lane before the estimated landing once `needed` looks in a row of the flight's end agree.

usage: tracker_sim2.py <stem_prefix> [<stem_prefix> ...]
For each jump, compares the looks in [land - lookback, land + 0.6] on which the variant reads a lane the current
tracker does not with the lane the car settled in (camera majority 0.1-0.6 s after the landing).
"""
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

from analysis_paths import TELE  # noqa: E402  (also puts the harness and lead_times on sys.path)
import config  # noqa: E402
import strategy  # noqa: E402
from lead_times import live_canvas_height  # noqa: E402
from strategy import JUMP, MOVE_DOWN, MOVE_UP, AdvisorParams, air_time_s, build_lane_view  # noqa: E402

LOOKBACK = config.MANUAL_VAULT_LOOKBACK_S
ACTIONS = {"key JUMP": JUMP, "key MOVE UP": MOVE_UP, "key MOVE DOWN": MOVE_DOWN}


class Early(strategy.PlayerLaneTracker):
    def update(self, seen, now):
        if self.lane is None:
            self.lane = seen
            return self.lane
        landing = self.landing_confirm_frames is not None and now < self._landed_at + self.landing_window_s
        landing_soon = (
            landing
            and self._landed_at - self.landing_lookback_s <= now < self._landed_at
            and self._ignore_until <= self._landed_at
        )
        if seen is None or (now < self._ignore_until and not landing_soon) or seen == self.lane:
            self._candidate, self._count, self._air_count = None, 0, 0
            return self.lane
        if seen != self._candidate:
            self._candidate, self._count, self._air_count = seen, 0, 0
        self._count += 1
        self._air_count += int(landing_soon)
        needed = self.confirm_frames
        if landing:
            needed = self.landing_confirm_frames + (1 if self._air_count else 0)
        if self._count >= needed and (now >= self._ignore_until or landing_soon):
            self.lane, self._candidate, self._count, self._air_count = seen, None, 0, 0
        return self.lane


def make(cls):
    return cls(landing_confirm_frames=config.MANUAL_VAULT_CONFIRM_FRAMES,
               landing_window_s=config.MANUAL_VAULT_LANDING_WINDOW_S, landing_lookback_s=LOOKBACK)


stats = Counter()
for prefix in sys.argv[1:]:
    for path in sorted(glob.glob(os.path.join(TELE, prefix + "*.json"))):
        stem = os.path.basename(path)[:-5]
        data = json.load(open(path, encoding="utf-8"))
        npz = np.load(os.path.join(TELE, stem + ".npz"), allow_pickle=True)
        t, cap, divs = npz["t"], npz["capture"], npz["dividers"]
        hud = data["hud"]
        n = min(len(t), len(hud))
        height = live_canvas_height(npz, data)
        votes = [build_lane_view(cap[i], None, 0, height, tuple(float(v) for v in divs[i])).player_lane
                 for i in range(n)]
        keys = [(e["t"], ACTIONS[e["event"]]) for e in data["events"] if e["event"] in ACTIONS]
        cur, early = make(strategy.PlayerLaneTracker), make(Early)
        lanes_cur, lanes_early, lands = [], [], []
        k = 0
        for i in range(n):
            while k < len(keys) and keys[k][0] <= t[i]:
                kt, action = keys[k]
                j = max(0, int(np.searchsorted(t, kt)) - 1)
                air = air_time_s(AdvisorParams(), hud[j]["velocity_kmh"]) + config.MANUAL_VAULT_SETTLE_S
                cur.press(action, kt, air)
                early.press(action, kt, air)
                if action == JUMP:
                    lands.append((kt, kt + air))
                k += 1
            lanes_cur.append(cur.update(votes[i], float(t[i])))
            lanes_early.append(early.update(votes[i], float(t[i])))
        stats["looks"] += n
        stats["differs_total"] += sum(1 for i in range(n) if lanes_cur[i] != lanes_early[i])
        for kt, land in lands:
            idx = [i for i in range(n) if land + 0.1 <= t[i] <= land + 0.6]
            settle = [votes[i] for i in idx if votes[i] is not None]
            if len(settle) < 2:
                continue
            lane, count = Counter(settle).most_common(1)[0]
            if count < 0.75 * len(settle):
                continue
            nxt = next((kt2 for kt2, _a in keys if kt2 > kt), np.inf)
            window = [i for i in range(n) if land - LOOKBACK <= t[i] <= min(land + 0.6, nxt)]
            first = True
            for i in window:
                if lanes_early[i] != lanes_cur[i]:
                    ok = lanes_early[i] == lane
                    stats["differs_" + ("settled" if ok else "WRONG")] += 1
                    if first:
                        stats["jumps_early_" + ("settled" if ok else "WRONG")] += 1
                        print(f"{stem} jump {kt:6.2f} land {land:6.2f} t={t[i]:.2f} ({t[i] - land:+.2f}) early {lanes_early[i]} "
                              f"cur {lanes_cur[i]} settled {lane}" + ("" if ok else "  WRONG"))
                        first = False
print(dict(stats))
