from __future__ import annotations

import math
import time
from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from formula_e_agent.clock import now_ns
from formula_e_agent.perception.game_state import GameScreen
from formula_e_agent.perception.hud import HudObservation
from formula_e_agent.perception.running_state import RunningStateTracker
from formula_e_agent.reporting.distribution import describe

Expectation = Literal["running", "not_running"]
_NUMBER_FIELDS = (
    "charge_percent", "power_kw", "velocity_kmh", "run_time_seconds", "distance_km",
    "route_length_km",
)


@dataclass(frozen=True)
class RunningSample:
    observed_at_ns: int
    hud: HudObservation  # exactly as read, before the tracker classified it
    screen: GameScreen  # the tracker's classification


def _positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def collect_running_samples(
    read_hud: Callable[[], HudObservation],
    tracker: RunningStateTracker,
    *,
    duration_ns: int,
    interval_ns: int,
    clock: Callable[[], int] = now_ns,
    sleep: Callable[[float], None] = time.sleep,
) -> list[RunningSample]:
    """Read the HUD repeatedly and record how the tracker classified each reading.

    This only observes. The last sample is the first one taken at or after the duration.
    """
    if not _positive_int(duration_ns) or not _positive_int(interval_ns):
        raise ValueError("The duration and interval must be positive integer nanoseconds.")
    started_ns = clock()
    samples: list[RunningSample] = []
    while True:
        hud = read_hud()
        observed_at_ns = clock()
        samples.append(
            RunningSample(
                observed_at_ns, hud, tracker.observe(hud, observed_at_ns=observed_at_ns).screen
            )
        )
        if observed_at_ns - started_ns >= duration_ns:
            return samples
        sleep(interval_ns / 1_000_000_000)


def replay_running_samples(
    timeline: Sequence[tuple[int, HudObservation]], tracker: RunningStateTracker
) -> list[RunningSample]:
    return [
        RunningSample(at_ns, hud, tracker.observe(hud, observed_at_ns=at_ns).screen)
        for at_ns, hud in timeline
    ]


def _finite(value: object) -> bool:
    return (
        isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
    )


def summarise_running_samples(
    samples: Sequence[RunningSample],
    *,
    stall_ns: int,
    expectation: Expectation | None = None,
) -> dict[str, object]:
    """Describe how the tracker behaved on a recording; it cannot say what the game was doing.

    The expectation is the owner's statement of what the game was doing during the recording.
    """
    if not samples:
        raise ValueError("At least one sample is required.")
    if not _positive_int(stall_ns):
        raise ValueError("The stall window must be a positive integer number of nanoseconds.")
    if expectation not in (None, "running", "not_running"):
        raise ValueError("The expectation must be 'running', 'not_running' or omitted.")

    start_ns = samples[0].observed_at_ns
    intervals_ms = [
        (later.observed_at_ns - earlier.observed_at_ns) / 1_000_000
        for earlier, later in zip(samples, samples[1:])
    ]
    increase_times: list[int] = []
    regressions = 0
    previous: float | None = None
    for sample in samples:
        run_time = sample.hud.run_time_seconds
        if not _finite(run_time):
            previous = None
            continue
        if previous is not None:
            if run_time > previous:
                increase_times.append(sample.observed_at_ns)
            elif run_time < previous:
                regressions += 1
        previous = float(run_time)
    progress_gaps_ms = [
        (later - earlier) / 1_000_000 for earlier, later in zip(increase_times, increase_times[1:])
    ]

    violations = 0
    for sample in samples:
        if sample.screen is not GameScreen.RUNNING:
            continue
        index = bisect_left(increase_times, sample.observed_at_ns - stall_ns)
        if index >= len(increase_times) or increase_times[index] > sample.observed_at_ns:
            violations += 1

    running = [sample for sample in samples if sample.screen is GameScreen.RUNNING]
    dropout_samples = 0
    dropout_stretches = 0
    longest_dropout_ns = 0
    stretch_start_ns: int | None = None
    seen_running = False
    for sample in samples:
        if sample.screen is GameScreen.RUNNING:
            seen_running = True
            if stretch_start_ns is not None:
                longest_dropout_ns = max(longest_dropout_ns, sample.observed_at_ns - stretch_start_ns)
                stretch_start_ns = None
        elif seen_running:
            dropout_samples += 1
            if stretch_start_ns is None:
                stretch_start_ns = sample.observed_at_ns
                dropout_stretches += 1
    if stretch_start_ns is not None:
        longest_dropout_ns = max(longest_dropout_ns, samples[-1].observed_at_ns - stretch_start_ns)

    screens: dict[str, int] = {}
    for sample in samples:
        screens[sample.screen.value] = screens.get(sample.screen.value, 0) + 1

    met: bool | None = None
    if expectation == "not_running":
        met = not running
    elif expectation == "running":
        met = bool(running) and dropout_samples == 0

    return {
        "samples": len(samples),
        "duration_ms": (samples[-1].observed_at_ns - start_ns) / 1_000_000,
        "stall_ms": stall_ns / 1_000_000,
        "observation_interval_ms": describe(intervals_ms),
        "complete_hud_samples": sum(
            1
            for sample in samples
            if sample.hud.charge_percent is not None
            and sample.hud.velocity_kmh is not None
            and sample.hud.run_time_seconds is not None
        ),
        "screens": screens,
        "running_samples": len(running),
        "first_running_after_ms": (
            (running[0].observed_at_ns - start_ns) / 1_000_000 if running else None
        ),
        "dropout_samples": dropout_samples,
        "dropout_stretches": dropout_stretches,
        "longest_dropout_ms": longest_dropout_ns / 1_000_000,
        "progress_gap_ms": describe(progress_gaps_ms),
        "run_time_regressions": regressions,
        "invariant_violations": violations,
        "expectation": expectation,
        "expectation_met": met,
    }


def samples_to_records(samples: Sequence[RunningSample]) -> list[dict[str, object]]:
    return [
        {
            "observed_at_ns": sample.observed_at_ns,
            "hud": {
                **{name: getattr(sample.hud, name) for name in _NUMBER_FIELDS},
                "screen": sample.hud.screen.value,
                "visible_indicators": (
                    None if sample.hud.visible_indicators is None
                    else list(sample.hud.visible_indicators)
                ),
            },
            "classified_screen": sample.screen.value,
        }
        for sample in samples
    ]


def _hud_from_record(data: object) -> HudObservation:
    if not isinstance(data, dict):
        raise ValueError("Each record needs a HUD object.")
    try:
        screen = GameScreen(data["screen"])
    except (KeyError, ValueError) as error:
        raise ValueError("Each HUD needs a known screen name.") from error
    numbers: dict[str, float | None] = {}
    for name in _NUMBER_FIELDS:
        value = data.get(name)
        if value is not None and not _finite(value):
            raise ValueError(f"HUD field {name} must be a finite number or null.")
        numbers[name] = value
    indicators = data.get("visible_indicators")
    if indicators is not None and (
        not isinstance(indicators, list) or not all(isinstance(item, str) for item in indicators)
    ):
        raise ValueError("HUD indicators must be a list of text or null.")
    return HudObservation(
        **numbers,
        screen=screen,
        visible_indicators=None if indicators is None else tuple(indicators),
    )


def timeline_from_records(records: object) -> list[tuple[int, HudObservation]]:
    if not isinstance(records, list) or not records:
        raise ValueError("A recording is a non-empty list of records.")
    timeline: list[tuple[int, HudObservation]] = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each record must be an object.")
        observed_at_ns = record.get("observed_at_ns")
        if type(observed_at_ns) is not int or observed_at_ns < 0:
            raise ValueError("Each record needs a non-negative integer observed_at_ns.")
        if timeline and observed_at_ns <= timeline[-1][0]:
            raise ValueError("Records must be in strictly increasing time order.")
        timeline.append((observed_at_ns, _hud_from_record(record.get("hud"))))
    return timeline
