import math
from dataclasses import replace

import pytest

from formula_e_agent.perception.game_state import GameScreen
from formula_e_agent.perception.hud import HudObservation
from formula_e_agent.perception.running_check import (
    RunningSample,
    collect_running_samples,
    replay_running_samples,
    samples_to_records,
    summarise_running_samples,
    timeline_from_records,
)
from formula_e_agent.perception.running_state import RunningStateTracker

MS = 1_000_000
STALL = 500 * MS


def hud(run_time=1.0, **overrides):
    values = dict(charge_percent=80.0, power_kw=10.0, velocity_kmh=50.0, run_time_seconds=run_time,
                  distance_km=1.0)
    values.update(overrides)
    return HudObservation(**values)


def timeline(*pairs):
    return [(at_ms * MS, observation) for at_ms, observation in pairs]


def replay(*pairs, stall_ns=STALL):
    return replay_running_samples(timeline(*pairs), RunningStateTracker(stall_ns=stall_ns))


class SimulatedPage:
    def __init__(self, observations):
        self.now = 1_000 * MS
        self._observations = iter(observations)
        self.sleeps = []

    def clock(self):
        self.now += 2 * MS
        return self.now

    def read_hud(self):
        return next(self._observations)

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += round(seconds * 1_000_000_000)


def test_collection_reads_at_the_interval_until_the_duration_has_passed():
    observations = [hud(1.0 + 0.1 * index) for index in range(50)]
    page = SimulatedPage(observations)

    samples = collect_running_samples(
        page.read_hud, RunningStateTracker(), duration_ns=1_000 * MS, interval_ns=100 * MS,
        clock=page.clock, sleep=page.sleep,
    )

    assert 10 <= len(samples) <= 11
    assert all(pause == 0.1 for pause in page.sleeps)
    assert samples[0].screen is GameScreen.UNKNOWN
    assert samples[-1].screen is GameScreen.RUNNING
    assert [s.observed_at_ns for s in samples] == sorted(s.observed_at_ns for s in samples)


def test_collection_keeps_the_hud_exactly_as_read():
    original = hud(1.0)
    page = SimulatedPage([original] * 20)

    samples = collect_running_samples(
        page.read_hud, RunningStateTracker(), duration_ns=10 * MS, interval_ns=MS,
        clock=page.clock, sleep=page.sleep,
    )

    assert samples[0].hud is original


@pytest.mark.parametrize(("duration_ns", "interval_ns"), [(0, MS), (MS, 0), (-1, MS), (MS, True)])
def test_collection_needs_positive_whole_nanosecond_durations(duration_ns, interval_ns):
    with pytest.raises(ValueError):
        collect_running_samples(
            lambda: hud(), RunningStateTracker(), duration_ns=duration_ns, interval_ns=interval_ns
        )


def test_a_steady_run_reports_no_dropouts_and_a_regular_progress_cadence():
    samples = replay(*((index * 100, hud(1.0 + index * 0.1)) for index in range(20)))

    report = summarise_running_samples(samples, stall_ns=STALL, expectation="running")

    assert report["samples"] == 20
    assert report["screens"] == {"unknown": 1, "running": 19}
    assert report["running_samples"] == 19
    assert report["first_running_after_ms"] == 100
    assert report["dropout_samples"] == 0
    assert report["longest_dropout_ms"] == 0
    assert report["progress_gap_ms"]["max"] == 100
    assert report["observation_interval_ms"]["median"] == 100
    assert report["invariant_violations"] == 0
    assert report["run_time_regressions"] == 0
    assert report["expectation_met"] is True


def test_a_frozen_clock_never_reports_running_and_meets_a_not_running_expectation():
    samples = replay(*((index * 100, hud(5.0)) for index in range(10)))

    report = summarise_running_samples(samples, stall_ns=STALL, expectation="not_running")

    assert report["running_samples"] == 0
    assert report["first_running_after_ms"] is None
    assert report["expectation_met"] is True


def test_running_while_a_not_running_state_was_expected_fails_the_expectation():
    samples = replay((0, hud(1.0)), (100, hud(1.1)), (200, hud(1.2)))

    report = summarise_running_samples(samples, stall_ns=STALL, expectation="not_running")

    assert report["running_samples"] == 2
    assert report["expectation_met"] is False


def test_a_stall_after_running_is_a_dropout_with_its_duration():
    samples = replay(
        (0, hud(1.0)), (100, hud(1.1)), (200, hud(1.2)),
        (300, hud(1.2)), (400, hud(1.2)), (800, hud(1.2)), (900, hud(1.2)), (1000, hud(1.2)),
        (1100, hud(1.3)),
    )

    report = summarise_running_samples(samples, stall_ns=STALL, expectation="running")

    assert report["dropout_samples"] == 3
    assert report["dropout_stretches"] == 1
    assert report["longest_dropout_ms"] == 300
    assert report["expectation_met"] is False


def test_a_flicker_of_one_unreadable_hud_shows_as_a_dropout():
    partial = HudObservation(run_time_seconds=1.2)
    samples = replay((0, hud(1.0)), (100, hud(1.1)), (200, partial), (300, hud(1.3)), (400, hud(1.4)))

    report = summarise_running_samples(samples, stall_ns=STALL)

    assert report["dropout_samples"] == 2
    assert report["longest_dropout_ms"] == 200
    assert report["expectation_met"] is None


def test_overlay_screens_are_counted_by_name():
    paused = replace(hud(1.1), screen=GameScreen.PAUSED)
    samples = replay((0, hud(1.0)), (100, hud(1.1)), (200, paused), (300, paused))

    report = summarise_running_samples(samples, stall_ns=STALL)

    assert report["screens"] == {"unknown": 1, "running": 1, "paused": 2}


def test_run_time_going_backwards_is_counted():
    samples = replay((0, hud(5.0)), (100, hud(5.1)), (200, hud(0.0)), (300, hud(0.1)))

    report = summarise_running_samples(samples, stall_ns=STALL)

    assert report["run_time_regressions"] == 1


def test_a_running_label_without_recent_progress_is_an_invariant_violation():
    samples = [
        RunningSample(0, hud(1.0), GameScreen.UNKNOWN),
        RunningSample(100 * MS, hud(1.1), GameScreen.RUNNING),
        RunningSample(900 * MS, hud(1.1), GameScreen.RUNNING),
    ]

    report = summarise_running_samples(samples, stall_ns=STALL)

    assert report["invariant_violations"] == 1


def test_summary_of_nothing_is_refused():
    with pytest.raises(ValueError):
        summarise_running_samples([], stall_ns=STALL)


@pytest.mark.parametrize("expectation", ["paused", "", 1])
def test_unknown_expectations_are_refused(expectation):
    with pytest.raises(ValueError):
        summarise_running_samples(replay((0, hud())), stall_ns=STALL, expectation=expectation)


def test_a_recorded_timeline_replays_to_the_same_classification():
    live = replay(*((index * 100, hud(1.0 + index * 0.1)) for index in range(8)))

    records = samples_to_records(live)
    replayed = replay_running_samples(timeline_from_records(records), RunningStateTracker(stall_ns=STALL))

    assert [s.screen for s in replayed] == [s.screen for s in live]
    assert [s.hud for s in replayed] == [s.hud for s in live]
    assert [s.observed_at_ns for s in replayed] == [s.observed_at_ns for s in live]


def test_a_recorded_timeline_can_be_judged_with_another_stall_window():
    pairs = [(0, hud(1.0)), (100, hud(1.1)), (200, hud(1.1)), (300, hud(1.1)), (400, hud(1.1))]
    records = samples_to_records(replay(*pairs, stall_ns=STALL))

    tight = replay_running_samples(
        timeline_from_records(records), RunningStateTracker(stall_ns=150 * MS)
    )

    assert [s.screen for s in tight][1:] == [
        GameScreen.RUNNING, GameScreen.RUNNING, GameScreen.UNKNOWN, GameScreen.UNKNOWN
    ]


def test_records_keep_overlay_indicators_and_the_live_classification():
    paused = replace(hud(1.1), screen=GameScreen.PAUSED, visible_indicators=("SURGE",))
    records = samples_to_records(replay((0, hud(1.0)), (100, paused)))

    assert records[1]["hud"]["screen"] == "paused"
    assert records[1]["hud"]["visible_indicators"] == ["SURGE"]
    assert records[1]["classified_screen"] == "paused"
    assert timeline_from_records(records)[1][1] == paused


@pytest.mark.parametrize("record", [
    "not a record",
    {"hud": {}},
    {"observed_at_ns": True, "hud": {}},
    {"observed_at_ns": -1, "hud": {}},
    {"observed_at_ns": 1, "hud": {"screen": "elsewhere"}},
    {"observed_at_ns": 1, "hud": {"screen": "unknown", "charge_percent": "80"}},
    {"observed_at_ns": 1, "hud": {"screen": "unknown", "run_time_seconds": math.inf}},
    {"observed_at_ns": 1, "hud": {"screen": "unknown", "visible_indicators": "SURGE"}},
    {"observed_at_ns": 1, "hud": {"screen": "unknown", "visible_indicators": [1]}},
])
def test_malformed_records_are_refused(record):
    with pytest.raises(ValueError):
        timeline_from_records([record])


def test_records_must_be_a_list_in_time_order():
    good = {"observed_at_ns": 5, "hud": {"screen": "unknown"}}
    earlier = {"observed_at_ns": 4, "hud": {"screen": "unknown"}}

    with pytest.raises(ValueError):
        timeline_from_records({"observed_at_ns": 5})
    with pytest.raises(ValueError):
        timeline_from_records([good, earlier])
    with pytest.raises(ValueError):
        timeline_from_records([])
