import threading

import pytest

from formula_e_agent.control.watchdog import LoopWatchdog

MS = 1_000_000


class Clock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        return self.now


def watchdog(release, clock, deadline_ms=250):
    return LoopWatchdog(release, deadline_ns=deadline_ms * MS, clock=clock)


def test_an_unarmed_watchdog_never_releases():
    clock, calls = Clock(), []
    dog = watchdog(lambda: calls.append(1), clock)
    clock.now = 10_000 * MS

    assert not dog.check() and calls == [] and not dog.tripped


def test_regular_beats_keep_control_alive():
    clock, calls = Clock(), []
    dog = watchdog(lambda: calls.append(1), clock)
    dog.arm()
    for _ in range(5):
        clock.now += 200 * MS
        assert dog.beat() and not dog.check()

    assert calls == []


def test_the_deadline_is_inclusive_and_a_miss_releases_exactly_once():
    clock, calls = Clock(), []
    dog = watchdog(lambda: calls.append(1), clock)
    dog.arm()
    clock.now = 250 * MS
    assert not dog.check()
    clock.now = 250 * MS + 1

    assert dog.check() and dog.tripped
    assert not dog.check()
    assert calls == [1]


def test_a_tripped_watchdog_cannot_be_revived_by_a_late_beat_or_rearm():
    clock, calls = Clock(), []
    dog = watchdog(lambda: calls.append(1), clock)
    dog.arm()
    clock.now = 300 * MS
    dog.check()

    assert not dog.beat()
    dog.arm()
    assert dog.tripped and not dog.beat()


def test_a_failed_release_is_retried_until_it_succeeds():
    clock, attempts = Clock(), []

    def release():
        attempts.append(1)
        if len(attempts) < 3:
            raise OSError("key up failed")

    dog = watchdog(release, clock)
    dog.arm()
    clock.now = 300 * MS

    assert dog.check() and isinstance(dog.release_error, OSError)
    assert not dog.release_confirmed
    dog.check()
    assert not dog.release_confirmed
    dog.check()
    assert dog.release_confirmed and dog.release_error is None
    dog.check()
    assert len(attempts) == 3


def test_a_clock_that_moves_backwards_fails_closed():
    clock, calls = Clock(), []
    dog = watchdog(lambda: calls.append(1), clock)
    clock.now = 500 * MS
    dog.arm()
    clock.now = 100 * MS

    assert dog.check() and calls == [1]


def test_disarming_stops_the_watch_without_releasing():
    clock, calls = Clock(), []
    dog = watchdog(lambda: calls.append(1), clock)
    dog.arm()
    dog.disarm()
    clock.now = 10_000 * MS

    assert not dog.check() and calls == []


@pytest.mark.parametrize("deadline", [0, -1, 1.5, True, None])
def test_invalid_deadlines_are_rejected(deadline):
    with pytest.raises(ValueError):
        LoopWatchdog(lambda: None, deadline_ns=deadline)


def test_the_background_thread_releases_a_stalled_loop():
    released = threading.Event()
    dog = LoopWatchdog(released.set, deadline_ns=30 * MS)
    dog.start(interval_seconds=0.005)
    try:
        assert released.wait(2.0)
    finally:
        dog.stop()

    assert dog.tripped and dog.release_confirmed


def test_the_background_thread_leaves_a_live_loop_alone():
    released = threading.Event()
    dog = LoopWatchdog(released.set, deadline_ns=500 * MS)
    dog.start(interval_seconds=0.005)
    try:
        for _ in range(10):
            assert dog.beat()
            released.wait(0.01)
    finally:
        dog.stop()

    assert not released.is_set() and not dog.tripped


def test_the_background_thread_survives_a_failing_release_and_stops_cleanly():
    attempts = []
    done = threading.Event()

    def release():
        attempts.append(1)
        if len(attempts) < 3:
            raise OSError("blocked")
        done.set()

    dog = LoopWatchdog(release, deadline_ns=10 * MS)
    dog.start(interval_seconds=0.005)
    try:
        assert done.wait(2.0)
    finally:
        dog.stop()

    assert dog.release_confirmed
