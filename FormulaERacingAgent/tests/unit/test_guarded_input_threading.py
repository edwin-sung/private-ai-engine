import threading

from formula_e_agent.control.actions import GuardedInput
from formula_e_agent.control.run_guard import RunSafetyContext
from formula_e_agent.perception.game_state import GameScreen

SAFE = RunSafetyContext(
    owner_enabled=True, organiser_permission=True, visible=True, screen=GameScreen.RUNNING,
    frame_age_ms=10, hits_taken=0, native_foreground_verified=True,
    run_consent_active=True, capture_freshness_verified=True,
)


class Keyboard:
    def __init__(self):
        self.events = []

    def down(self, key):
        self.events.append(("down", key))

    def up(self, key):
        self.events.append(("up", key))


def test_stop_from_another_thread_is_not_blocked_by_a_stalled_safety_read():
    keyboard = Keyboard()
    entered, proceed = threading.Event(), threading.Event()
    reads = []

    def read_safety():
        reads.append(1)
        if len(reads) == 2:
            entered.set()
            assert proceed.wait(5.0)
        return SAFE

    control = GuardedInput(keyboard, read_safety=read_safety)
    assert control.hold("lane_up").allowed
    result = []
    worker = threading.Thread(target=lambda: result.append(control.hold("jump")))
    worker.start()
    assert entered.wait(5.0)

    stopper = threading.Thread(target=control.stop)
    stopper.start()
    stopper.join(2.0)
    assert not stopper.is_alive()
    assert keyboard.events == [("down", "Up"), ("up", "Up")]

    proceed.set()
    worker.join(5.0)

    assert not worker.is_alive()
    assert not result[0].allowed
    assert keyboard.events == [("down", "Up"), ("up", "Up")]


def test_nothing_is_pressed_after_a_concurrent_stop_completes():
    keyboard = Keyboard()
    control = GuardedInput(keyboard, read_safety=lambda: SAFE)
    control.stop()

    assert not control.hold("jump").allowed
    assert keyboard.events == []
