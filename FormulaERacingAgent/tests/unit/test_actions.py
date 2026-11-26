from dataclasses import replace

import pytest

from formula_e_agent.control.actions import GuardedInput
from formula_e_agent.control.run_guard import RunSafetyContext
from formula_e_agent.perception.game_state import GameScreen


SAFE = RunSafetyContext(
    owner_enabled=True, organiser_permission=True, visible=True, screen=GameScreen.RUNNING,
    frame_age_ms=10, hits_taken=0, native_foreground_verified=True,
    run_consent_active=True, capture_freshness_verified=True,
)


class FakeKeyboard:
    def __init__(self):
        self.events = []
        self.fail_down = False
        self.fail_up = False

    def down(self, key):
        self.events.append(("down", key))
        if self.fail_down:
            raise RuntimeError("down failed")

    def up(self, key):
        self.events.append(("up", key))
        if self.fail_up:
            raise RuntimeError("up failed")


@pytest.mark.parametrize(("action", "key"), [
    ("lane_up", "Up"), ("lane_down", "Down"), ("jump", "Space"),
])
def test_safe_actions_map_only_to_approved_keys(action, key):
    keyboard = FakeKeyboard()
    control = GuardedInput(keyboard, read_safety=lambda: SAFE)
    assert control.hold(action).allowed
    control.release_all()
    assert keyboard.events == [("down", key), ("up", key)]


@pytest.mark.parametrize("state", [
    replace(SAFE, screen=GameScreen.RESULT),
    replace(SAFE, screen=GameScreen.PAUSED),
    replace(SAFE, frame_age_ms=100),
    replace(SAFE, run_consent_active=False),
    replace(SAFE, native_foreground_verified=False),
    replace(SAFE, organiser_permission=False),
    replace(SAFE, hits_taken=1),
])
def test_denied_state_sends_no_keydown(state):
    keyboard = FakeKeyboard()
    control = GuardedInput(keyboard, read_safety=lambda: state)
    assert not control.hold("jump").allowed
    assert keyboard.events == []


def test_guard_loss_releases_held_key_before_denying_next_action():
    keyboard = FakeKeyboard()
    current = [SAFE]
    control = GuardedInput(keyboard, read_safety=lambda: current[0])
    assert control.hold("lane_up").allowed
    current[0] = replace(SAFE, screen=GameScreen.RESULT)
    assert not control.hold("jump").allowed
    assert keyboard.events == [("down", "Up"), ("up", "Up")]


def test_safety_read_failure_releases_held_keys_and_propagates():
    keyboard = FakeKeyboard()
    current = [SAFE]

    def read_safety():
        if current[0] is None:
            raise RuntimeError("safety unavailable")
        return current[0]

    control = GuardedInput(keyboard, read_safety=read_safety)
    control.hold("jump")
    current[0] = None
    with pytest.raises(RuntimeError, match="safety unavailable"):
        control.refresh()
    assert keyboard.events == [("down", "Space"), ("up", "Space")]


def test_failed_keydown_is_followed_by_release():
    keyboard = FakeKeyboard()
    keyboard.fail_down = True
    control = GuardedInput(keyboard, read_safety=lambda: SAFE)
    with pytest.raises(RuntimeError, match="down failed"):
        control.hold("jump")
    assert keyboard.events == [("down", "Space"), ("up", "Space")]


def test_failed_release_remains_pending_for_retry():
    keyboard = FakeKeyboard()
    control = GuardedInput(keyboard, read_safety=lambda: SAFE)
    control.hold("lane_up")
    keyboard.fail_up = True
    with pytest.raises(RuntimeError, match="up failed"):
        control.release_all()
    keyboard.fail_up = False
    control.release_all()
    assert keyboard.events == [("down", "Up"), ("up", "Up"), ("up", "Up")]


def test_failed_release_must_be_retried_before_any_new_keydown():
    keyboard = FakeKeyboard()
    control = GuardedInput(keyboard, read_safety=lambda: SAFE)
    control.hold("lane_up")
    keyboard.fail_up = True
    with pytest.raises(RuntimeError, match="up failed"):
        control.release_all()
    with pytest.raises(RuntimeError, match="up failed"):
        control.hold("lane_up")
    assert keyboard.events == [("down", "Up"), ("up", "Up"), ("up", "Up")]
    keyboard.fail_up = False
    assert control.hold("lane_down").allowed
    assert keyboard.events[-2:] == [("up", "Up"), ("down", "Down")]


def test_invalid_action_is_never_sent():
    keyboard = FakeKeyboard()
    control = GuardedInput(keyboard, read_safety=lambda: SAFE)
    with pytest.raises(ValueError, match="action"):
        control.hold("restart")
    assert keyboard.events == []
