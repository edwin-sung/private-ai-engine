import ctypes
import sys

import pytest

from formula_e_agent.control.keyboard import (
    KeyDeliveryError,
    KeyEvent,
    SendInputKeyboard,
    to_native_inputs,
)


def recording_keyboard(result=lambda events: len(events)):
    sent: list[tuple[KeyEvent, ...]] = []

    def send(events):
        sent.append(events)
        return result(events)

    return SendInputKeyboard(send), sent


def test_maps_only_the_three_driving_keys_with_distinct_press_and_release_events():
    keyboard, sent = recording_keyboard()

    for key in ("Up", "Down", "Space"):
        keyboard.down(key)
        keyboard.up(key)

    assert [
        (event.virtual_key, event.scan_code, event.extended, event.key_up)
        for events in sent for event in events
    ] == [
        (0x26, 0x48, True, False), (0x26, 0x48, True, True),
        (0x28, 0x50, True, False), (0x28, 0x50, True, True),
        (0x20, 0x39, False, False), (0x20, 0x39, False, True),
    ]
    assert all(len(events) == 1 for events in sent)


@pytest.mark.parametrize("key", ["Left", "up", "", " Up", "Enter", None, 38, b"Up"])
def test_unsupported_keys_send_nothing_in_either_direction(key):
    keyboard, sent = recording_keyboard()

    with pytest.raises(ValueError):
        keyboard.down(key)
    with pytest.raises(ValueError):
        keyboard.up(key)

    assert sent == []


@pytest.mark.parametrize("delivered", [0, 2, -1, True, None])
def test_unconfirmed_delivery_is_an_error_for_press_and_release(delivered):
    keyboard, _ = recording_keyboard(lambda events: delivered)

    with pytest.raises(KeyDeliveryError):
        keyboard.down("Up")
    with pytest.raises(KeyDeliveryError):
        keyboard.up("Up")


def test_sender_failures_propagate_without_being_hidden():
    def fail(events):
        raise OSError("blocked")

    with pytest.raises(OSError, match="blocked"):
        SendInputKeyboard(fail).down("Space")


def test_native_inputs_carry_key_codes_and_flags():
    keyboard, sent = recording_keyboard()
    keyboard.down("Up")
    keyboard.up("Space")

    press = to_native_inputs(sent[0])
    release = to_native_inputs(sent[1])

    assert len(press) == len(release) == 1
    assert (press[0].type, press[0].union.ki.wVk, press[0].union.ki.wScan) == (1, 0x26, 0x48)
    assert press[0].union.ki.dwFlags == 0x1
    assert (release[0].union.ki.wVk, release[0].union.ki.wScan) == (0x20, 0x39)
    assert release[0].union.ki.dwFlags == 0x2


def test_native_input_size_matches_the_windows_layout():
    from formula_e_agent.control.keyboard import _Input

    assert ctypes.sizeof(_Input) == (40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only adapter")
def test_windows_adapter_can_be_built_without_sending_input():
    assert isinstance(SendInputKeyboard.windows(), SendInputKeyboard)


@pytest.mark.skipif(sys.platform == "win32", reason="Only applies away from Windows")
def test_windows_adapter_is_refused_elsewhere():
    with pytest.raises(RuntimeError):
        SendInputKeyboard.windows()
