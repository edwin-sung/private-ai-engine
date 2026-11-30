from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass

_KEYEVENTF_EXTENDEDKEY = 0x1
_KEYEVENTF_KEYUP = 0x2
_INPUT_KEYBOARD = 1


class KeyDeliveryError(RuntimeError):
    """Windows did not confirm that every requested key event was injected."""


@dataclass(frozen=True)
class KeyEvent:
    virtual_key: int
    scan_code: int
    extended: bool
    key_up: bool


_KEYS = {
    "Up": (0x26, 0x48, True),
    "Down": (0x28, 0x50, True),
    "Space": (0x20, 0x39, False),
}


class _MouseInput(ctypes.Structure):
    _fields_ = (
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    )


class _KeybdInput(ctypes.Structure):
    _fields_ = (
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    )


class _HardwareInput(ctypes.Structure):
    _fields_ = (
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    )


class _InputUnion(ctypes.Union):
    # The mouse member is unused but fixes the union size SendInput validates.
    _fields_ = (("mi", _MouseInput), ("ki", _KeybdInput), ("hi", _HardwareInput))


class _Input(ctypes.Structure):
    _fields_ = (("type", wintypes.DWORD), ("union", _InputUnion))


def to_native_inputs(events: tuple[KeyEvent, ...]) -> ctypes.Array[_Input]:
    items = []
    for event in events:
        flags = (_KEYEVENTF_EXTENDEDKEY if event.extended else 0) | (
            _KEYEVENTF_KEYUP if event.key_up else 0
        )
        item = _Input(type=_INPUT_KEYBOARD)
        item.union.ki = _KeybdInput(
            wVk=event.virtual_key, wScan=event.scan_code, dwFlags=flags, time=0, dwExtraInfo=0
        )
        items.append(item)
    return (_Input * len(items))(*items)


class SendInputKeyboard:
    """Inject the three driving keys. It targets whatever window is in the foreground.

    Nothing here checks consent, focus or safety. Use it only behind GuardedInput.
    """

    def __init__(self, send: Callable[[tuple[KeyEvent, ...]], int]) -> None:
        self._send = send

    @classmethod
    def windows(cls) -> SendInputKeyboard:
        if sys.platform != "win32":
            raise RuntimeError("SendInput is only available on Windows.")
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(_Input), ctypes.c_int)
        user32.SendInput.restype = wintypes.UINT

        def send(events: tuple[KeyEvent, ...]) -> int:
            inputs = to_native_inputs(events)
            return int(user32.SendInput(len(inputs), inputs, ctypes.sizeof(_Input)))

        return cls(send)

    def down(self, key: str) -> None:
        self._deliver(key, key_up=False)

    def up(self, key: str) -> None:
        self._deliver(key, key_up=True)

    def _deliver(self, key: str, *, key_up: bool) -> None:
        if not isinstance(key, str) or key not in _KEYS:
            raise ValueError("Unsupported driving key.")
        virtual_key, scan_code, extended = _KEYS[key]
        events = (KeyEvent(virtual_key, scan_code, extended, key_up),)
        delivered = self._send(events)
        if type(delivered) is not int or delivered != len(events):
            raise KeyDeliveryError("Windows did not confirm the key event was delivered.")
