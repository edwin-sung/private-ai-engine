from __future__ import annotations

import ctypes
import ntpath
import os
from ctypes import wintypes
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class WindowIdentity:
    handle: int
    process_id: int
    title: str
    executable_path: str


@dataclass(frozen=True)
class WindowFocusCheck:
    verified: bool
    reason: str


class WindowProbe(Protocol):
    def foreground_window(self) -> int: ...

    def is_window(self, handle: int) -> bool: ...

    def is_window_visible(self, handle: int) -> bool: ...

    def is_window_minimized(self, handle: int) -> bool: ...

    def is_window_cloaked(self, handle: int) -> bool: ...

    def window_process_id(self, handle: int) -> int: ...

    def window_title(self, handle: int) -> str: ...

    def process_executable(self, process_id: int) -> str: ...


class WindowActivationProbe(WindowProbe, Protocol):
    def activate_window(self, handle: int) -> bool: ...


class WindowsWindowProbe:
    def __init__(self) -> None:
        if os.name != "nt":
            raise OSError("Native window verification requires Windows.")
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
        self._user32.GetForegroundWindow.argtypes = []
        self._user32.GetForegroundWindow.restype = wintypes.HWND
        self._user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        self._user32.SetForegroundWindow.restype = wintypes.BOOL
        self._user32.IsWindow.argtypes = [wintypes.HWND]
        self._user32.IsWindow.restype = wintypes.BOOL
        self._user32.IsWindowVisible.argtypes = [wintypes.HWND]
        self._user32.IsWindowVisible.restype = wintypes.BOOL
        self._user32.IsIconic.argtypes = [wintypes.HWND]
        self._user32.IsIconic.restype = wintypes.BOOL
        self._dwmapi.DwmGetWindowAttribute.argtypes = [
            wintypes.HWND, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD
        ]
        self._dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long
        self._user32.GetWindowThreadProcessId.argtypes = [
            wintypes.HWND, ctypes.POINTER(wintypes.DWORD)
        ]
        self._user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        self._user32.GetWindowTextW.argtypes = [
            wintypes.HWND, wintypes.LPWSTR, ctypes.c_int
        ]
        self._user32.GetWindowTextW.restype = ctypes.c_int
        self._kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self._kernel32.OpenProcess.restype = wintypes.HANDLE
        self._kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)
        ]
        self._kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
        self._kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._kernel32.CloseHandle.restype = wintypes.BOOL

    def foreground_window(self) -> int:
        return self._user32.GetForegroundWindow() or 0

    def activate_window(self, handle: int) -> bool:
        return bool(self._user32.SetForegroundWindow(handle))

    def is_window(self, handle: int) -> bool:
        return bool(self._user32.IsWindow(handle))

    def is_window_visible(self, handle: int) -> bool:
        return bool(self._user32.IsWindowVisible(handle))

    def is_window_minimized(self, handle: int) -> bool:
        return bool(self._user32.IsIconic(handle))

    def is_window_cloaked(self, handle: int) -> bool:
        cloaked = wintypes.DWORD()
        result = self._dwmapi.DwmGetWindowAttribute(
            handle, 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
        )
        if result != 0:
            raise OSError(f"Cannot determine window cloaking state (HRESULT {result:#x}).")
        return bool(cloaked.value)

    def window_process_id(self, handle: int) -> int:
        process_id = wintypes.DWORD()
        if not self._user32.GetWindowThreadProcessId(handle, ctypes.byref(process_id)):
            raise ctypes.WinError(ctypes.get_last_error())
        return process_id.value

    def window_title(self, handle: int) -> str:
        buffer = ctypes.create_unicode_buffer(32768)
        if not self._user32.GetWindowTextW(handle, buffer, len(buffer)):
            raise OSError("Window title is unavailable.")
        return buffer.value

    def process_executable(self, process_id: int) -> str:
        handle = self._kernel32.OpenProcess(0x1000, False, process_id)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            buffer = ctypes.create_unicode_buffer(32768)
            size = wintypes.DWORD(len(buffer))
            if not self._kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
                raise ctypes.WinError(ctypes.get_last_error())
            return buffer.value
        finally:
            if not self._kernel32.CloseHandle(handle):
                raise ctypes.WinError(ctypes.get_last_error())


def is_valid_window_identity(expected: WindowIdentity) -> bool:
    return not (
        type(expected.handle) is not int or expected.handle <= 0
        or type(expected.process_id) is not int or expected.process_id <= 0
        or not isinstance(expected.title, str) or not expected.title.strip()
        or not isinstance(expected.executable_path, str)
        or not ntpath.isabs(expected.executable_path)
        or not ntpath.splitdrive(expected.executable_path)[0]
    )


def _verify_window(
    probe: WindowProbe, expected: WindowIdentity, *, require_foreground: bool
) -> WindowFocusCheck:
    if not is_valid_window_identity(expected):
        return WindowFocusCheck(False, "Expected window identity is incomplete or invalid.")
    try:
        if require_foreground and probe.foreground_window() != expected.handle:
            return WindowFocusCheck(False, "Expected window is not in the foreground.")
        if probe.is_window(expected.handle) is not True:
            return WindowFocusCheck(False, "Expected window is no longer valid.")
        if probe.is_window_visible(expected.handle) is not True:
            return WindowFocusCheck(False, "Expected window is not visible.")
        if probe.is_window_minimized(expected.handle) is not False:
            return WindowFocusCheck(False, "Expected window is minimized or its state is unknown.")
        if probe.is_window_cloaked(expected.handle) is not False:
            return WindowFocusCheck(False, "Expected window is cloaked or its state is unknown.")
        if probe.window_process_id(expected.handle) != expected.process_id:
            return WindowFocusCheck(False, "Window process does not match the expected process.")
        if probe.window_title(expected.handle) != expected.title:
            return WindowFocusCheck(False, "Window title does not match the expected title.")
        actual_path = probe.process_executable(expected.process_id)
        if ntpath.normcase(ntpath.normpath(actual_path)) != ntpath.normcase(
            ntpath.normpath(expected.executable_path)
        ):
            return WindowFocusCheck(False, "Browser executable does not match the expected path.")
        if (
            (require_foreground and probe.foreground_window() != expected.handle)
            or probe.is_window(expected.handle) is not True
            or probe.is_window_visible(expected.handle) is not True
            or probe.is_window_minimized(expected.handle) is not False
            or probe.is_window_cloaked(expected.handle) is not False
            or probe.window_process_id(expected.handle) != expected.process_id
            or probe.window_title(expected.handle) != expected.title
        ):
            return WindowFocusCheck(False, "Window identity or foreground changed during verification.")
    except OSError as error:
        return WindowFocusCheck(False, f"Native window verification failed: {error}")
    reason = (
        "Native window identity is currently in the foreground."
        if require_foreground else "Native window identity verified."
    )
    return WindowFocusCheck(True, reason)


def verify_foreground_window(probe: WindowProbe, expected: WindowIdentity) -> WindowFocusCheck:
    """Verify a pinned native identity at this instant; this does not activate a window."""
    return _verify_window(probe, expected, require_foreground=True)


def request_foreground_activation(
    probe: WindowActivationProbe, expected: WindowIdentity, *, authorized: bool = False
) -> WindowFocusCheck:
    """Request activation of an explicitly authorized, pinned native window."""
    if authorized is not True:
        return WindowFocusCheck(False, "Window activation has not been authorized.")
    identity = _verify_window(probe, expected, require_foreground=False)
    if not identity.verified:
        return identity
    try:
        if probe.activate_window(expected.handle) is not True:
            return WindowFocusCheck(False, "Windows denied the foreground activation request.")
    except OSError as error:
        return WindowFocusCheck(False, f"Native window activation failed: {error}")
    return verify_foreground_window(probe, expected)
