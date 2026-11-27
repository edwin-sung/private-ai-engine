import pytest

from formula_e_agent.control.window_focus import (
    WindowIdentity,
    request_foreground_activation,
    verify_foreground_window,
)


class FakeWindows:
    foreground = 100
    valid = True
    visible = True
    minimized = False
    cloaked = False
    process_id = 200
    title = "Agentic Engineering Grand Prix"
    executable = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

    def foreground_window(self):
        return self.foreground

    def is_window(self, handle):
        return self.valid

    def is_window_visible(self, handle):
        return self.visible

    def is_window_minimized(self, handle):
        return self.minimized

    def is_window_cloaked(self, handle):
        return self.cloaked

    def window_process_id(self, handle):
        return self.process_id

    def window_title(self, handle):
        return self.title

    def process_executable(self, process_id):
        return self.executable


class FakeActivationWindows(FakeWindows):
    def __init__(self):
        self.foreground = 101
        self.activation_calls = []
        self.activation_result = True

    def activate_window(self, handle):
        self.activation_calls.append(handle)
        if self.activation_result:
            self.foreground = handle
        return self.activation_result


def identity():
    return WindowIdentity(
        handle=100, process_id=200, title="Agentic Engineering Grand Prix",
        executable_path=r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    )


def test_native_foreground_requires_matching_window_process_title_and_executable():
    assert verify_foreground_window(FakeWindows(), identity()).verified


@pytest.mark.parametrize(("field", "value"), [
    ("foreground", 101), ("valid", False), ("visible", False),
    ("minimized", True), ("cloaked", True),
    ("process_id", 201), ("title", "Different tab"),
    ("executable", r"C:\Other\msedge.exe"),
])
def test_native_foreground_fails_closed_for_each_identity_mismatch(field, value):
    windows = FakeWindows()
    setattr(windows, field, value)
    result = verify_foreground_window(windows, identity())

    assert not result.verified
    assert result.reason


@pytest.mark.parametrize("target", [
    WindowIdentity(0, 200, "title", r"C:\Edge\msedge.exe"),
    WindowIdentity(100, 0, "title", r"C:\Edge\msedge.exe"),
    WindowIdentity(100, 200, "", r"C:\Edge\msedge.exe"),
    WindowIdentity(100, 200, "title", "msedge.exe"),
    WindowIdentity(True, 200, "title", r"C:\Edge\msedge.exe"),
])
def test_invalid_expected_window_identity_is_not_verified(target):
    assert not verify_foreground_window(FakeWindows(), target).verified


def test_native_errors_are_exposed_as_failed_verification():
    class InaccessibleWindows(FakeWindows):
        def process_executable(self, process_id):
            raise OSError("access denied")

    result = verify_foreground_window(InaccessibleWindows(), identity())

    assert not result.verified
    assert "access denied" in result.reason


def test_rechecks_foreground_after_inspecting_identity():
    class FocusChanges(FakeWindows):
        def process_executable(self, process_id):
            self.foreground = 101
            return self.executable

    assert not verify_foreground_window(FocusChanges(), identity()).verified


def test_activation_requires_explicit_authorization_and_verifies_foreground():
    windows = FakeActivationWindows()
    assert not request_foreground_activation(windows, identity()).verified
    assert windows.activation_calls == []
    assert request_foreground_activation(windows, identity(), authorized=True).verified
    assert windows.activation_calls == [100]


@pytest.mark.parametrize(("field", "value"), [
    ("valid", False), ("visible", False), ("minimized", True),
    ("cloaked", True), ("process_id", 201), ("title", "Different tab"),
    ("executable", r"C:\Other\msedge.exe"),
])
def test_activation_does_not_target_a_mismatched_or_unavailable_window(field, value):
    windows = FakeActivationWindows()
    setattr(windows, field, value)
    assert not request_foreground_activation(windows, identity(), authorized=True).verified
    assert windows.activation_calls == []


def test_denied_activation_and_foreground_loss_fail_closed():
    windows = FakeActivationWindows()
    windows.activation_result = False
    assert not request_foreground_activation(windows, identity(), authorized=True).verified

    class FocusLost(FakeActivationWindows):
        def activate_window(self, handle):
            super().activate_window(handle)
            self.foreground = 101
            return True

    assert not request_foreground_activation(FocusLost(), identity(), authorized=True).verified


def test_activation_refuses_identity_changed_during_verification():
    class IdentityChanges(FakeActivationWindows):
        def process_executable(self, process_id):
            self.title = "Different tab"
            return self.executable

    windows = IdentityChanges()
    assert not request_foreground_activation(windows, identity(), authorized=True).verified
    assert windows.activation_calls == []


def test_activation_native_errors_are_reported():
    class ActivationFailure(FakeActivationWindows):
        def activate_window(self, handle):
            raise OSError("activation unavailable")

    result = request_foreground_activation(ActivationFailure(), identity(), authorized=True)
    assert not result.verified
    assert "activation unavailable" in result.reason
