import pytest

from formula_e_agent.control.window_focus import WindowIdentity, verify_foreground_window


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
