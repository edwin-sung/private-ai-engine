import pytest

from formula_e_agent.control.window_check import (
    WindowCheckError,
    check_window_stability,
    pin_foreground_window,
)
from formula_e_agent.control.window_focus import WindowIdentity

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


class FakeWindows:
    def __init__(self):
        self.foreground = 100
        self.title = "Agentic Engineering Grand Prix - Microsoft Edge"
        self.executable = EDGE
        self.process_id = 200
        self.fail_title = False

    def foreground_window(self):
        return self.foreground

    def is_window(self, handle):
        return True

    def is_window_visible(self, handle):
        return True

    def is_window_minimized(self, handle):
        return False

    def is_window_cloaked(self, handle):
        return False

    def window_process_id(self, handle):
        return self.process_id

    def window_title(self, handle):
        if self.fail_title:
            raise OSError("Window title is unavailable.")
        return self.title

    def process_executable(self, process_id):
        return self.executable


def test_pinning_records_the_foreground_edge_window_whose_title_contains_the_game_name():
    identity = pin_foreground_window(FakeWindows(), title_contains="grand prix")

    assert identity == WindowIdentity(
        handle=100, process_id=200,
        title="Agentic Engineering Grand Prix - Microsoft Edge", executable_path=EDGE,
    )


def test_pinning_accepts_only_the_named_browser_executables():
    windows = FakeWindows()
    windows.executable = r"C:\Tools\notepad.exe"

    with pytest.raises(WindowCheckError):
        pin_foreground_window(windows, title_contains="Grand Prix")

    identity = pin_foreground_window(
        windows, title_contains="Grand Prix", allowed_executables=("NOTEPAD.EXE",)
    )
    assert identity.executable_path == windows.executable


@pytest.mark.parametrize("title_contains", ["", "   ", "Different game"])
def test_pinning_refuses_a_window_that_the_caller_cannot_name(title_contains):
    with pytest.raises(WindowCheckError):
        pin_foreground_window(FakeWindows(), title_contains=title_contains)


def test_pinning_does_not_repeat_the_title_of_a_window_it_refuses():
    windows = FakeWindows()
    windows.title = "Private bank statement - Microsoft Edge"

    with pytest.raises(WindowCheckError) as caught:
        pin_foreground_window(windows, title_contains="Grand Prix")

    assert "bank" not in str(caught.value)


def test_pinning_needs_a_foreground_window():
    windows = FakeWindows()
    windows.foreground = 0

    with pytest.raises(WindowCheckError):
        pin_foreground_window(windows, title_contains="Grand Prix")


def test_pinning_fails_when_native_facts_cannot_be_read():
    windows = FakeWindows()
    windows.fail_title = True

    with pytest.raises(WindowCheckError):
        pin_foreground_window(windows, title_contains="Grand Prix")


def test_pinning_refuses_an_identity_that_could_not_be_verified_again():
    windows = FakeWindows()
    windows.executable = "msedge.exe"

    with pytest.raises(WindowCheckError):
        pin_foreground_window(windows, title_contains="Grand Prix")


def identity():
    return pin_foreground_window(FakeWindows(), title_contains="Grand Prix")


def test_a_steady_window_verifies_on_every_sample_with_pauses_only_between_samples():
    pauses = []

    report = check_window_stability(
        FakeWindows(), identity(), samples=5, interval_ns=500_000_000, sleep=pauses.append
    )

    assert report.samples == 5
    assert report.verified == 5
    assert report.stable
    assert report.failures == {}
    assert pauses == [0.5] * 4


def test_a_title_change_part_way_through_is_reported_with_its_reason():
    windows = FakeWindows()
    pinned = identity()
    count = {"n": 0}

    def sleep(_seconds):
        count["n"] += 1
        if count["n"] == 2:
            windows.title = "Another page - Microsoft Edge"

    report = check_window_stability(windows, pinned, samples=5, interval_ns=0, sleep=sleep)

    assert report.verified == 2
    assert not report.stable
    assert report.failures == {"Window title does not match the expected title.": 3}


def test_losing_the_foreground_is_counted_as_an_unverified_sample():
    windows = FakeWindows()
    pinned = identity()
    windows.foreground = 101

    report = check_window_stability(windows, pinned, samples=2, interval_ns=0, sleep=lambda _: None)

    assert report.verified == 0
    assert not report.stable
    assert sum(report.failures.values()) == 2


@pytest.mark.parametrize("samples", [0, -1, True, 1.5])
def test_stability_needs_a_positive_whole_number_of_samples(samples):
    with pytest.raises(ValueError):
        check_window_stability(FakeWindows(), identity(), samples=samples, interval_ns=0)


@pytest.mark.parametrize("interval_ns", [-1, True, 0.5])
def test_stability_needs_a_non_negative_whole_nanosecond_interval(interval_ns):
    with pytest.raises(ValueError):
        check_window_stability(FakeWindows(), identity(), samples=2, interval_ns=interval_ns)


def test_report_serialises_for_the_owner():
    report = check_window_stability(
        FakeWindows(), identity(), samples=2, interval_ns=0, sleep=lambda _: None
    )

    assert report.to_dict() == {"samples": 2, "verified": 2, "stable": True, "failures": {}}
