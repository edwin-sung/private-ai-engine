from contextlib import contextmanager
import json

import pytest

from formula_e_agent import __main__ as cli
from formula_e_agent import live_session
from formula_e_agent.capture.calibration import LatencyMeasurement
from formula_e_agent.capture.freshness import CaptureLatencyCalibration
from formula_e_agent.perception.hud import HudObservation
from formula_e_agent.perception.running_check import replay_running_samples
from formula_e_agent.perception.running_state import RunningStateTracker

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
TITLE = "Agentic Engineering Grand Prix - Microsoft Edge"


class FakeWindows:
    def __init__(self, *, title=TITLE, executable=EDGE, switch_after=None):
        self.title = title
        self.executable = executable
        self.switch_after = switch_after
        self.foreground_calls = 0

    def foreground_window(self):
        self.foreground_calls += 1
        if self.switch_after is not None and self.foreground_calls > self.switch_after:
            return 300
        return 100

    def is_window(self, handle):
        return True

    def is_window_visible(self, handle):
        return True

    def is_window_minimized(self, handle):
        return False

    def is_window_cloaked(self, handle):
        return False

    def window_process_id(self, handle):
        return 200

    def window_title(self, handle):
        return self.title

    def process_executable(self, process_id):
        return self.executable


class _NoBrowser:
    def __init__(self):
        self.attached = 0

    def install(self, monkeypatch):
        owner = self

        @contextmanager
        def fake_playwright():
            class Playwright:
                chromium = object()

            yield Playwright()

        @contextmanager
        def fake_attach(_browser_type):
            owner.attached += 1
            yield "page"

        monkeypatch.setattr(live_session, "sync_playwright", fake_playwright)
        monkeypatch.setattr(live_session, "attach_to_game", fake_attach)


@pytest.fixture
def browser(monkeypatch):
    stub = _NoBrowser()
    stub.install(monkeypatch)
    return stub


def _calibration(verified=True):
    return CaptureLatencyCalibration(
        scope="game.example|640x480", calibrated_at_ns=123, valid_for_ns=120_000_000_000,
        sample_count=40, max_latency_ms=22.5, verified=verified,
    )


def _measurement():
    return LatencyMeasurement(samples_ms=(10.0, 12.0, 22.5), timeouts=0, rounds=3)


def _running_samples(count=20, *, advancing=True):
    hud = [
        HudObservation(
            charge_percent=90.0, velocity_kmh=50.0, power_kw=5.0,
            run_time_seconds=(index * 0.1 if advancing else 1.0),
            distance_km=0.1, route_length_km=5.0, visible_indicators=(),
        )
        for index in range(count)
    ]
    timeline = [(1_000_000_000 + index * 100_000_000, reading) for index, reading in enumerate(hud)]
    return replay_running_samples(timeline, RunningStateTracker())


def test_capture_latency_refuses_without_overlay_approval(monkeypatch, capsys, browser):
    monkeypatch.setattr(
        live_session, "measure_page_capture_latency", lambda *a, **k: pytest.fail("not approved")
    )

    assert cli.main(["check-capture-latency"]) == 2

    assert "--allow-page-overlay" in capsys.readouterr().err
    assert browser.attached == 0


def test_capture_latency_reports_a_verified_calibration(monkeypatch, capsys, browser):
    monkeypatch.setattr(
        live_session, "measure_page_capture_latency",
        lambda page, **kwargs: (_measurement(), _calibration()),
    )

    assert cli.main(["check-capture-latency", "--allow-page-overlay"]) == 0

    report = json.loads(capsys.readouterr().out)
    assert report["verified"] is True
    assert report["measurement"]["samples"] == 3
    assert "calibrated_at_ns" not in report["calibration"]
    assert "does not authorize driving" in report["warning"]


def test_capture_latency_exits_non_zero_when_the_calibration_is_unverified(
    monkeypatch, capsys, browser
):
    monkeypatch.setattr(
        live_session, "measure_page_capture_latency",
        lambda page, **kwargs: (_measurement(), _calibration(verified=False)),
    )

    assert cli.main(["check-capture-latency", "--allow-page-overlay"]) == 1
    assert json.loads(capsys.readouterr().out)["verified"] is False


@pytest.mark.parametrize("argument", [["--rounds", "1"], ["--timeout-ms", "5"]])
def test_capture_latency_rejects_out_of_range_options_before_connecting(capsys, browser, argument):
    assert cli.main(["check-capture-latency", "--allow-page-overlay", *argument]) == 2
    assert browser.attached == 0


def test_window_check_pins_the_game_window_and_reports_stability(monkeypatch, capsys):
    monkeypatch.setattr(live_session, "WindowsWindowProbe", FakeWindows)

    code = cli.main([
        "check-window", "--title-contains", "grand prix", "--samples", "4",
        "--interval-ms", "0", "--start-delay-seconds", "0",
    ])

    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["stable"] is True
    assert report["pinned"] == {
        "process_id": 200, "executable": "msedge.exe", "title_contains": "grand prix",
    }
    assert "handle" not in report["pinned"]
    assert report["stability"]["samples"] == 4


def test_window_check_fails_when_the_foreground_window_changes(monkeypatch, capsys):
    monkeypatch.setattr(live_session, "WindowsWindowProbe", lambda: FakeWindows(switch_after=3))

    code = cli.main([
        "check-window", "--title-contains", "grand prix", "--samples", "5",
        "--interval-ms", "0", "--start-delay-seconds", "0",
    ])

    assert code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["stable"] is False
    assert report["stability"]["verified"] < 5


def test_window_check_does_not_repeat_the_title_of_an_unrelated_window(monkeypatch, capsys):
    monkeypatch.setattr(
        live_session, "WindowsWindowProbe", lambda: FakeWindows(title="Private bank statement")
    )

    code = cli.main([
        "check-window", "--title-contains", "grand prix", "--start-delay-seconds", "0",
    ])

    captured = capsys.readouterr()
    assert code == 1
    assert "bank" not in captured.err.casefold() + captured.out.casefold()


def test_window_check_reports_a_non_windows_host(monkeypatch, capsys):
    def unavailable():
        raise OSError("Native window verification requires Windows.")

    monkeypatch.setattr(live_session, "WindowsWindowProbe", unavailable)

    assert cli.main(["check-window", "--title-contains", "x", "--start-delay-seconds", "0"]) == 2
    assert "requires Windows" in capsys.readouterr().err


def test_running_state_check_records_samples_and_judges_the_expectation(
    monkeypatch, capsys, browser, tmp_path
):
    monkeypatch.setattr(
        live_session, "sample_page_running_state", lambda page, tracker, **kwargs: _running_samples()
    )
    recording = tmp_path / "running.json"

    code = cli.main(["check-running-state", "--expect", "running", "--output", str(recording)])

    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["summary"]["expectation_met"] is True
    assert report["summary"]["running_samples"] > 0
    assert report["recorded_to"] == str(recording)
    assert isinstance(json.loads(recording.read_text(encoding="utf-8")), list)


def test_running_state_check_fails_when_a_stopped_game_is_classified_running(
    monkeypatch, capsys, browser
):
    monkeypatch.setattr(
        live_session, "sample_page_running_state", lambda page, tracker, **kwargs: _running_samples()
    )

    assert cli.main(["check-running-state", "--expect", "not_running"]) == 1
    assert json.loads(capsys.readouterr().out)["summary"]["expectation_met"] is False


def test_running_state_check_never_overwrites_a_recording(monkeypatch, capsys, browser, tmp_path):
    monkeypatch.setattr(
        live_session, "sample_page_running_state",
        lambda page, tracker, **kwargs: pytest.fail("sampled although the output exists"),
    )
    recording = tmp_path / "running.json"
    recording.write_text("keep me", encoding="utf-8")

    assert cli.main(["check-running-state", "--output", str(recording)]) == 2

    assert recording.read_text(encoding="utf-8") == "keep me"
    assert browser.attached == 0


@pytest.mark.parametrize(
    "argument", [["--duration-seconds", "0"], ["--interval-ms", "5"], ["--stall-ms", "10"]]
)
def test_running_state_check_rejects_out_of_range_options_before_connecting(
    capsys, browser, argument
):
    assert cli.main(["check-running-state", *argument]) == 2
    assert browser.attached == 0


def test_a_recording_can_be_replayed_offline_without_the_game(monkeypatch, capsys, browser, tmp_path):
    monkeypatch.setattr(
        live_session, "sample_page_running_state", lambda page, tracker, **kwargs: _running_samples()
    )
    recording = tmp_path / "running.json"
    cli.main(["check-running-state", "--output", str(recording)])
    recorded = json.loads(capsys.readouterr().out)["summary"]
    monkeypatch.setattr(
        live_session, "sync_playwright", lambda: pytest.fail("No game connection expected")
    )

    code = cli.main(["replay-running-state", str(recording), "--expect", "running"])

    assert code == 0
    replayed = json.loads(capsys.readouterr().out)["summary"]
    assert replayed["running_samples"] == recorded["running_samples"]
    assert replayed["screens"] == recorded["screens"]


@pytest.mark.parametrize("content", ["not json", "[]", '[{"observed_at_ns": -1}]', '{"a": 1}'])
def test_replay_rejects_unusable_recordings(capsys, tmp_path, content):
    recording = tmp_path / "bad.json"
    recording.write_text(content, encoding="utf-8")

    assert cli.main(["replay-running-state", str(recording)]) == 2
    assert "cannot replay running state" in capsys.readouterr().err


def test_replay_rejects_a_missing_recording(capsys, tmp_path):
    assert cli.main(["replay-running-state", str(tmp_path / "missing.json")]) == 2
