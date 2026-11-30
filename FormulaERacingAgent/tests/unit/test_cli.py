from contextlib import contextmanager
import json

import cv2
import numpy as np
import pytest

from formula_e_agent import __main__ as cli
from formula_e_agent.browser.session import AuthenticationRequiredError
from formula_e_agent.experiments.runner import (
    ExperimentProposal, SetupCombination, record_experiment_proposal, record_policy_evaluation,
)
from formula_e_agent.persistence.database import open_database
from formula_e_agent.persistence.repository import (
    CarConfiguration,
    RoadFeatureObservation,
    SetupEvaluation,
    SetupMeasurement,
    load_game_catalogue,
    load_policy_evaluation_snapshots,
    save_car_configuration,
    save_road_feature_observation,
    save_setup_evaluation,
    save_setup_measurement,
)


def test_help_displays_percentage_in_sample_improvement_description(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"])

    assert exit_info.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "compare two saved samples against the 10% arithmetic threshold" in help_text


class FakePage:
    def title(self):
        return "Formula E"

    def locator(self, selector):
        if selector == ".fc-guide-screen":
            return EmptyGuideScreens()
        assert selector == "body"
        return self

    def inner_text(self, timeout=None):
        return "Formula E\nGarage\nStart your run"

    def get_by_label(self, label, *, exact):
        assert exact
        return self

    def is_visible(self):
        return False


class EmptyGuideScreens:
    def count(self):
        return 0


class FakePlaywright:
    chromium = object()

    def __enter__(self):
        return self

    def __exit__(self, exception_type, exception, traceback):
        return False


def test_evaluate_perception_scores_supplied_annotations_offline(monkeypatch, capsys, tmp_path):
    source = tmp_path / "moments.json"
    source.write_text(json.dumps([{
        "id": "sample-1",
        "expected": {"player_lane": 2, "obstacle_lanes": [1], "indicators": []},
        "observed": {"player_lane": None, "obstacle_lanes": [], "indicators": []},
    }]), encoding="utf-8")
    monkeypatch.setattr(cli, "sync_playwright", lambda: pytest.fail("No game connection expected"))

    assert cli.main(["evaluate-perception", str(source)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["sample"]["unknown_moments"] == 1
    assert result["sample"]["obstacle_lane_misses"] == 1
    assert result["sample"]["sample_meets_95_percent"] is False
    assert "not" in result["warning"]


@pytest.mark.parametrize("data", [
    "[]",
    '[{"id": "one", "id": "two"}]',
    '[{"id": "one", "expected": {}, "observed": {}}]',
    '[{"id": "one", "expected": {"player_lane": 1, "obstacle_lanes": [], "indicators": []},'
    ' "observed": {"player_lane": 1, "obstacle_lanes": null}}]',
])
def test_evaluate_perception_rejects_malformed_samples(capsys, tmp_path, data):
    source = tmp_path / "moments.json"
    source.write_text(data, encoding="utf-8")
    assert cli.main(["evaluate-perception", str(source)]) == 2
    assert "cannot evaluate perception" in capsys.readouterr().err


def test_measure_detector_runs_on_annotated_image_without_game(monkeypatch, capsys, tmp_path):
    image = np.full((490, 1199, 3), 70, dtype=np.uint8)
    cv2.fillConvexPoly(image, np.array([[210, 266], [200, 286], [220, 286]], np.int32), (0, 130, 255))
    cv2.line(image, (205, 278), (215, 278), (255, 255, 255), 2)
    success, encoded = cv2.imencode(".png", image)
    assert success
    (tmp_path / "frame.png").write_bytes(encoded.tobytes())
    success, blank = cv2.imencode(".png", np.full((490, 1199, 3), 70, dtype=np.uint8))
    assert success
    (tmp_path / "blank.png").write_bytes(blank.tobytes())
    source = tmp_path / "annotations.json"
    source.write_text(json.dumps({
        "kind": "possible_cone",
        "frames": [
            {"id": "frame-1", "image": "frame.png", "lane_edges": [257, 320, 386, 455],
             "annotations": [{"lane": 1, "left_x": 200, "right_x": 221}]},
            {"id": "extra", "image": "frame.png", "lane_edges": [257, 320, 386, 455],
             "annotations": []},
            {"id": "missed", "image": "blank.png", "lane_edges": [257, 320, 386, 455],
             "annotations": [{"lane": 1, "left_x": 200, "right_x": 221}]},
        ],
    }), encoding="utf-8")
    monkeypatch.setattr(cli, "sync_playwright", lambda: pytest.fail("No game connection expected"))

    assert cli.main(["measure-detector", str(source), "--overlap", "0.5"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["totals"]["matches"] == 1
    assert result["totals"]["misses"] == 1
    assert result["totals"]["false_positives"] == 1
    assert result["frames"][0]["id"] == "frame-1"
    assert result["frames"][1]["comparison"]["false_positive_detections"] == [0]
    assert result["frames"][2]["comparison"]["missed_annotations"] == [0]
    assert "SC-003" in result["warning"]


def test_measure_detector_rejects_missing_image_without_partial_results(capsys, tmp_path):
    source = tmp_path / "annotations.json"
    source.write_text(json.dumps({
        "kind": "possible_cone",
        "frames": [
            {"id": "frame-1", "image": "missing.png", "lane_edges": [257, 320, 386, 455], "annotations": []},
        ],
    }), encoding="utf-8")
    assert cli.main(["measure-detector", str(source), "--overlap", "0.5"]) == 2
    output = capsys.readouterr()
    assert "cannot measure detector" in output.err
    assert output.out == ""


@pytest.mark.parametrize("data", [
    {"kind": "possible_cone", "frames": []},
    {"kind": "not-a-detector", "frames": [{}]},
    {"kind": "possible_cone", "frames": [
        {"id": "", "image": "frame.png", "lane_edges": [257, 320, 386, 455], "annotations": []},
    ]},
])
def test_measure_detector_rejects_invalid_manifests(capsys, tmp_path, data):
    source = tmp_path / "annotations.json"
    source.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["measure-detector", str(source), "--overlap", "0.5"]) == 2
    assert "cannot measure detector" in capsys.readouterr().err


def test_inspect_player_reports_offline_appearance_candidates(monkeypatch, capsys, tmp_path):
    template = np.full((18, 30, 3), 30, dtype=np.uint8)
    cv2.rectangle(template, (4, 8), (25, 13), (220, 80, 40), -1)
    cv2.rectangle(template, (12, 4), (17, 7), (240, 240, 240), -1)
    image = np.full((100, 200, 3), 50, dtype=np.uint8)
    image[12:30, 20:50] = template
    for path, pixels in ((tmp_path / "frame.png", image), (tmp_path / "template.png", template)):
        success, encoded = cv2.imencode(".png", pixels)
        assert success
        path.write_bytes(encoded.tobytes())
    monkeypatch.setattr(cli, "sync_playwright", lambda: pytest.fail("No game connection expected"))

    assert cli.main([
        "inspect-player", str(tmp_path / "frame.png"), str(tmp_path / "template.png"),
        "--threshold", "0.99",
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["appearance"]["matches"][0]["left_x"] == 20
    assert result["appearance"]["matches"][0]["top_y"] == 12
    assert result["appearance"]["truncated"] is False
    assert "cannot" in result["warning"]


def test_inspect_player_rejects_missing_image(capsys, tmp_path):
    assert cli.main([
        "inspect-player", str(tmp_path / "missing.png"), str(tmp_path / "template.png"),
        "--threshold", "0.9",
    ]) == 2
    captured = capsys.readouterr()
    assert "cannot inspect player appearance" in captured.err
    assert captured.out == ""


def test_inspect_player_can_report_a_possible_lane_with_supplied_boundaries(capsys, tmp_path):
    template = np.full((18, 30, 3), 30, dtype=np.uint8)
    cv2.rectangle(template, (4, 8), (25, 13), (220, 80, 40), -1)
    cv2.rectangle(template, (12, 4), (17, 7), (240, 240, 240), -1)
    image = np.full((100, 200, 3), 50, dtype=np.uint8)
    image[40:58, 20:50] = template
    for path, pixels in ((tmp_path / "frame.png", image), (tmp_path / "template.png", template)):
        success, encoded = cv2.imencode(".png", pixels)
        assert success
        path.write_bytes(encoded.tobytes())

    assert cli.main([
        "inspect-player", str(tmp_path / "frame.png"), str(tmp_path / "template.png"),
        "--threshold", "0.99", "--lane-edges", "0", "30", "60", "100",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["candidate_lane"] == 2
    assert report["lane_edges_px"] == [0, 30, 60, 100]
    assert "cannot" in report["warning"]
    assert cli.main([
        "inspect-player", str(tmp_path / "frame.png"), str(tmp_path / "template.png"),
        "--threshold", "0.99", "--lane-edges", "0", "60", "30", "100",
    ]) == 2
    captured = capsys.readouterr()
    assert "lane boundaries" in captured.err
    assert captured.out == ""


def test_measure_player_reports_matches_misses_and_false_candidates(monkeypatch, capsys, tmp_path):
    template = np.full((18, 30, 3), 30, dtype=np.uint8)
    cv2.rectangle(template, (4, 8), (25, 13), (220, 80, 40), -1)
    cv2.rectangle(template, (12, 4), (17, 7), (240, 240, 240), -1)
    matching = np.full((100, 200, 3), 50, dtype=np.uint8)
    matching[12:30, 20:50] = template
    matching[65:83, 20:50] = template
    blank = np.full((100, 200, 3), 50, dtype=np.uint8)
    for name, pixels in (("template.png", template), ("matching.png", matching), ("blank.png", blank)):
        success, encoded = cv2.imencode(".png", pixels)
        assert success
        (tmp_path / name).write_bytes(encoded.tobytes())
    sample = {
        "template": "template.png",
        "frames": [
            {"id": "match", "image": "matching.png", "player": [20, 12, 50, 30]},
            {"id": "miss", "image": "blank.png", "player": [20, 12, 50, 30]},
            {"id": "negative", "image": "matching.png", "player": None},
            {"id": "ambiguous", "image": "matching.png", "player": [20, 12, 50, 83]},
        ],
    }
    source = tmp_path / "sample.json"
    source.write_text(json.dumps(sample), encoding="utf-8")
    monkeypatch.setattr(cli, "sync_playwright", lambda: pytest.fail("No game connection expected"))

    assert cli.main(["measure-player", str(source), "--threshold", "0.99", "--overlap", "0.2"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [frame["status"] for frame in report["frames"]] == ["matched", "missed", "absent", "ambiguous"]
    assert [len(frame["false_positive_candidates"]) for frame in report["frames"]] == [1, 0, 2, 0]
    assert "cannot authorize driving" in report["warning"]


def test_measure_player_rejects_invalid_annotation(capsys, tmp_path):
    image = np.full((40, 50, 3), 30, dtype=np.uint8)
    image[4:8, 4:8] = 100
    success, encoded = cv2.imencode(".png", image)
    assert success
    (tmp_path / "image.png").write_bytes(encoded.tobytes())
    source = tmp_path / "sample.json"
    source.write_text(json.dumps({
        "template": "image.png",
        "frames": [{"id": "invalid", "image": "image.png", "player": [10, 10, 60, 20]}],
    }), encoding="utf-8")

    assert cli.main(["measure-player", str(source), "--threshold", "0.9", "--overlap", "0.5"]) == 2
    captured = capsys.readouterr()
    assert "cannot measure player" in captured.err
    assert captured.out == ""


@pytest.mark.parametrize(
    ("duplicate", "threshold", "overlap"),
    [(True, "0.9", "0.5"), (False, "nan", "0.5"), (False, "0.9", "nan")],
)
def test_measure_player_rejects_duplicate_frames_and_invalid_thresholds(
    capsys, tmp_path, duplicate, threshold, overlap
):
    image = np.full((40, 50, 3), 30, dtype=np.uint8)
    image[4:8, 4:8] = 100
    success, encoded = cv2.imencode(".png", image)
    assert success
    (tmp_path / "image.png").write_bytes(encoded.tobytes())
    frame = {"id": "frame", "image": "image.png", "player": None}
    source = tmp_path / "sample.json"
    source.write_text(json.dumps({
        "template": "image.png", "frames": [frame, frame] if duplicate else [frame],
    }), encoding="utf-8")

    assert cli.main(["measure-player", str(source), "--threshold", threshold, "--overlap", overlap]) == 2
    captured = capsys.readouterr()
    assert "cannot measure player" in captured.err
    assert captured.out == ""


def test_measure_player_does_not_claim_a_unique_match_when_candidates_are_truncated(capsys, tmp_path):
    template = np.full((18, 30, 3), 30, dtype=np.uint8)
    cv2.rectangle(template, (4, 8), (25, 13), (220, 80, 40), -1)
    cv2.rectangle(template, (12, 4), (17, 7), (240, 240, 240), -1)
    image = np.full((100, 450, 3), 50, dtype=np.uint8)
    for x in range(10, 375, 33):
        image[20:38, x:x + 30] = template
    for name, pixels in (("template.png", template), ("frame.png", image)):
        success, encoded = cv2.imencode(".png", pixels)
        assert success
        (tmp_path / name).write_bytes(encoded.tobytes())
    source = tmp_path / "sample.json"
    source.write_text(json.dumps({
        "template": "template.png",
        "frames": [{"id": "crowded", "image": "frame.png", "player": [10, 20, 40, 38]}],
    }), encoding="utf-8")

    assert cli.main(["measure-player", str(source), "--threshold", "0.99", "--overlap", "0.5"]) == 0
    frame = json.loads(capsys.readouterr().out)["frames"][0]
    assert frame["appearance"]["truncated"] is True
    assert frame["status"] == "unknown_truncated"


def test_measure_player_scores_candidate_lane_only_against_matched_player(capsys, tmp_path):
    template = np.full((18, 30, 3), 30, dtype=np.uint8)
    cv2.rectangle(template, (4, 8), (25, 13), (220, 80, 40), -1)
    cv2.rectangle(template, (12, 4), (17, 7), (240, 240, 240), -1)
    image = np.full((100, 200, 3), 50, dtype=np.uint8)
    image[40:58, 20:50] = template
    for name, pixels in (("template.png", template), ("frame.png", image)):
        success, encoded = cv2.imencode(".png", pixels)
        assert success
        (tmp_path / name).write_bytes(encoded.tobytes())
    frame = {
        "id": "correct", "image": "frame.png", "player": [20, 40, 50, 58],
        "lane_edges": [0, 30, 60, 100], "expected_lane": 2,
    }
    source = tmp_path / "sample.json"
    source.write_text(json.dumps({
        "template": "template.png",
        "frames": [
            frame,
            {**frame, "id": "wrong-lane", "expected_lane": 3},
            {**frame, "id": "crossing", "lane_edges": [0, 30, 50, 100]},
            {**frame, "id": "wrong-object", "player": [100, 40, 130, 58]},
            {**frame, "id": "absent", "player": None, "expected_lane": None},
        ],
    }), encoding="utf-8")

    assert cli.main(["measure-player", str(source), "--threshold", "0.99", "--overlap", "0.5"]) == 0
    frames = json.loads(capsys.readouterr().out)["frames"]
    assert [frame["lane_evaluation"]["status"] for frame in frames] == [
        "correct", "incorrect", "unknown", "incorrect", "not_applicable",
    ]
    assert [frame["lane_evaluation"]["candidate_lane"] for frame in frames] == [2, 2, None, 2, 2]
    assert len(frames[-1]["false_positive_candidates"]) == 1


@pytest.mark.parametrize("lane_fields", [
    {"lane_edges": [0, 30, 60, 100]},
    {"lane_edges": [0, 30, 60, 100], "expected_lane": True},
    {"lane_edges": [0, 60, 30, 100], "expected_lane": 2},
])
def test_measure_player_rejects_invalid_lane_annotations(capsys, tmp_path, lane_fields):
    image = np.full((100, 100, 3), 30, dtype=np.uint8)
    image[4:8, 4:8] = 100
    success, encoded = cv2.imencode(".png", image)
    assert success
    (tmp_path / "image.png").write_bytes(encoded.tobytes())
    source = tmp_path / "sample.json"
    source.write_text(json.dumps({
        "template": "image.png",
        "frames": [{"id": "frame", "image": "image.png", "player": [1, 1, 10, 10], **lane_fields}],
    }), encoding="utf-8")
    assert cli.main(["measure-player", str(source), "--threshold", "0.9", "--overlap", "0.5"]) == 2
    assert "cannot measure player" in capsys.readouterr().err


def test_benchmark_frame_times_complete_detector_pipeline_offline(monkeypatch, capsys, tmp_path):
    image = np.full((490, 1199, 3), 70, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)
    assert success
    image_path = tmp_path / "frame.png"
    image_path.write_bytes(encoded.tobytes())
    calls = []
    real_detectors = cli._track_candidates

    def tracked_detectors(frame, edges):
        calls.append(edges)
        return real_detectors(frame, edges)

    monkeypatch.setattr(cli, "_track_candidates", tracked_detectors)
    times = iter((
        1_000_000_000,
        1_000_000_000, 1_050_000_000,
        1_050_000_000, 1_150_000_000,
        1_150_000_000, 1_350_000_000,
        1_350_000_000, 1_450_000_000,
        1_450_000_000, 1_550_000_000,
        3_000_000_000,
    ))
    monkeypatch.setattr(cli.time, "perf_counter_ns", lambda: next(times))
    monkeypatch.setattr(cli, "sync_playwright", lambda: pytest.fail("No game connection expected"))
    assert cli.main([
        "benchmark-frame", str(image_path), "--lane-edges", "257", "320", "386", "455",
        "--iterations", "5",
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    assert len(calls) == 6
    assert result["warmup_frames"] == 1
    assert result["measured_frames"] == 5
    assert result["elapsed_seconds"] == 2
    assert result["frames_per_second"] == 2.5
    assert result["mean_processing_ms"] == 400
    assert result["minimum_detector_ms"] == 50
    assert result["maximum_detector_ms"] == 200
    assert result["detector_frames_at_least_100_ms"] == 4
    assert "SC-010" in result["warning"]
    assert "capture" in result["warning"]


@pytest.mark.parametrize("iterations", ["0", "1001"])
def test_benchmark_frame_rejects_unbounded_iterations(capsys, tmp_path, iterations):
    assert cli.main([
        "benchmark-frame", str(tmp_path / "missing.png"), "--lane-edges", "1", "2", "3", "4",
        "--iterations", iterations,
    ]) == 2
    assert "iterations" in capsys.readouterr().err.lower()


def test_benchmark_frame_rejects_nonadvancing_clock(monkeypatch, capsys, tmp_path):
    success, encoded = cv2.imencode(".png", np.full((490, 1199, 3), 70, dtype=np.uint8))
    assert success
    image_path = tmp_path / "frame.png"
    image_path.write_bytes(encoded.tobytes())
    monkeypatch.setattr(cli.time, "perf_counter_ns", lambda: 5)
    assert cli.main([
        "benchmark-frame", str(image_path), "--lane-edges", "257", "320", "386", "455",
        "--iterations", "1",
    ]) == 2
    assert "clock" in capsys.readouterr().err.lower()


def test_benchmark_frame_rejects_inconsistent_batch_timing(monkeypatch, capsys, tmp_path):
    success, encoded = cv2.imencode(".png", np.full((490, 1199, 3), 70, dtype=np.uint8))
    assert success
    image_path = tmp_path / "frame.png"
    image_path.write_bytes(encoded.tobytes())
    times = iter((20, 10, 30, 25))
    monkeypatch.setattr(cli.time, "perf_counter_ns", lambda: next(times))
    assert cli.main([
        "benchmark-frame", str(image_path), "--lane-edges", "257", "320", "386", "455",
        "--iterations", "1",
    ]) == 2
    assert "clock" in capsys.readouterr().err.lower()


def test_benchmark_frame_uses_real_clock_and_rejects_invalid_geometry(capsys, tmp_path):
    success, encoded = cv2.imencode(".png", np.full((490, 1199, 3), 70, dtype=np.uint8))
    assert success
    image_path = tmp_path / "frame.png"
    image_path.write_bytes(encoded.tobytes())
    assert cli.main([
        "benchmark-frame", str(image_path), "--lane-edges", "257", "320", "386", "455",
        "--iterations", "2",
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["elapsed_seconds"] > 0
    assert result["frames_per_second"] > 0
    assert cli.main([
        "benchmark-frame", str(image_path), "--lane-edges", "257", "320", "320", "455",
        "--iterations", "2",
    ]) == 2
    assert capsys.readouterr().err


def test_create_experiment_candidate_is_offline_and_reports_candidate(monkeypatch, capsys, tmp_path):
    database_path = tmp_path / "candidates.sqlite3"
    connection = open_database(database_path)
    try:
        save_car_configuration(connection, CarConfiguration(
            "base", "2000-01-01T00:00:00+00:00",
            {"aerodynamics": "Balanced", "tyres_and_chassis": "Balanced", "development_levels": {"Pace": 1}},
            {"power_delivery": "Balanced"}, "baseline",
        ))
        record_experiment_proposal(
            connection, experiment_id="plan", baseline_configuration_id="base",
            created_at="2000-01-02T00:00:00+00:00", rationale="compare",
            proposal=ExperimentProposal(
                SetupCombination("Attack", "Balanced", "Balanced"),
                "power_delivery", "Balanced", "Attack", None,
            ),
        )
    finally:
        connection.close()
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)
    monkeypatch.setattr(cli, "sync_playwright", lambda: pytest.fail("No game connection expected"))

    assert cli.main(["create-experiment-candidate", "plan"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["candidate"]["energy_settings"]["power_delivery"] == "Attack"
    assert result["candidate"]["component_settings"]["development_levels"] == {"Pace": 1}
    assert "not" in result["warning"]
    connection = open_database(database_path)
    try:
        assert connection.execute(
            "SELECT source FROM car_configurations WHERE configuration_id = ?",
            (result["candidate"]["configuration_id"],),
        ).fetchone()[0] == "experiment"
    finally:
        connection.close()


def test_create_experiment_candidate_does_not_create_missing_database(monkeypatch, capsys, tmp_path):
    database_path = tmp_path / "missing.sqlite3"
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)
    assert cli.main(["create-experiment-candidate", "plan"]) == 2
    assert "database" in capsys.readouterr().err
    assert not database_path.exists()


def test_plan_experiment_records_explicit_retest_offline(monkeypatch, capsys, tmp_path):
    database_path = tmp_path / "experiments.sqlite3"
    connection = open_database(database_path)
    save_car_configuration(connection, CarConfiguration(
        "base", "2000-01-01T00:00:00+00:00",
        {"aerodynamics": "Balanced", "tyres_and_chassis": "Balanced"},
        {"power_delivery": "Balanced"}, "baseline",
    ))
    connection.close()
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)
    monkeypatch.setattr(cli, "sync_playwright", lambda: pytest.fail("No game connection expected"))
    manifest = {
        "baseline_configuration_id": "base",
        "options": {
            "power_delivery": ["Balanced", "Attack"],
            "aerodynamics": ["Balanced"],
            "tyres_and_chassis": ["Balanced"],
        },
        "candidate": {
            "power_delivery": "Attack", "aerodynamics": "Balanced", "tyres_and_chassis": "Balanced",
        },
        "candidate_previously_poor": True,
        "retest_reason": "different conditions",
        "rationale": "compare",
    }
    manifest_path = tmp_path / "proposal.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert cli.main(["plan-experiment", str(manifest_path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["experiment"]["changed_parameters"]["retest_reason"] == "different conditions"
    assert "not" in result["warning"]
    assert cli.main(["create-experiment-candidate", result["experiment"]["experiment_id"]]) == 0
    assert json.loads(capsys.readouterr().out)["candidate"]["energy_settings"]["power_delivery"] == "Attack"

    del manifest["retest_reason"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert cli.main(["plan-experiment", str(manifest_path)]) == 2
    assert "retest" in capsys.readouterr().err.lower()
    del manifest["candidate_previously_poor"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert cli.main(["plan-experiment", str(manifest_path)]) == 2
    assert capsys.readouterr().err
    manifest["candidate_previously_poor"] = False
    manifest["candidate"]["aerodynamics"] = "Unobserved"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert cli.main(["plan-experiment", str(manifest_path)]) == 2
    assert "candidate" in capsys.readouterr().err.lower()
    manifest_path.write_text('{"rationale":"first","rationale":"second"}', encoding="utf-8")
    assert cli.main(["plan-experiment", str(manifest_path)]) == 2
    assert "duplicate" in capsys.readouterr().err.lower()
    connection = open_database(database_path)
    assert connection.execute("SELECT COUNT(*) FROM experiments").fetchone()[0] == 1
    connection.close()


def test_rank_races_reports_saved_clean_results_offline(monkeypatch, capsys, tmp_path):
    database_path = tmp_path / "races.sqlite3"
    connection = open_database(database_path)
    try:
        save_car_configuration(connection, CarConfiguration(
            "config-1", "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
        ))
        connection.executemany(
            """INSERT INTO races (
                race_id, configuration_id, target_distance, distance_completed, duration_seconds,
                status, end_reason, game_verified, hits_taken, started_at, ended_at
            ) VALUES (?, 'config-1', 1480, ?, ?, 'ended', ?, ?, ?,
                      '2026-11-26T00:00:00+00:00', '2026-11-26T00:03:00+00:00')""",
            [
                ("finish", 1480, 140, "reached_cambridge", 1, 0),
                ("hit", 1480, 90, "ended_after_hit", 1, 1),
            ],
        )
        connection.execute(
            """INSERT INTO experiments VALUES
               ('experiment', '2026-11-26', 'config-1', '{}', NULL, 'planned', 'compare')"""
        )
        connection.execute("UPDATE races SET experiment_id = 'experiment' WHERE race_id = 'hit'")
        connection.commit()
    finally:
        connection.close()
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)
    monkeypatch.setattr(cli, "sync_playwright", lambda: pytest.fail("No game connection expected"))

    assert cli.main(["rank-races", "--configuration", "config-1"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ranking"]["ranked"][0]["race_id"] == "finish"
    assert result["ranking"]["fastest_full_route"]["race_id"] == "finish"
    assert result["ranking"]["excluded"][0]["race_id"] == "hit"
    assert cli.main(["rank-races", "--experiment", "experiment"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["filters"]["experiment_id"] == "experiment"
    assert result["ranking"]["ranked"] == []
    assert result["ranking"]["excluded"][0]["race_id"] == "hit"


def test_rank_races_reports_missing_database_without_creating_it(monkeypatch, capsys, tmp_path):
    path = tmp_path / "missing.sqlite3"
    monkeypatch.setattr(cli, "default_database_path", lambda: path)
    assert cli.main(["rank-races"]) == 2
    assert "database" in capsys.readouterr().err.lower()
    assert not path.exists()


def test_compare_layouts_reports_offline_matches_and_limitations(monkeypatch, capsys, tmp_path):
    path = tmp_path / "layout.sqlite3"
    connection = open_database(path)
    try:
        save_car_configuration(connection, CarConfiguration("config", "2026-11-26", {}, {}, "baseline"))
        connection.executemany(
            "INSERT INTO races (race_id, configuration_id, target_distance) VALUES (?, 'config', 1480)",
            [("first",), ("second",)],
        )
        connection.executemany(
            "INSERT INTO road_feature_observations (observation_id, race_id, kind, route_distance, lane) "
            "VALUES (?, ?, 'surge_strip', ?, 1)",
            [("a", "first", 100), ("b", "second", 100.5)],
        )
        connection.commit()
    finally:
        connection.close()
    monkeypatch.setattr(cli, "default_database_path", lambda: path)
    monkeypatch.setattr(cli, "sync_playwright", lambda: pytest.fail("No game connection expected"))
    assert cli.main(["compare-layouts", "first", "second", "--tolerance-km", "1"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["comparison"]["matches"][0]["first"]["observation_id"] == "a"
    assert result["comparison"]["matches"][0]["second"]["observation_id"] == "b"
    assert "repeatability" in result["warning"]
    assert "absence" in result["warning"]


def test_compare_layouts_reports_errors_without_creating_database(monkeypatch, capsys, tmp_path):
    path = tmp_path / "missing.sqlite3"
    monkeypatch.setattr(cli, "default_database_path", lambda: path)
    assert cli.main(["compare-layouts", "first", "second", "--tolerance-km", "1"]) == 2
    assert "database" in capsys.readouterr().err.lower()
    assert not path.exists()


def test_experiment_summary_reports_recorded_status_and_linked_races(monkeypatch, capsys, tmp_path):
    path = tmp_path / "experiments.sqlite3"
    connection = open_database(path)
    try:
        save_car_configuration(connection, CarConfiguration("config", "2026-11-26", {}, {}, "baseline"))
        connection.execute(
            """INSERT INTO experiments VALUES
               ('experiment', '2026-11-26', 'config', '{"dimension":"power_delivery"}',
                NULL, 'planned', 'compare')"""
        )
        connection.execute(
            """INSERT INTO races (race_id, configuration_id, target_distance, experiment_id)
               VALUES ('race', 'config', 1480, 'experiment')"""
        )
        connection.commit()
    finally:
        connection.close()
    monkeypatch.setattr(cli, "default_database_path", lambda: path)
    monkeypatch.setattr(cli, "sync_playwright", lambda: pytest.fail("No game connection expected"))
    assert cli.main(["experiment-summary", "experiment"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["experiment"]["status"] == "planned"
    assert result["experiment"]["race_ids"] == ["race"]
    assert "prove" in result["warning"]
    assert cli.main(["experiment-summary", "missing"]) == 2
    assert "not found" in capsys.readouterr().err


def test_link_experiment_race_saves_existing_records_without_game_access(monkeypatch, capsys, tmp_path):
    path = tmp_path / "experiments.sqlite3"
    connection = open_database(path)
    try:
        save_car_configuration(connection, CarConfiguration(
            "baseline", "2026-11-26", {"aerodynamics": "Balanced", "tyres_and_chassis": "Balanced"},
            {"power_delivery": "Balanced"}, "baseline",
        ))
        record_experiment_proposal(
            connection, experiment_id="experiment", baseline_configuration_id="baseline",
            created_at="2026-11-26T01:00:00+00:00", rationale="compare",
            proposal=ExperimentProposal(
                SetupCombination("Attack", "Balanced", "Balanced"),
                "power_delivery", "Balanced", "Attack", None,
            ),
        )
        connection.execute(
            "INSERT INTO races (race_id, configuration_id, target_distance) VALUES ('race', 'baseline', 1480)"
        )
        connection.commit()
    finally:
        connection.close()
    monkeypatch.setattr(cli, "default_database_path", lambda: path)
    monkeypatch.setattr(cli, "sync_playwright", lambda: pytest.fail("No game connection expected"))
    assert cli.main(["link-experiment-race", "experiment", "race"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["experiment_id"] == "experiment"
    assert result["race_id"] == "race"
    assert "prove" in result["warning"]
    connection = open_database(path)
    try:
        assert connection.execute("SELECT experiment_id FROM races WHERE race_id = 'race'").fetchone()[0] == "experiment"
    finally:
        connection.close()
    assert cli.main(["link-experiment-race", "experiment", "missing"]) == 2
    assert "not found" in capsys.readouterr().err


def test_evaluate_policy_uses_explicit_attempts_and_reports_unknown_rate(monkeypatch, capsys, tmp_path):
    database_path = tmp_path / "policy.sqlite3"
    connection = open_database(database_path)
    try:
        save_car_configuration(connection, CarConfiguration(
            "config", "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
        ))
        connection.execute(
            """INSERT INTO policy_versions (policy_version_id, version, created_at, method)
               VALUES ('policy', 'v1', '2026-11-26T00:00:00+00:00', 'rules')"""
        )
        connection.execute(
            """INSERT INTO races (race_id, configuration_id, policy_version_id, target_distance,
                                  status, started_at)
               VALUES ('attempt', 'config', 'policy', 1480, 'interrupted', NULL)"""
        )
        connection.commit()
    finally:
        connection.close()
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)
    monkeypatch.setattr(cli, "sync_playwright", lambda: pytest.fail("No game connection expected"))
    assert cli.main(["evaluate-policy", "policy", "config", "attempt"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["evaluation"]["attempt_ids"] == ["attempt"]
    assert result["evaluation"]["unknown_start_attempts"] == 1
    assert result["evaluation"]["clean_run_rate"] is None
    assert result["sample_targets"] == {"baseline_50_percent": None, "final_90_percent": None}
    assert cli.main(["policy-history", "policy"]) == 0
    assert json.loads(capsys.readouterr().out)["snapshots"] == []
    assert cli.main(["evaluate-policy", "policy", "config", "attempt", "--save"]) == 2
    unknown_snapshot_id = json.loads(capsys.readouterr().out)["snapshot_id"]
    connection = open_database(database_path)
    try:
        connection.execute(
            "UPDATE races SET started_at = '2026-11-26T00:00:00+00:00' WHERE race_id = 'attempt'"
        )
        connection.commit()
    finally:
        connection.close()
    assert cli.main(["evaluate-policy", "policy", "config", "attempt"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["evaluation"]["clean_run_rate"] == 0
    assert result["evaluation"]["started_attempts"] == 1
    assert result["sample_targets"] == {"baseline_50_percent": False, "final_90_percent": False}
    assert cli.main(["policy-history", "policy"]) == 0
    snapshots = json.loads(capsys.readouterr().out)["snapshots"]
    assert [item["snapshot_id"] for item in snapshots] == [unknown_snapshot_id]
    assert snapshots[0]["evaluation"]["clean_run_rate"] is None

    assert cli.main(["evaluate-policy", "policy", "config", "attempt", "--save"]) == 0
    result = json.loads(capsys.readouterr().out)
    snapshot_id = result["snapshot_id"]
    assert snapshot_id
    assert cli.main(["policy-history", "policy"]) == 0
    history = json.loads(capsys.readouterr().out)
    assert [item["policy_version_id"] for item in history["ancestry"]] == ["policy"]
    saved = next(item for item in history["snapshots"] if item["snapshot_id"] == snapshot_id)
    assert saved["evaluation"]["clean_run_rate"] == 0
    assert saved["evaluation"]["selection"] == "explicit"
    assert saved["attempt_evidence"][0]["race_id"] == "attempt"
    assert "comparable" in history["warning"]
    assert cli.main(["compare-policy-snapshots", unknown_snapshot_id, snapshot_id]) == 0
    comparison = json.loads(capsys.readouterr().out)
    assert comparison["comparison"]["baseline"]["clean_run_rate"] is None
    assert comparison["comparison"]["clean_run_rate_delta"] is None
    assert comparison["comparison"]["candidate_selection"] == "explicit"
    assert "overlap" in comparison["warning"]
    assert cli.main(["compare-sample-improvement", unknown_snapshot_id, snapshot_id]) == 0
    improvement = json.loads(capsys.readouterr().out)
    assert improvement["comparison"]["sample_meets_10_percent"] is None
    assert "SC-006" in improvement["warning"]
    assert cli.main(["compare-policy-snapshots", snapshot_id, "missing"]) == 2
    assert "not found" in capsys.readouterr().err
    assert cli.main(["policy-progress", "policy", "config"]) == 0
    progress = json.loads(capsys.readouterr().out)
    assert len(progress["progress"]["snapshots"]) == 2
    assert progress["progress"]["snapshots"][0]["average_verified_distance"] is None
    assert all(item["selection"] == "explicit" for item in progress["progress"]["snapshots"])
    assert "overlap" in progress["warning"]


def test_evaluate_policy_can_include_all_recorded_attempts(monkeypatch, capsys, tmp_path):
    database_path = tmp_path / "policy-all.sqlite3"
    connection = open_database(database_path)
    save_car_configuration(connection, CarConfiguration(
        "config", "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
    ))
    connection.execute(
        """INSERT INTO policy_versions (policy_version_id, version, created_at, method)
           VALUES ('policy', 'v1', '2026-11-26T00:00:00+00:00', 'rules')"""
    )
    connection.executemany(
        """INSERT INTO races (race_id, configuration_id, policy_version_id, target_distance,
                              status, started_at)
           VALUES (?, 'config', 'policy', 1480, 'interrupted', ?)""",
        [("started", "2026-11-26T00:00:00+00:00"), ("unknown", None)],
    )
    connection.commit()
    connection.close()
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)

    assert cli.main(["evaluate-policy", "policy", "config", "--all-attempts", "--save"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["selection"] == "all_recorded"
    assert result["evaluation"]["attempt_ids"] == ["started", "unknown"]
    assert result["evaluation"]["unknown_start_attempts"] == 1
    assert result["snapshot_id"]
    connection = open_database(database_path)
    try:
        snapshots = load_policy_evaluation_snapshots(connection, "policy")
        assert [item["race_id"] for item in snapshots[0].attempt_evidence] == ["started", "unknown"]
        assert snapshots[0].evaluation["selection"] == "all_recorded"
    finally:
        connection.close()

    assert cli.main(["policy-progress", "policy", "config"]) == 0
    assert json.loads(capsys.readouterr().out)["progress"]["snapshots"][0]["selection"] == "all_recorded"
    assert cli.main(["evaluate-policy", "policy", "config", "started", "--all-attempts"]) == 2
    assert "either" in capsys.readouterr().err.lower()
    assert cli.main(["evaluate-policy", "policy", "config"]) == 2
    assert "either" in capsys.readouterr().err.lower()


def test_compare_sample_improvement_reports_selected_saved_results_offline(monkeypatch, capsys, tmp_path):
    database_path = tmp_path / "policy.sqlite3"
    connection = open_database(database_path)
    try:
        save_car_configuration(connection, CarConfiguration(
            "config", "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
        ))
        connection.execute(
            "INSERT INTO policy_versions (policy_version_id, version, created_at, method) "
            "VALUES ('policy', 'v1', '2026-11-26T00:00:00+00:00', 'rules')"
        )
        for race, distance in (("baseline", 1000), ("candidate", 1100)):
            connection.execute(
                """INSERT INTO races (race_id, configuration_id, policy_version_id, target_distance,
                    distance_completed, duration_seconds, status, end_reason, game_verified, hits_taken,
                    started_at, ended_at)
                   VALUES (?, 'config', 'policy', 1480, ?, 100, 'ended', 'charge_empty', 1, 0,
                           '2026-11-26T00:00:00+00:00', '2026-11-26T00:03:00+00:00')""",
                (race, distance),
            )
        connection.commit()
        for race in ("baseline", "candidate"):
            record_policy_evaluation(
                connection, "policy", "config", (race,), snapshot_id=race,
                created_at="2026-11-26T01:00:00+00:00",
            )
    finally:
        connection.close()
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)
    monkeypatch.setattr(cli, "sync_playwright", lambda: pytest.fail("No game connection expected"))

    assert cli.main(["compare-sample-improvement", "baseline", "candidate"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["comparison"]["metric"] == "distance"
    assert result["comparison"]["relative_improvement"] == pytest.approx(0.1)
    assert result["comparison"]["sample_meets_10_percent"] is True
    assert "not proof of SC-006" in result["warning"]
    assert cli.main(["compare-sample-improvement", "baseline", "missing"]) == 2
    assert "cannot compare sample improvement" in capsys.readouterr().err


def test_policy_history_reports_missing_database_or_policy(monkeypatch, capsys, tmp_path):
    path = tmp_path / "policy.sqlite3"
    monkeypatch.setattr(cli, "default_database_path", lambda: path)
    assert cli.main(["policy-history", "missing"]) == 2
    assert "database" in capsys.readouterr().err.lower()
    assert not path.exists()
    assert cli.main(["policy-progress", "missing", "config"]) == 2
    assert "database" in capsys.readouterr().err.lower()
    assert not path.exists()
    connection = open_database(path)
    connection.close()
    assert cli.main(["policy-history", "missing"]) == 2
    assert "policy" in capsys.readouterr().err.lower()


def test_road_feature_report_is_offline_and_preserves_unknown_effects(monkeypatch, capsys, tmp_path):
    database_path = tmp_path / "features.sqlite3"
    connection = open_database(database_path)
    save_car_configuration(connection, CarConfiguration(
        "config", "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
    ))
    connection.executemany(
        "INSERT INTO races (race_id, configuration_id, target_distance) VALUES (?, 'config', 1480)",
        [("race",), ("empty",)],
    )
    connection.commit()
    save_road_feature_observation(connection, RoadFeatureObservation(
        "feature", "race", "surge_strip", 100, lane=2, speed_effect=0, energy_effect=None,
        evidence_ref="local evidence",
    ))
    connection.close()
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)
    monkeypatch.setattr(cli, "sync_playwright", lambda: pytest.fail("No game connection expected"))
    assert cli.main(["road-feature-evidence", "race"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["race"]["configuration_id"] == "config"
    assert result["observations"][0]["speed_effect"] == 0
    assert result["observations"][0]["energy_effect"] is None
    assert result["observations"][0]["evidence_ref"] == "local evidence"
    assert "caus" in result["warning"]
    assert cli.main(["road-feature-evidence", "empty"]) == 0
    assert json.loads(capsys.readouterr().out)["observations"] == []
    assert cli.main(["road-feature-evidence", "missing"]) == 2
    assert "not found" in capsys.readouterr().err.lower()


def test_road_feature_report_does_not_create_missing_database(monkeypatch, capsys, tmp_path):
    database_path = tmp_path / "missing.sqlite3"
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)
    assert cli.main(["road-feature-evidence", "race"]) == 2
    assert "database" in capsys.readouterr().err.lower()
    assert not database_path.exists()


def test_compare_setups_reports_evidence_and_preview_exclusions_without_game(
    monkeypatch, capsys, tmp_path
):
    database_path = tmp_path / "setups.sqlite3"
    connection = open_database(database_path)
    try:
        save_car_configuration(connection, CarConfiguration(
            "config-1", "2026-11-26T00:00:00+00:00",
            {"development_levels": {
                "Pace": 4, "Range": 4, "Regen": 3, "Slipstream": 2, "Resilience": 1,
            }},
            {}, "baseline",
        ))
        save_setup_evaluation(connection, SetupEvaluation(
            "evaluation-1", "2026-11-26T00:00:00+00:00", "config-1",
            "running", 27, 1, False,
        ))
        for label, value, unit, category in (
            ("0-180 km/h", 4.4, "s", "acceleration"),
            ("Steady top speed", 353.6, "km/h", "cruise"),
            ("Clear-air charge use", 997, "J/m", "cruise"),
        ):
            save_setup_measurement(connection, SetupMeasurement(
                label, "evaluation-1", "config-1", "2026-11-26T00:01:00+00:00",
                label, value, unit, category, "candidate", development_preview=False,
            ))
        save_setup_measurement(connection, SetupMeasurement(
            "preview", "evaluation-1", "config-1", "2026-11-26T00:01:00+00:00",
            "Steady top speed", 400, "km/h", "cruise", "candidate",
            development_preview=True,
        ))
    finally:
        connection.close()
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)

    def unexpected_playwright():
        pytest.fail("Offline comparisons must not attach to the game")

    monkeypatch.setattr(cli, "sync_playwright", unexpected_playwright)
    assert cli.main(["compare-setups", "evaluation-1"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "provisional"
    assert result["evaluation"]["combinations_expected"] == 27
    assert result["evaluation"]["combinations_observed"] == 1
    assert result["comparison"]["frontier"][0]["top_speed_km_h"] == 353.6
    assert result["comparison"]["ignored"] == [
        {"measurement_id": "preview", "reason": "unfitted development preview"}
    ]
    assert "not" in result["comparison"]["explanation"].lower()


def test_setup_coverage_reports_recorded_and_unseen_combinations_offline(monkeypatch, capsys, tmp_path):
    database_path = tmp_path / "setups.sqlite3"
    connection = open_database(database_path)
    save_car_configuration(connection, CarConfiguration(
        "baseline", "2026-11-26T00:00:00+00:00",
        {"aerodynamics": "Balanced", "tyres_and_chassis": "Balanced"},
        {"power_delivery": "Balanced"}, "baseline",
    ))
    save_car_configuration(connection, CarConfiguration(
        "unknown", "2026-11-26T00:00:00+00:00", {}, {}, "experiment",
    ))
    save_car_configuration(connection, CarConfiguration(
        "outside", "2026-11-26T00:00:00+00:00",
        {"aerodynamics": "Balanced", "tyres_and_chassis": "Balanced"},
        {"power_delivery": "Unlisted"}, "experiment",
    ))
    save_setup_evaluation(connection, SetupEvaluation(
        "evaluation", "2026-11-26T00:00:00+00:00", "baseline", "running", 27, 1, False,
    ))
    save_setup_evaluation(connection, SetupEvaluation(
        "empty", "2026-11-26T00:00:00+00:00", "baseline", "running", 27, 0, False,
    ))
    for measurement_id, config in (
        ("visible", "baseline"), ("visible-2", "baseline"),
        ("unmapped", "unknown"), ("unlisted", "outside"),
    ):
        save_setup_measurement(connection, SetupMeasurement(
            measurement_id, "evaluation", config, "2026-11-26T00:01:00+00:00",
            "0-180 km/h", 4.4, "s", "acceleration", "candidate",
            raw_text="4.4 s", development_preview=True,
        ))
    connection.close()
    options = {
        "power_delivery": ["Balanced", "Attack", "Efficient"],
        "aerodynamics": ["Balanced", "Tow", "Speed"],
        "tyres_and_chassis": ["Balanced", "Agile", "Stable"],
    }
    options_path = tmp_path / "options.json"
    options_path.write_text(json.dumps(options), encoding="utf-8")
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)
    monkeypatch.setattr(cli, "sync_playwright", lambda: pytest.fail("No game connection expected"))
    assert cli.main(["setup-coverage", "evaluation", str(options_path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert len(result["coverage"]["observed"]) == 1
    assert len(result["coverage"]["unobserved"]) == 26
    assert result["recorded_configurations"][0]["configuration_id"] == "baseline"
    assert result["recorded_configurations"][0]["measurement_ids"] == ["visible", "visible-2"]
    assert len(result["measurements"]) == 4
    preview = next(item for item in result["measurements"] if item["measurement_id"] == "visible")
    assert preview["raw_text"] == "4.4 s"
    assert preview["development_preview"] is True
    assert result["comparison_status"] == "available"
    assert result["comparison"]["ignored"][0]["reason"] == "unfitted development preview"
    assert [item["configuration_id"] for item in result["unmapped_configurations"]] == ["outside", "unknown"]
    assert "outside" in result["unmapped_configurations"][0]["reason"]
    assert "missing" in result["unmapped_configurations"][1]["reason"]
    assert "complete" in result["warning"]
    assert cli.main(["setup-coverage", "empty", str(options_path)]) == 0
    empty = json.loads(capsys.readouterr().out)
    assert empty["comparison_status"] == "no_measurements"
    assert empty["comparison"] is None
    assert len(empty["coverage"]["unobserved"]) == 27


def test_setup_coverage_rejects_duplicate_or_invalid_options(monkeypatch, capsys, tmp_path):
    database_path = tmp_path / "setups.sqlite3"
    connection = open_database(database_path)
    connection.close()
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)
    options = tmp_path / "options.json"
    options.write_text('{"power_delivery":[],"power_delivery":[]}', encoding="utf-8")
    assert cli.main(["setup-coverage", "missing", str(options)]) == 2
    assert "duplicate" in capsys.readouterr().err.lower()


def test_compare_setups_reports_missing_database_without_creating_it(monkeypatch, capsys, tmp_path):
    path = tmp_path / "missing.sqlite3"
    monkeypatch.setattr(cli, "default_database_path", lambda: path)

    assert cli.main(["compare-setups", "missing"]) == 2
    assert "database" in capsys.readouterr().err.lower()
    assert not path.exists()


def test_compare_setups_reports_missing_evaluation_and_empty_measurements(
    monkeypatch, capsys, tmp_path
):
    path = tmp_path / "setups.sqlite3"
    connection = open_database(path)
    try:
        save_car_configuration(connection, CarConfiguration(
            "config-1", "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
        ))
        save_setup_evaluation(connection, SetupEvaluation(
            "evaluation-1", "2026-11-26T00:00:00+00:00", "config-1",
            "running", 27, 0, False,
        ))
    finally:
        connection.close()
    monkeypatch.setattr(cli, "default_database_path", lambda: path)

    assert cli.main(["compare-setups", "missing"]) == 2
    assert "missing" in capsys.readouterr().err.lower()
    assert cli.main(["compare-setups", "evaluation-1"]) == 2
    assert "measurement" in capsys.readouterr().err.lower()


def test_compare_setups_reports_incomplete_development_evidence(
    monkeypatch, capsys, tmp_path
):
    path = tmp_path / "setups.sqlite3"
    connection = open_database(path)
    try:
        save_car_configuration(connection, CarConfiguration(
            "config-1", "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
        ))
        save_setup_evaluation(connection, SetupEvaluation(
            "evaluation-1", "2026-11-26T00:00:00+00:00", "config-1",
            "running", 27, 1, False,
        ))
        save_setup_measurement(connection, SetupMeasurement(
            "measurement-1", "evaluation-1", "config-1", "2026-11-26T00:01:00+00:00",
            "0-180 km/h", 4.4, "s", "acceleration", "candidate", development_preview=False,
        ))
    finally:
        connection.close()
    monkeypatch.setattr(cli, "default_database_path", lambda: path)

    assert cli.main(["compare-setups", "evaluation-1"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "insufficient_evidence"
    assert "development" in result["comparison"]["excluded"][0]["reason"]


def test_catalogue_command_prints_only_catalogue(monkeypatch, capsys, tmp_path):
    page = FakePage()
    database_path = tmp_path / "catalogue.sqlite3"
    monkeypatch.setattr(cli, "sync_playwright", FakePlaywright)
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)

    @contextmanager
    def fake_attach(browser_type):
        yield page

    monkeypatch.setattr(cli, "attach_to_game", fake_attach)

    assert cli.main(["catalogue"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["screens"] == ["Garage"]
    assert output["controls"] == ["Start your run"]
    assert output["unobserved_setup_categories"] == [
        "Power delivery",
        "Aerodynamics",
        "Tyres and chassis",
    ]
    assert output["unobserved_guide_mechanics"] == ["surge strips", "slipstream"]
    connection = open_database(database_path)
    try:
        assert load_game_catalogue(
            connection,
            output["catalogue_id"],
        ).controls == ("Start your run",)
    finally:
        connection.close()


def test_catalogue_persists_visible_guide_mechanics_and_reports_missing(monkeypatch, capsys, tmp_path):
    class Guide:
        def is_visible(self):
            return True

        def inner_text(self, *, timeout=None):
            return (
                "Recharge stripsDrive over surge strips to recharge. "
                "Hit them in a row to build a chain that boosts each charge."
                "Surge stripOnly collected on the ground. "
                "Jumping over one counts as a miss and breaks the chain."
            )

    class Guides:
        def count(self):
            return 1

        def nth(self, index):
            assert index == 0
            return Guide()

    class GuidePage(FakePage):
        def locator(self, selector):
            return Guides() if selector == ".fc-guide-screen" else super().locator(selector)

    path = tmp_path / "catalogue.sqlite3"
    monkeypatch.setattr(cli, "sync_playwright", FakePlaywright)
    monkeypatch.setattr(cli, "default_database_path", lambda: path)

    @contextmanager
    def fake_attach(browser_type):
        yield GuidePage()

    monkeypatch.setattr(cli, "attach_to_game", fake_attach)
    assert cli.main(["catalogue"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["unobserved_guide_mechanics"] == ["slipstream"]
    connection = open_database(path)
    try:
        saved = load_game_catalogue(connection, output["catalogue_id"])
        assert "Surge strips recharge on the ground; jumping over one breaks the chain" in saved.race_rules
    finally:
        connection.close()


def test_catalogue_command_reports_auth_error_without_credentials(
    monkeypatch, capsys
):
    monkeypatch.setattr(cli, "sync_playwright", FakePlaywright)

    @contextmanager
    def fake_attach(browser_type):
        raise AuthenticationRequiredError("Complete sign-in yourself.")
        yield

    monkeypatch.setattr(cli, "attach_to_game", fake_attach)

    assert cli.main(["catalogue"]) == 2
    assert "Complete sign-in yourself." in capsys.readouterr().err


def test_catalogue_can_combine_owner_selected_screens(monkeypatch, capsys, tmp_path):
    class SelectedPage(FakePage):
        text = "Garage\nPower delivery\nBalanced"

        def inner_text(self, timeout=None):
            return self.text

    page = SelectedPage()
    database_path = tmp_path / "catalogue.sqlite3"
    monkeypatch.setattr(cli, "sync_playwright", FakePlaywright)
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)

    @contextmanager
    def fake_attach(browser_type):
        yield page

    monkeypatch.setattr(cli, "attach_to_game", fake_attach)

    assert cli.main(["catalogue"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["unobserved_categories"] == ["controls", "race_rules"]

    page.text = (
        "Race\nGarage\nStart your run\nDover stop: 1,240 km\n"
        "CHARGE 100% / 298 KW\nVELOCITY\nRUN TIME\nOF 1,480 KM\n"
        "W or the Up arrow moves you up a lane, S or Down moves you down. "
        "On touch, use the lane buttons.\n"
        "Drive as far as you can from Milan to Cambridge. "
        "Your furthest run sets your leaderboard place."
    )
    assert cli.main(["catalogue", "--append", first["catalogue_id"]]) == 0
    combined = json.loads(capsys.readouterr().out)

    assert set(combined["screens"]) == {"Race", "Garage"}
    assert combined["screens"].count("Garage") == 1
    assert combined["car_options"] == ["Power delivery", "Balanced"]
    assert combined["controls"] == [
        "Start your run",
        "W or Up: lane up; S or Down: lane down",
    ]
    assert combined["race_rules"] == [
        "Dover stop: 1,240 km",
        "Furthest run determines leaderboard place",
        "Route length: 1,480 km",
    ]
    assert combined["unobserved_categories"] == []
    assert combined["catalogue_id"] != first["catalogue_id"]
    connection = open_database(database_path)
    try:
        assert load_game_catalogue(connection, first["catalogue_id"]).screens == (
            "Garage",
        )
        stored = load_game_catalogue(connection, combined["catalogue_id"])
        assert set(stored.screens) == {"Race", "Garage"}
        assert stored.car_options == ("Power delivery", "Balanced")
        assert stored.controls == tuple(combined["controls"])
        assert stored.race_rules == tuple(combined["race_rules"])
    finally:
        connection.close()


def test_catalogue_reports_missing_previous_id_before_attaching(
    monkeypatch, capsys, tmp_path
):
    database_path = tmp_path / "catalogue.sqlite3"
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)

    def unexpected_playwright():
        pytest.fail("A missing catalogue must not attach to the game")

    monkeypatch.setattr(cli, "sync_playwright", unexpected_playwright)

    assert cli.main(["catalogue", "--append", "missing-id"]) != 0
    assert "missing-id" in capsys.readouterr().err


def test_catalogue_saves_selected_setup_and_reports_missing_categories(
    monkeypatch, capsys, tmp_path
):
    class Selection:
        def __init__(self, value):
            self.value = value

        def is_visible(self):
            return True

        def locator(self, selector):
            assert selector == "option:checked"
            return self

        def count(self):
            return int(self.value is not None)

        def get_attribute(self, name):
            assert name == "label"
            return None

        def inner_text(self, timeout=None):
            return self.value

    class SetupPage(FakePage):
        values = {
            "Power delivery": "Endurance",
            "Aerodynamics": "Tow",
            "Tyres and chassis": None,
        }

        def get_by_label(self, label, *, exact):
            assert exact
            return Selection(self.values[label])

    database_path = tmp_path / "catalogue.sqlite3"
    monkeypatch.setattr(cli, "sync_playwright", FakePlaywright)
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)
    page = SetupPage()

    @contextmanager
    def fake_attach(browser_type):
        yield page

    monkeypatch.setattr(cli, "attach_to_game", fake_attach)
    assert cli.main(["catalogue"]) == 0
    output = json.loads(capsys.readouterr().out)

    assert output["unobserved_setup_categories"] == ["Tyres and chassis"]
    page.values = {
        "Power delivery": None,
        "Aerodynamics": None,
        "Tyres and chassis": "Agile",
    }
    assert cli.main(["catalogue", "--append", output["catalogue_id"]]) == 0
    combined = json.loads(capsys.readouterr().out)
    assert combined["unobserved_setup_categories"] == []

    connection = open_database(database_path)
    try:
        catalogue = load_game_catalogue(connection, combined["catalogue_id"])
        assert "Power delivery: Endurance" in catalogue.car_options
        assert "Aerodynamics: Tow" in catalogue.car_options
        assert "Tyres and chassis: Agile" in catalogue.car_options
    finally:
        connection.close()


def test_inspect_frame_reports_experimental_candidates_without_browser_or_database(
    monkeypatch, capsys, tmp_path
):
    image = np.full((490, 1199, 3), 75, dtype=np.uint8)
    cv2.fillConvexPoly(
        image, np.array([[210, 266], [200, 286], [220, 286]], dtype=np.int32),
        (0, 130, 255),
    )
    cv2.rectangle(image, (800, 412), (864, 422), (90, 160, 50), -1)
    cv2.ellipse(image, (350, 410), (13, 10), 0, 0, 360, (35, 40, 45), -1)
    cv2.line(image, (345, 405), (355, 408), (100, 105, 110), 1)
    cv2.line(image, (346, 411), (356, 414), (100, 105, 110), 1)
    for dx, dy, end in ((0, 0, 15), (10, 4, 15), (20, 9, 10)):
        cv2.fillConvexPoly(
            image,
            np.array([
                [500 + dx, 350 + dy + 5], [500 + dx + end - 4, 350 + dy],
                [500 + dx + end, 350 + dy + 2], [500 + dx + 4, 350 + dy + 7],
            ], dtype=np.int32),
            (50, 200, 230),
        )
    encoded, buffer = cv2.imencode(".png", image)
    assert encoded
    path = tmp_path / "frame.png"
    path.write_bytes(buffer.tobytes())

    def unexpected_use(*args, **kwargs):
        pytest.fail("Offline frame inspection must not attach or open the database")

    monkeypatch.setattr(cli, "sync_playwright", unexpected_use)
    monkeypatch.setattr(cli, "open_database", unexpected_use)

    assert cli.main([
        "inspect-frame", str(path), "--lane-edges", "257", "320", "386", "455"
    ]) == 0
    output = json.loads(capsys.readouterr().out)

    assert output["image_size"] == {"width": 1199, "height": 490}
    assert output["lane_edges_px"] == [257, 320, 386, 455]
    assert [(item["kind"], item["lane"]) for item in output["candidates"]] == [
        ("possible_cone", 1),
        ("possible_surge_strip_segment", 3),
        ("possible_barrier", 2),
        ("possible_tyre_stack", 3),
    ]
    assert output["capture_age_ms"] is None
    assert "other cars" in output["unimplemented_observations"]
    assert "complete barrier recognition" in output["unimplemented_observations"]
    assert "complete tyre-stack recognition" in output["unimplemented_observations"]
    assert "not" in output["warning"].lower()


@pytest.mark.parametrize("content", [None, b"", b"not an image"])
def test_inspect_frame_reports_unreadable_or_invalid_image(capsys, tmp_path, content):
    path = tmp_path / "frame.png"
    if content is not None:
        path.write_bytes(content)

    assert cli.main([
        "inspect-frame", str(path), "--lane-edges", "0", "1", "2", "3"
    ]) == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "frame" in output.err.lower()


def test_inspect_frame_rejects_invalid_lane_edges(capsys, tmp_path):
    encoded, buffer = cv2.imencode(".png", np.zeros((20, 20, 3), dtype=np.uint8))
    assert encoded
    path = tmp_path / "frame.png"
    path.write_bytes(buffer.tobytes())

    assert cli.main([
        "inspect-frame", str(path), "--lane-edges", "0", "10", "5", "20"
    ]) == 2
    assert "lane" in capsys.readouterr().err.lower()


def test_inspect_frame_empty_candidates_do_not_imply_a_clear_lane(capsys, tmp_path):
    encoded, buffer = cv2.imencode(".png", np.zeros((490, 1199, 3), dtype=np.uint8))
    assert encoded
    path = tmp_path / "frame.png"
    path.write_bytes(buffer.tobytes())

    assert cli.main([
        "inspect-frame", str(path), "--lane-edges", "257", "320", "386", "455"
    ]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["candidates"] == []
    assert "clear" in output["warning"].lower()
