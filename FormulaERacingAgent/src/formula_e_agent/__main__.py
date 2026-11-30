import argparse
import json
import os
import sqlite3
import sys
import time
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence
from uuid import uuid4

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

from formula_e_agent import live_session
from formula_e_agent.browser.session import GameAccessError, attach_to_game
from formula_e_agent.experiments.runner import (
    SetupCombination,
    SetupOptions,
    compare_policy_snapshots,
    create_experiment_candidate,
    enumerate_setup_combinations,
    evaluate_policy_attempts,
    link_recorded_race_to_experiment,
    rank_recorded_races,
    record_experiment_proposal,
    record_policy_evaluation,
    replay_policy_snapshot,
    select_single_variable_experiments,
    setup_combination_coverage,
)
from formula_e_agent.experiments.setup_recommender import compare_setups
from formula_e_agent.perception.game_state import (
    TrackDetection,
    combine_catalogues,
    observe_visible_page,
    unobserved_guide_mechanics,
    unobserved_setup_categories,
)
from formula_e_agent.perception.recognizer import (
    find_possible_barriers,
    find_possible_cones,
    find_possible_player_appearances,
    find_possible_player_lane,
    find_possible_surge_strips,
    find_possible_tyres,
)
from formula_e_agent.perception.validation import (
    evaluate_moment_accuracy,
    measure_detector,
    measure_player_appearance,
    parse_annotated_moments,
)
from formula_e_agent.persistence.database import open_database
from formula_e_agent.persistence.repository import (
    load_car_configuration,
    load_experiment_summary,
    load_game_catalogue,
    load_policy_ancestry,
    load_policy_evaluation_snapshots,
    load_road_feature_observations,
    load_setup_evaluation,
    load_setup_measurements,
    save_game_catalogue,
)
from formula_e_agent.reporting.summaries import (
    clean_run_sample_targets, compare_sample_improvement, load_policy_progress,
)
from formula_e_agent.strategy.layout_model import compare_recorded_layouts


def default_database_path() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        local_app_data = str(Path.home() / "AppData" / "Local")
    return Path(local_app_data) / "FormulaERacingAgent" / "agent.sqlite3"


def _catalogue(previous_id: str | None) -> int:
    with closing(open_database(default_database_path())) as connection:
        previous = None
        if previous_id is not None:
            try:
                previous = load_game_catalogue(connection, previous_id)
            except LookupError as error:
                print(f"formula-e-agent: {error}", file=sys.stderr)
                return 2
        with sync_playwright() as playwright:
            with attach_to_game(playwright.chromium) as page:
                observation = observe_visible_page(page)
        catalogue = observation.catalogue
        if previous is not None:
            catalogue = combine_catalogues(previous, catalogue)
        save_game_catalogue(connection, catalogue)
    output = asdict(catalogue)
    output["unobserved_categories"] = [
        name
        for name in ("screens", "controls", "race_rules", "car_options")
        if not output[name]
    ]
    output["unobserved_setup_categories"] = unobserved_setup_categories(catalogue)
    output["unobserved_guide_mechanics"] = unobserved_guide_mechanics(catalogue)
    print(json.dumps(output, indent=2))
    return 0


def _read_offline_image(path: Path) -> np.ndarray:
    encoded = path.read_bytes()
    if not encoded:
        raise ValueError(f"Image is empty: {path}")
    try:
        image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise ValueError(f"Cannot decode image: {path}") from error
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def _track_candidates(
    image: np.ndarray, lane_edges: tuple[int, int, int, int],
) -> tuple[TrackDetection, ...]:
    return (
        *find_possible_cones(image, lane_edges=lane_edges),
        *find_possible_surge_strips(image, lane_edges=lane_edges),
        *find_possible_barriers(image, lane_edges=lane_edges),
        *find_possible_tyres(image, lane_edges=lane_edges),
    )


def _inspect_frame(path: Path, lane_edges: tuple[int, int, int, int]) -> int:
    try:
        image = _read_offline_image(path)
    except (OSError, ValueError) as error:
        print(f"formula-e-agent: cannot read frame: {error}", file=sys.stderr)
        return 2
    try:
        candidates = _track_candidates(image, lane_edges)
    except ValueError as error:
        print(f"formula-e-agent: {error}", file=sys.stderr)
        return 2

    print(json.dumps({
        "image_size": {"width": image.shape[1], "height": image.shape[0]},
        "lane_edges_px": lane_edges,
        "capture_age_ms": None,
        "candidates": [asdict(candidate) for candidate in candidates],
        "unimplemented_observations": [
            "player", "lane geometry", "other cars",
            "complete barrier recognition", "complete tyre-stack recognition",
            "slipstream trails", "lane hints",
        ],
        "warning": (
            "Experimental observations only: candidates may be missed or incorrect; "
            "bounds may be partial, and an empty list does not mean the road is clear. "
            "Do not use for driving."
        ),
    }, indent=2))
    return 0


def _benchmark_frame(path: Path, lane_edges: tuple[int, int, int, int], iterations: int) -> int:
    if not 1 <= iterations <= 1000:
        print("formula-e-agent: iterations must be between 1 and 1000.", file=sys.stderr)
        return 2
    try:
        image = _read_offline_image(path)
        _track_candidates(image, lane_edges)
        start = time.perf_counter_ns()
        frame_times: list[int] = []
        for _ in range(iterations):
            frame_start = time.perf_counter_ns()
            _track_candidates(image, lane_edges)
            frame_ns = time.perf_counter_ns() - frame_start
            if frame_ns <= 0:
                raise ValueError("The monotonic clock did not advance during a detector pass.")
            frame_times.append(frame_ns)
        elapsed_ns = time.perf_counter_ns() - start
        if elapsed_ns <= 0 or elapsed_ns < sum(frame_times):
            raise ValueError("The monotonic clock returned inconsistent detector timings.")
        output = json.dumps({
            "image_size": {"width": image.shape[1], "height": image.shape[0]},
            "lane_edges_px": lane_edges,
            "warmup_frames": 1,
            "measured_frames": iterations,
            "elapsed_seconds": elapsed_ns / 1_000_000_000,
            "frames_per_second": iterations * 1_000_000_000 / elapsed_ns,
            "mean_processing_ms": elapsed_ns / iterations / 1_000_000,
            "minimum_detector_ms": min(frame_times) / 1_000_000,
            "maximum_detector_ms": max(frame_times) / 1_000_000,
            "detector_frames_at_least_100_ms": sum(
                duration >= 100_000_000 for duration in frame_times
            ),
            "warning": (
                "Timing repeats the same decoded image through four experimental detectors only, excluding "
                "capture, decoding, player and HUD recognition, tracking, action processing and frame age. "
                "It does not establish SC-010 or authorize driving."
            ),
        }, indent=2, allow_nan=False)
    except (OSError, ValueError, cv2.error) as error:
        print(f"formula-e-agent: cannot benchmark frame: {error}", file=sys.stderr)
        return 2
    print(output)
    return 0


def _inspect_player(
    path: Path, template_path: Path, threshold: float, lane_edges: tuple[int, int, int, int] | None
) -> int:
    try:
        image = _read_offline_image(path)
        template = _read_offline_image(template_path)
        if lane_edges is None:
            result = find_possible_player_appearances(image, template, threshold=threshold)
            lane_output = {}
        else:
            candidate = find_possible_player_lane(image, template, threshold=threshold, lane_edges=lane_edges)
            result = candidate.appearance
            lane_output = {"lane_edges_px": lane_edges, "candidate_lane": candidate.candidate_lane}
    except (OSError, ValueError, cv2.error) as error:
        print(f"formula-e-agent: cannot inspect player appearance: {error}", file=sys.stderr)
        return 2
    print(json.dumps({
        "image_size": {"width": image.shape[1], "height": image.shape[0]},
        "template_size": {"width": template.shape[1], "height": template.shape[0]},
        "threshold": threshold,
        "appearance": asdict(result),
        **lane_output,
        "warning": (
            "Experimental template matches only: other objects can match and the player can be missed. "
            "Nearby matches are suppressed and results are capped at ten. The template must match the "
            "image scale; this cannot establish identity, lane, frame freshness or safety. Do not use for driving."
        ),
    }, indent=2, allow_nan=False))
    return 0


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _parse_setup_options(data: object) -> SetupOptions:
    fields = ("power_delivery", "aerodynamics", "tyres_and_chassis")
    if (
        not isinstance(data, dict) or set(data) != set(fields)
        or any(not isinstance(data[field], list) for field in fields)
    ):
        raise ValueError("Options must provide arrays for all three setup dimensions.")
    return SetupOptions(data["power_delivery"], data["aerodynamics"], data["tyres_and_chassis"])


def _evaluate_perception(path: Path) -> int:
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object)
        report = evaluate_moment_accuracy(parse_annotated_moments(data))
    except (OSError, UnicodeError, ValueError) as error:
        print(f"formula-e-agent: cannot evaluate perception: {error}", file=sys.stderr)
        return 2
    print(json.dumps({
        "sample": asdict(report),
        "warning": (
            "Scores supplied annotations and observations only; it does not run perception, verify "
            "annotations, sample independence or representativeness, establish SC-003, or measure "
            "SC-010 update rate and action freshness. Do not use for driving."
        ),
    }, indent=2, allow_nan=False))
    return 0


def _measure_detector(path: Path, overlap: float) -> int:
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object)
        frames = measure_detector(data, base_path=path.parent, minimum_overlap=overlap)
    except (OSError, UnicodeError, ValueError) as error:
        print(f"formula-e-agent: cannot measure detector: {error}", file=sys.stderr)
        return 2
    print(json.dumps({
        "kind": data["kind"],
        "minimum_horizontal_iou": overlap,
        "frames": [asdict(frame) for frame in frames],
        "totals": {
            "matches": sum(len(frame.comparison.matches) for frame in frames),
            "misses": sum(len(frame.comparison.missed_annotations) for frame in frames),
            "false_positives": sum(len(frame.comparison.false_positive_detections) for frame in frames),
            "ambiguous_annotations": sum(len(frame.comparison.ambiguous_annotations) for frame in frames),
            "ambiguous_detections": sum(len(frame.comparison.ambiguous_detections) for frame in frames),
        },
        "warning": (
            "Results cover only the selected detector and supplied annotations; ambiguous matches are not "
            "classified as misses or false positives. Sample provenance and independence are not verified. "
            "This does not establish SC-003 or SC-010 and cannot authorize driving."
        ),
    }, indent=2, allow_nan=False))
    return 0


def _measure_player(path: Path, threshold: float, overlap: float) -> int:
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object)
        frames = measure_player_appearance(
            data, base_path=path.parent, threshold=threshold, minimum_overlap=overlap
        )
    except (OSError, UnicodeError, ValueError, cv2.error) as error:
        print(f"formula-e-agent: cannot measure player: {error}", file=sys.stderr)
        return 2
    print(json.dumps({
        "threshold": threshold,
        "minimum_box_iou": overlap,
        "frames": [asdict(frame) for frame in frames],
        "warning": (
            "Results compare appearance candidates with supplied boxes only; they do not prove player "
            "identity, lane, annotation quality, independent sampling or representativeness. False "
            "candidate counts are lower bounds when results are truncated; truncated player frames have "
            "unknown match status. This does not establish SC-003 or SC-010 and cannot authorize driving."
        ),
    }, indent=2, allow_nan=False))
    return 0


def _setup_coverage(evaluation_id: str, options_path: Path) -> int:
    path = default_database_path()
    if not path.is_file():
        print(f"formula-e-agent: setup database not found: {path}", file=sys.stderr)
        return 2
    try:
        data = json.loads(options_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object)
        options = _parse_setup_options(data)
        matrix = set(enumerate_setup_combinations(options))
        with closing(open_database(path)) as connection:
            connection.execute("BEGIN")
            evaluation = load_setup_evaluation(connection, evaluation_id)
            measurements = load_setup_measurements(connection, evaluation_id)
            original = load_car_configuration(connection, evaluation.original_configuration_id)
            configurations = tuple(
                load_car_configuration(connection, config_id)
                for config_id in sorted({item.configuration_id for item in measurements})
            )
        observed: list[SetupCombination] = []
        recorded: list[dict[str, object]] = []
        unmapped: list[dict[str, str]] = []
        for configuration in configurations:
            power = configuration.energy_settings.get("power_delivery")
            aero = configuration.component_settings.get("aerodynamics")
            tyres = configuration.component_settings.get("tyres_and_chassis")
            if any(not isinstance(value, str) or not value.strip() for value in (power, aero, tyres)):
                unmapped.append({
                    "configuration_id": configuration.configuration_id,
                    "reason": "setup choices missing or invalid",
                })
                continue
            combination = SetupCombination(power, aero, tyres)
            if combination not in matrix:
                unmapped.append({
                    "configuration_id": configuration.configuration_id,
                    "reason": "setup choices outside the supplied option matrix",
                })
                continue
            observed.append(combination)
            recorded.append({
                "configuration_id": configuration.configuration_id,
                "combination": asdict(combination),
                "measurement_ids": sorted(
                    item.measurement_id for item in measurements
                    if item.configuration_id == configuration.configuration_id
                ),
            })
        coverage = setup_combination_coverage(options, observed)
        comparison = (
            compare_setups(
                measurements, evaluation=evaluation, original_configuration=original,
                configurations=configurations,
            ) if measurements else None
        )
        output = json.dumps({
            "evaluation": asdict(evaluation),
            "coverage": asdict(coverage),
            "recorded_configurations": recorded,
            "unmapped_configurations": unmapped,
            "measurements": [asdict(item) for item in measurements],
            "comparison_status": "available" if comparison is not None else "no_measurements",
            "comparison": asdict(comparison) if comparison is not None else None,
            "warning": (
                "Options are caller-supplied and not verified as free or available. Observed means at least "
                "one record exists; it does not establish complete measurements, fitted status, usable "
                "development levels or race performance. Unmapped configurations are listed separately; "
                "the provisional comparison uses the entire evaluation, including unmapped configurations."
            ),
        }, indent=2, allow_nan=False)
    except (OSError, UnicodeError, LookupError, ValueError, sqlite3.Error) as error:
        print(f"formula-e-agent: cannot report setup coverage: {error}", file=sys.stderr)
        return 2
    print(output)
    return 0


def _compare_setups(evaluation_id: str) -> int:
    path = default_database_path()
    if not path.is_file():
        print(f"formula-e-agent: setup database not found: {path}", file=sys.stderr)
        return 2
    try:
        with closing(open_database(path)) as connection:
            evaluation = load_setup_evaluation(connection, evaluation_id)
            measurements = load_setup_measurements(connection, evaluation_id)
            original = load_car_configuration(connection, evaluation.original_configuration_id)
            configurations = tuple(
                load_car_configuration(connection, configuration_id)
                for configuration_id in sorted({
                    item.configuration_id for item in measurements
                })
            )
        comparison = compare_setups(
            measurements,
            evaluation=evaluation,
            original_configuration=original,
            configurations=configurations,
        )
    except (LookupError, ValueError, sqlite3.Error) as error:
        print(f"formula-e-agent: cannot compare setups: {error}", file=sys.stderr)
        return 2
    status = "provisional" if comparison.frontier else "insufficient_evidence"
    print(json.dumps({
        "status": status,
        "evaluation": asdict(evaluation),
        "comparison": asdict(comparison),
    }, indent=2, allow_nan=False))
    return 0 if comparison.frontier else 2


def _rank_races(
    configuration_id: str | None, policy_version_id: str | None, experiment_id: str | None,
) -> int:
    path = default_database_path()
    if not path.is_file():
        print(f"formula-e-agent: race database not found: {path}", file=sys.stderr)
        return 2
    try:
        with closing(open_database(path)) as connection:
            ranking = rank_recorded_races(
                connection, configuration_id=configuration_id,
                policy_version_id=policy_version_id, experiment_id=experiment_id,
            )
    except (ValueError, sqlite3.Error) as error:
        print(f"formula-e-agent: cannot rank races: {error}", file=sys.stderr)
        return 2
    print(json.dumps({
        "status": "available" if ranking.ranked else "no_clean_results",
        "filters": {
            "configuration_id": configuration_id, "policy_version_id": policy_version_id,
            "experiment_id": experiment_id,
        },
        "ranking": asdict(ranking),
        "warning": (
            "Matching target distances and experiment links do not establish "
            "that race conditions are comparable."
        ),
    }, indent=2, allow_nan=False))
    return 0 if ranking.ranked else 2


def _road_feature_evidence(race_id: str) -> int:
    path = default_database_path()
    if not path.is_file():
        print(f"formula-e-agent: race database not found: {path}", file=sys.stderr)
        return 2
    try:
        with closing(open_database(path)) as connection:
            connection.execute("BEGIN")
            race = connection.execute(
                """SELECT race_id, configuration_id, policy_version_id, status, end_reason,
                          game_verified, hits_taken, target_distance
                   FROM races WHERE race_id = ?""",
                (race_id,),
            ).fetchone()
            if race is None:
                raise LookupError(f"Race not found: {race_id}")
            observations = load_road_feature_observations(connection, race_id)
            output = json.dumps({
                "race": dict(race),
                "observations": [asdict(item) for item in observations],
                "warning": (
                    "These are recorded observations and caller-supplied effects, not proof of causation "
                    "or benefit. Missing observations or effects do not establish absence or zero. "
                    "Do not use this report to authorize driving."
                ),
            }, indent=2, allow_nan=False)
    except (LookupError, ValueError, sqlite3.Error) as error:
        print(f"formula-e-agent: cannot load road feature evidence: {error}", file=sys.stderr)
        return 2
    print(output)
    return 0


def _compare_layouts(first: str, second: str, tolerance_km: float) -> int:
    path = default_database_path()
    if not path.is_file():
        print(f"formula-e-agent: race database not found: {path}", file=sys.stderr)
        return 2
    try:
        with closing(open_database(path)) as connection:
            comparison = compare_recorded_layouts(connection, first, second, tolerance_km=tolerance_km)
        output = json.dumps({
            "first_race_id": first,
            "second_race_id": second,
            "tolerance_km": tolerance_km,
            "comparison": asdict(comparison),
            "warning": (
                "Matches do not establish repeatability or comparable conditions; unmatched records "
                "do not establish feature absence. Do not use this comparison for driving."
            ),
        }, indent=2, allow_nan=False)
    except (LookupError, ValueError, sqlite3.Error) as error:
        print(f"formula-e-agent: cannot compare layouts: {error}", file=sys.stderr)
        return 2
    print(output)
    return 0


def _plan_experiment(manifest_path: Path) -> int:
    path = default_database_path()
    if not path.is_file():
        print(f"formula-e-agent: experiment database not found: {path}", file=sys.stderr)
        return 2
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object)
        required = {"baseline_configuration_id", "options", "candidate", "candidate_previously_poor", "rationale"}
        if not isinstance(data, dict) or not required <= data.keys() or data.keys() - (
            required | {"policy_version_id", "retest_reason"}
        ):
            raise ValueError("Experiment manifest has missing or unrecognized fields.")
        dimensions = ("power_delivery", "aerodynamics", "tyres_and_chassis")
        options_data, candidate_data = data["options"], data["candidate"]
        options = _parse_setup_options(options_data)
        if (
            not isinstance(candidate_data, dict) or set(candidate_data) != set(dimensions)
            or any(not isinstance(candidate_data[field], str) for field in dimensions)
        ):
            raise ValueError("Candidate must provide all three setup dimensions.")
        poor = data["candidate_previously_poor"]
        reason = data.get("retest_reason")
        if type(poor) is not bool:
            raise ValueError("candidate_previously_poor must be explicitly true or false.")
        if poor and (not isinstance(reason, str) or not reason.strip()):
            raise ValueError("A previously poor candidate requires a retest reason.")
        if not poor and reason is not None:
            raise ValueError("A retest reason is only valid for a previously poor candidate.")
        baseline_id = data["baseline_configuration_id"]
        if not isinstance(baseline_id, str) or not baseline_id.strip():
            raise ValueError("Baseline configuration identifier must be nonempty.")
        candidate = SetupCombination(
            candidate_data["power_delivery"], candidate_data["aerodynamics"],
            candidate_data["tyres_and_chassis"],
        )
        with closing(open_database(path)) as connection:
            baseline = load_car_configuration(connection, baseline_id)
            original = SetupCombination(
                baseline.energy_settings.get("power_delivery"),
                baseline.component_settings.get("aerodynamics"),
                baseline.component_settings.get("tyres_and_chassis"),
            )
            selection = select_single_variable_experiments(
                options, original,
                poor_combinations=(candidate,) if poor else (),
                retest_reasons={candidate: reason} if poor else None,
            )
            proposal = next((item for item in selection.proposed if item.combination == candidate), None)
            if proposal is None:
                raise ValueError("Candidate must be an allowed single-variable change.")
            experiment_id = str(uuid4())
            record_experiment_proposal(
                connection, experiment_id=experiment_id, baseline_configuration_id=baseline_id,
                created_at=datetime.now(timezone.utc).isoformat(), proposal=proposal,
                rationale=data["rationale"], policy_version_id=data.get("policy_version_id"),
            )
            summary = load_experiment_summary(connection, experiment_id)
        output = json.dumps({
            "experiment": asdict(summary),
            "warning": (
                "Option availability and poor classification are caller-supplied, not verified from race evidence. "
                "This local plan does not verify the baseline was fitted, fit a setup or start a race."
            ),
        }, indent=2, allow_nan=False)
    except (OSError, UnicodeError, LookupError, ValueError, sqlite3.Error) as error:
        print(f"formula-e-agent: cannot plan experiment: {error}", file=sys.stderr)
        return 2
    print(output)
    return 0


def _experiment_summary(experiment_id: str) -> int:
    path = default_database_path()
    if not path.is_file():
        print(f"formula-e-agent: experiment database not found: {path}", file=sys.stderr)
        return 2
    try:
        with closing(open_database(path)) as connection:
            summary = load_experiment_summary(connection, experiment_id)
        output = json.dumps({
            "experiment": asdict(summary),
            "warning": "Recorded links and status do not prove a controlled comparison or that a setup was fitted.",
        }, indent=2, allow_nan=False)
    except (LookupError, ValueError, sqlite3.Error) as error:
        print(f"formula-e-agent: cannot load experiment: {error}", file=sys.stderr)
        return 2
    print(output)
    return 0


def _link_experiment_race(experiment_id: str, race_id: str) -> int:
    path = default_database_path()
    if not path.is_file():
        print(f"formula-e-agent: experiment database not found: {path}", file=sys.stderr)
        return 2
    try:
        with closing(open_database(path)) as connection:
            link_recorded_race_to_experiment(connection, experiment_id, race_id)
    except (LookupError, ValueError, sqlite3.Error) as error:
        print(f"formula-e-agent: cannot link experiment race: {error}", file=sys.stderr)
        return 2
    print(json.dumps({
        "experiment_id": experiment_id,
        "race_id": race_id,
        "warning": "A recorded link does not prove a controlled comparison or that a setup was fitted.",
    }, indent=2))
    return 0


def _create_experiment_candidate(experiment_id: str) -> int:
    path = default_database_path()
    if not path.is_file():
        print(f"formula-e-agent: experiment database not found: {path}", file=sys.stderr)
        return 2
    try:
        with closing(open_database(path)) as connection:
            candidate = create_experiment_candidate(
                connection, experiment_id,
                configuration_id=str(uuid4()), created_at=datetime.now(timezone.utc).isoformat(),
            )
        output = json.dumps({
            "experiment_id": experiment_id,
            "candidate": asdict(candidate),
            "warning": (
                "This is a local proposal only; it is not fitted, does not verify the baseline, "
                "and does not change the game or start a race."
            ),
        }, indent=2, allow_nan=False)
    except (LookupError, ValueError, sqlite3.Error) as error:
        print(f"formula-e-agent: cannot create experiment candidate: {error}", file=sys.stderr)
        return 2
    print(output)
    return 0


def _evaluate_policy(
    policy: str, configuration: str, attempts: Sequence[str] | None, *, save: bool = False
) -> int:
    path = default_database_path()
    if not path.is_file():
        print(f"formula-e-agent: race database not found: {path}", file=sys.stderr)
        return 2
    try:
        with closing(open_database(path)) as connection:
            if save:
                snapshot = record_policy_evaluation(
                    connection, policy, configuration, attempts,
                    snapshot_id=str(uuid4()), created_at=datetime.now(timezone.utc).isoformat(),
                )
                evaluated, _ = replay_policy_snapshot(snapshot)
            else:
                snapshot = None
                evaluated = evaluate_policy_attempts(connection, policy, configuration, attempts)
            evaluation = asdict(evaluated)
    except (LookupError, ValueError, sqlite3.Error) as error:
        print(f"formula-e-agent: cannot evaluate policy: {error}", file=sys.stderr)
        return 2
    output = {
        "status": "available" if evaluation["clean_run_rate"] is not None else "unknown_rate",
        "selection": "all_recorded" if attempts is None else "explicit",
        "evaluation": evaluation,
        "sample_targets": asdict(clean_run_sample_targets(evaluated)),
        "warning": (
            "Evaluation covers the recorded attempts selected at this point in time; missing records, "
            "comparable conditions and representative sampling are not established. Sample target checks "
            "do not verify SC-004 or SC-005."
        ),
    }
    if snapshot is not None:
        output["snapshot_id"] = snapshot.snapshot_id
    print(json.dumps(output, indent=2, allow_nan=False))
    return 0 if evaluation["clean_run_rate"] is not None else 2


def _compare_policy_snapshots(baseline: str, candidate: str) -> int:
    path = default_database_path()
    if not path.is_file():
        print(f"formula-e-agent: race database not found: {path}", file=sys.stderr)
        return 2
    try:
        with closing(open_database(path)) as connection:
            comparison = compare_policy_snapshots(connection, baseline, candidate)
        output = json.dumps({
            "comparison": asdict(comparison),
            "warning": (
                "Snapshots use selected attempts that may overlap or be unrepresentative. Matching configuration "
                "IDs, targets and methods do not establish comparable conditions, a fitted setup or learning. "
                "Policy metadata reflects the current record, not necessarily its state at evaluation time."
            ),
        }, indent=2, allow_nan=False)
    except (LookupError, ValueError, sqlite3.Error) as error:
        print(f"formula-e-agent: cannot compare policy snapshots: {error}", file=sys.stderr)
        return 2
    print(output)
    return 0


def _compare_sample_improvement(baseline: str, candidate: str) -> int:
    path = default_database_path()
    if not path.is_file():
        print(f"formula-e-agent: race database not found: {path}", file=sys.stderr)
        return 2
    try:
        with closing(open_database(path)) as connection:
            comparison = compare_sample_improvement(connection, baseline, candidate)
        output = json.dumps({
            "comparison": asdict(comparison),
            "warning": (
                "This is arithmetic on selected recorded samples, not proof of SC-006. Samples may overlap, "
                "be incomplete or unrepresentative, and recorded configurations do not prove fitted setups "
                "or comparable conditions."
            ),
        }, indent=2, allow_nan=False)
    except (LookupError, ValueError, sqlite3.Error) as error:
        print(f"formula-e-agent: cannot compare sample improvement: {error}", file=sys.stderr)
        return 2
    print(output)
    return 0


def _policy_progress(policy: str, configuration: str) -> int:
    path = default_database_path()
    if not path.is_file():
        print(f"formula-e-agent: race database not found: {path}", file=sys.stderr)
        return 2
    try:
        with closing(open_database(path)) as connection:
            progress = load_policy_progress(connection, policy, configuration)
        output = json.dumps({
            "progress": asdict(progress),
            "warning": (
                "Snapshots use selected attempts that may overlap or be unrepresentative. "
                "Route targets can differ; matching configuration IDs do not prove comparable conditions "
                "or learning. Policy metadata reflects current records, not evaluation-time values."
            ),
        }, indent=2, allow_nan=False)
    except (LookupError, ValueError, sqlite3.Error) as error:
        print(f"formula-e-agent: cannot load policy progress: {error}", file=sys.stderr)
        return 2
    print(output)
    return 0


def _policy_history(policy: str) -> int:
    path = default_database_path()
    if not path.is_file():
        print(f"formula-e-agent: race database not found: {path}", file=sys.stderr)
        return 2
    try:
        with closing(open_database(path)) as connection:
            ancestry = load_policy_ancestry(connection, policy)
            snapshots = load_policy_evaluation_snapshots(connection, policy)
    except (LookupError, ValueError, sqlite3.Error) as error:
        print(f"formula-e-agent: cannot load policy history: {error}", file=sys.stderr)
        return 2
    print(json.dumps({
        "policy_version_id": policy,
        "ancestry": [asdict(version) for version in ancestry],
        "snapshots": [asdict(snapshot) for snapshot in snapshots],
        "warning": (
            "Snapshots reflect selected attempts at evaluation time and do not establish "
            "comparable conditions, representative samples or learning."
        ),
    }, indent=2, allow_nan=False))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="formula-e-agent")
    parser.add_argument("--version", action="version", version="formula-e-agent 0.1.0")
    commands = parser.add_subparsers(dest="command", required=True)
    catalogue_parser = commands.add_parser(
        "catalogue",
        help="read visible game text and save the filtered catalogue locally",
    )
    catalogue_parser.add_argument(
        "--append",
        metavar="CATALOGUE_ID",
        help="combine this screen with an existing catalogue",
    )
    frame_parser = commands.add_parser(
        "inspect-frame",
        help="inspect an offline track image without game control",
    )
    frame_parser.add_argument("image", type=Path, help="path to a track-crop image")
    frame_parser.add_argument(
        "--lane-edges",
        type=int,
        nargs=4,
        required=True,
        metavar=("TOP", "DIVIDER1", "DIVIDER2", "BOTTOM"),
        help="four calibrated lane boundaries in image pixels",
    )
    benchmark_parser = commands.add_parser(
        "benchmark-frame", help="time the experimental detector pipeline on one offline image"
    )
    benchmark_parser.add_argument("image", type=Path, help="path to a track-crop image")
    benchmark_parser.add_argument(
        "--lane-edges", type=int, nargs=4, required=True,
        metavar=("TOP", "DIVIDER1", "DIVIDER2", "BOTTOM"),
        help="four calibrated lane boundaries in image pixels",
    )
    benchmark_parser.add_argument(
        "--iterations", type=int, required=True, help="measured repetitions, from 1 to 1000"
    )
    player_parser = commands.add_parser(
        "inspect-player", help="find template appearance matches in an offline track crop"
    )
    player_parser.add_argument("image", type=Path, help="path to a track-crop image")
    player_parser.add_argument("template", type=Path, help="path to a same-scale player appearance crop")
    player_parser.add_argument(
        "--threshold", type=float, required=True,
        help="minimum normalized correlation, greater than 0 and at most 1",
    )
    player_parser.add_argument(
        "--lane-edges", type=int, nargs=4,
        metavar=("TOP", "DIVIDER1", "DIVIDER2", "BOTTOM"),
        help="optional calibrated lane boundaries in image pixels",
    )
    perception_parser = commands.add_parser(
        "evaluate-perception", help="score supplied annotated moments offline"
    )
    perception_parser.add_argument("sample", type=Path, help="path to annotated moments JSON")
    detector_parser = commands.add_parser(
        "measure-detector", help="measure one experimental detector on annotated offline track crops"
    )
    detector_parser.add_argument("sample", type=Path, help="path to detector annotations JSON")
    detector_parser.add_argument(
        "--overlap", type=float, required=True,
        help="minimum horizontal intersection-over-union, greater than 0 and at most 1",
    )
    player_measure_parser = commands.add_parser(
        "measure-player", help="measure player appearance candidates on annotated offline track crops"
    )
    player_measure_parser.add_argument("sample", type=Path, help="path to player annotations JSON")
    player_measure_parser.add_argument(
        "--threshold", type=float, required=True, help="minimum normalized appearance correlation"
    )
    player_measure_parser.add_argument(
        "--overlap", type=float, required=True, help="minimum two-dimensional intersection-over-union"
    )
    coverage_parser = commands.add_parser(
        "setup-coverage", help="report recorded setup combinations against supplied options offline"
    )
    coverage_parser.add_argument("evaluation_id", help="saved setup evaluation identifier")
    coverage_parser.add_argument("options", type=Path, help="local JSON file of caller-supplied options")
    comparison_parser = commands.add_parser(
        "compare-setups",
        help="compare saved controlled measurements offline",
    )
    comparison_parser.add_argument("evaluation_id", help="saved setup evaluation identifier")
    plan_parser = commands.add_parser(
        "plan-experiment", help="record an explicitly specified setup experiment offline"
    )
    plan_parser.add_argument("manifest", type=Path, help="local JSON proposal and caller-supplied evidence")
    experiment_parser = commands.add_parser(
        "experiment-summary", help="show a saved experiment and its linked race identifiers offline"
    )
    experiment_parser.add_argument("experiment_id", help="saved experiment identifier")
    candidate_parser = commands.add_parser(
        "create-experiment-candidate", help="record a planned candidate configuration offline"
    )
    candidate_parser.add_argument("experiment_id", help="saved experiment identifier")
    link_parser = commands.add_parser(
        "link-experiment-race", help="link an existing race to a planned experiment offline"
    )
    link_parser.add_argument("experiment_id", help="saved experiment identifier")
    link_parser.add_argument("race_id", help="saved race identifier")
    ranking_parser = commands.add_parser(
        "rank-races", help="rank stored clean verified races offline"
    )
    ranking_parser.add_argument("--configuration", help="restrict to a configuration identifier")
    ranking_parser.add_argument("--policy", help="restrict to a policy version identifier")
    ranking_parser.add_argument("--experiment", help="restrict to an experiment identifier")
    feature_parser = commands.add_parser(
        "road-feature-evidence", help="show recorded road-feature observations and effects offline"
    )
    feature_parser.add_argument("race_id", help="saved race identifier")
    layout_parser = commands.add_parser(
        "compare-layouts", help="compare two races' recorded road features offline"
    )
    layout_parser.add_argument("first", help="first race identifier")
    layout_parser.add_argument("second", help="second race identifier")
    layout_parser.add_argument(
        "--tolerance-km", type=float, required=True, help="maximum route-distance difference in game-km"
    )
    policy_parser = commands.add_parser(
        "evaluate-policy", help="evaluate selected or all recorded attempts offline"
    )
    policy_parser.add_argument("policy", help="policy version identifier")
    policy_parser.add_argument("configuration", help="configuration identifier")
    policy_parser.add_argument("attempts", nargs="*", help="selected race identifiers")
    policy_parser.add_argument(
        "--all-attempts", action="store_true", help="include all recorded attempts for this policy and configuration"
    )
    policy_parser.add_argument(
        "--save", action="store_true", help="save a point-in-time evaluation and its evidence"
    )
    history_parser = commands.add_parser(
        "policy-history", help="show saved policy evaluations and their evidence offline"
    )
    history_parser.add_argument("policy", help="policy version identifier")
    progress_parser = commands.add_parser(
        "policy-progress", help="show time-ordered saved evaluations across policy ancestry offline"
    )
    progress_parser.add_argument("policy", help="policy version identifier")
    progress_parser.add_argument("configuration", help="configuration identifier")
    policy_comparison_parser = commands.add_parser(
        "compare-policy-snapshots", help="compare two explicitly selected saved evaluations offline"
    )
    policy_comparison_parser.add_argument("baseline", help="baseline snapshot identifier")
    policy_comparison_parser.add_argument("candidate", help="candidate snapshot identifier")
    improvement_parser = commands.add_parser(
        "compare-sample-improvement", help="compare two saved samples against the 10%% arithmetic threshold"
    )
    improvement_parser.add_argument("baseline", help="baseline snapshot identifier")
    improvement_parser.add_argument("candidate", help="candidate snapshot identifier")
    window_parser = commands.add_parser(
        "check-window",
        help="pin the foreground game window and check it stays the same; sends no input",
    )
    window_parser.add_argument(
        "--title-contains", required=True, help="text the game window's title must contain"
    )
    window_parser.add_argument("--samples", type=int, default=20)
    window_parser.add_argument("--interval-ms", type=int, default=100)
    window_parser.add_argument(
        "--start-delay-seconds", type=float, default=5,
        help="time to bring the game window to the foreground before it is pinned",
    )
    latency_parser = commands.add_parser(
        "check-capture-latency",
        help="time the screencast with a temporary page marker; needs --allow-page-overlay",
    )
    latency_parser.add_argument(
        "--allow-page-overlay", action="store_true",
        help="approve covering the game page with a pointer-transparent marker for a few seconds",
    )
    latency_parser.add_argument("--rounds", type=int, default=40)
    latency_parser.add_argument("--timeout-ms", type=int, default=250)
    running_parser = commands.add_parser(
        "check-running-state",
        help="watch the visible HUD while you run or stop the game yourself; sends no input",
    )
    running_parser.add_argument("--duration-seconds", type=float, default=15)
    running_parser.add_argument("--interval-ms", type=int, default=50)
    running_parser.add_argument("--stall-ms", type=int, default=500)
    running_parser.add_argument(
        "--expect", choices=("running", "not_running"),
        help="what the game is doing while samples are taken",
    )
    running_parser.add_argument(
        "--output", type=Path, help="record the samples to a new file for offline replay"
    )
    replay_parser = commands.add_parser(
        "replay-running-state", help="re-judge a recorded running-state timeline offline"
    )
    replay_parser.add_argument("recording", type=Path, help="file written by check-running-state")
    replay_parser.add_argument("--stall-ms", type=int, default=500)
    replay_parser.add_argument("--expect", choices=("running", "not_running"))
    arguments = parser.parse_args(argv)

    try:
        if arguments.command == "catalogue":
            return _catalogue(arguments.append)
        if arguments.command == "inspect-frame":
            edges = arguments.lane_edges
            return _inspect_frame(arguments.image, (edges[0], edges[1], edges[2], edges[3]))
        if arguments.command == "benchmark-frame":
            edges = arguments.lane_edges
            return _benchmark_frame(
                arguments.image, (edges[0], edges[1], edges[2], edges[3]), arguments.iterations
            )
        if arguments.command == "inspect-player":
            edges = arguments.lane_edges
            return _inspect_player(
                arguments.image, arguments.template, arguments.threshold,
                (edges[0], edges[1], edges[2], edges[3]) if edges is not None else None,
            )
        if arguments.command == "evaluate-perception":
            return _evaluate_perception(arguments.sample)
        if arguments.command == "measure-detector":
            return _measure_detector(arguments.sample, arguments.overlap)
        if arguments.command == "measure-player":
            return _measure_player(arguments.sample, arguments.threshold, arguments.overlap)
        if arguments.command == "compare-setups":
            return _compare_setups(arguments.evaluation_id)
        if arguments.command == "setup-coverage":
            return _setup_coverage(arguments.evaluation_id, arguments.options)
        if arguments.command == "plan-experiment":
            return _plan_experiment(arguments.manifest)
        if arguments.command == "experiment-summary":
            return _experiment_summary(arguments.experiment_id)
        if arguments.command == "create-experiment-candidate":
            return _create_experiment_candidate(arguments.experiment_id)
        if arguments.command == "link-experiment-race":
            return _link_experiment_race(arguments.experiment_id, arguments.race_id)
        if arguments.command == "rank-races":
            return _rank_races(arguments.configuration, arguments.policy, arguments.experiment)
        if arguments.command == "road-feature-evidence":
            return _road_feature_evidence(arguments.race_id)
        if arguments.command == "compare-layouts":
            return _compare_layouts(arguments.first, arguments.second, arguments.tolerance_km)
        if arguments.command == "evaluate-policy":
            if bool(arguments.attempts) == arguments.all_attempts:
                print("formula-e-agent: choose either attempt identifiers or --all-attempts.", file=sys.stderr)
                return 2
            return _evaluate_policy(
                arguments.policy, arguments.configuration,
                None if arguments.all_attempts else arguments.attempts, save=arguments.save
            )
        if arguments.command == "policy-history":
            return _policy_history(arguments.policy)
        if arguments.command == "policy-progress":
            return _policy_progress(arguments.policy, arguments.configuration)
        if arguments.command == "compare-policy-snapshots":
            return _compare_policy_snapshots(arguments.baseline, arguments.candidate)
        if arguments.command == "compare-sample-improvement":
            return _compare_sample_improvement(arguments.baseline, arguments.candidate)
        if arguments.command == "check-window":
            return live_session.check_window(
                arguments.title_contains, arguments.samples, arguments.interval_ms,
                arguments.start_delay_seconds,
            )
        if arguments.command == "check-capture-latency":
            return live_session.check_capture_latency(
                arguments.allow_page_overlay, arguments.rounds, arguments.timeout_ms
            )
        if arguments.command == "check-running-state":
            return live_session.check_running_state(
                arguments.duration_seconds, arguments.interval_ms, arguments.stall_ms,
                arguments.expect, arguments.output,
            )
        if arguments.command == "replay-running-state":
            return live_session.replay_running_state(
                arguments.recording, arguments.stall_ms, arguments.expect
            )
    except GameAccessError as error:
        print(f"formula-e-agent: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
