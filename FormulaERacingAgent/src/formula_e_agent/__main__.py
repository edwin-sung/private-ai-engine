import argparse
import json
import os
import sqlite3
import sys
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence
from uuid import uuid4

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

from formula_e_agent.browser.session import GameAccessError, attach_to_game
from formula_e_agent.experiments.runner import (
    evaluate_policy_attempts,
    link_recorded_race_to_experiment,
    rank_recorded_races,
    record_policy_evaluation,
)
from formula_e_agent.experiments.setup_recommender import compare_setups
from formula_e_agent.perception.game_state import (
    combine_catalogues,
    observe_visible_page,
    unobserved_guide_mechanics,
    unobserved_setup_categories,
)
from formula_e_agent.perception.recognizer import (
    find_possible_barriers,
    find_possible_cones,
    find_possible_surge_strips,
    find_possible_tyres,
)
from formula_e_agent.perception.validation import evaluate_moment_accuracy, parse_annotated_moments
from formula_e_agent.persistence.database import open_database
from formula_e_agent.persistence.repository import (
    load_car_configuration,
    load_experiment_summary,
    load_game_catalogue,
    load_policy_ancestry,
    load_policy_evaluation_snapshots,
    load_setup_evaluation,
    load_setup_measurements,
    save_game_catalogue,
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


def _inspect_frame(path: Path, lane_edges: tuple[int, int, int, int]) -> int:
    try:
        encoded = path.read_bytes()
    except OSError as error:
        print(f"formula-e-agent: cannot read frame: {error}", file=sys.stderr)
        return 2
    if not encoded:
        print("formula-e-agent: frame image is empty.", file=sys.stderr)
        return 2
    try:
        image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as error:
        print(f"formula-e-agent: cannot decode frame: {error}", file=sys.stderr)
        return 2
    if image is None:
        print("formula-e-agent: frame image could not be decoded.", file=sys.stderr)
        return 2
    try:
        candidates = (
            *find_possible_cones(image, lane_edges=lane_edges),
            *find_possible_surge_strips(image, lane_edges=lane_edges),
            *find_possible_barriers(image, lane_edges=lane_edges),
            *find_possible_tyres(image, lane_edges=lane_edges),
        )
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


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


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


def _evaluate_policy(
    policy: str, configuration: str, attempts: Sequence[str], *, save: bool = False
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
                evaluation = snapshot.evaluation
            else:
                snapshot = None
                evaluation = asdict(evaluate_policy_attempts(
                    connection, policy, configuration, attempts
                ))
    except (LookupError, ValueError, sqlite3.Error) as error:
        print(f"formula-e-agent: cannot evaluate policy: {error}", file=sys.stderr)
        return 2
    output = {
        "status": "available" if evaluation["clean_run_rate"] is not None else "unknown_rate",
        "evaluation": evaluation,
        "warning": "Evaluation covers only the explicitly selected attempts and does not prove comparable conditions.",
    }
    if snapshot is not None:
        output["snapshot_id"] = snapshot.snapshot_id
    print(json.dumps(output, indent=2, allow_nan=False))
    return 0 if evaluation["clean_run_rate"] is not None else 2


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
    perception_parser = commands.add_parser(
        "evaluate-perception", help="score supplied annotated moments offline"
    )
    perception_parser.add_argument("sample", type=Path, help="path to annotated moments JSON")
    comparison_parser = commands.add_parser(
        "compare-setups",
        help="compare saved controlled measurements offline",
    )
    comparison_parser.add_argument("evaluation_id", help="saved setup evaluation identifier")
    experiment_parser = commands.add_parser(
        "experiment-summary", help="show a saved experiment and its linked race identifiers offline"
    )
    experiment_parser.add_argument("experiment_id", help="saved experiment identifier")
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
    layout_parser = commands.add_parser(
        "compare-layouts", help="compare two races' recorded road features offline"
    )
    layout_parser.add_argument("first", help="first race identifier")
    layout_parser.add_argument("second", help="second race identifier")
    layout_parser.add_argument(
        "--tolerance-km", type=float, required=True, help="maximum route-distance difference in game-km"
    )
    policy_parser = commands.add_parser(
        "evaluate-policy", help="evaluate an explicit set of recorded attempts offline"
    )
    policy_parser.add_argument("policy", help="policy version identifier")
    policy_parser.add_argument("configuration", help="configuration identifier")
    policy_parser.add_argument("attempts", nargs="+", help="selected race identifiers")
    policy_parser.add_argument(
        "--save", action="store_true", help="save a point-in-time evaluation and its evidence"
    )
    history_parser = commands.add_parser(
        "policy-history", help="show saved policy evaluations and their evidence offline"
    )
    history_parser.add_argument("policy", help="policy version identifier")
    arguments = parser.parse_args(argv)

    try:
        if arguments.command == "catalogue":
            return _catalogue(arguments.append)
        if arguments.command == "inspect-frame":
            edges = arguments.lane_edges
            return _inspect_frame(arguments.image, (edges[0], edges[1], edges[2], edges[3]))
        if arguments.command == "evaluate-perception":
            return _evaluate_perception(arguments.sample)
        if arguments.command == "compare-setups":
            return _compare_setups(arguments.evaluation_id)
        if arguments.command == "experiment-summary":
            return _experiment_summary(arguments.experiment_id)
        if arguments.command == "link-experiment-race":
            return _link_experiment_race(arguments.experiment_id, arguments.race_id)
        if arguments.command == "rank-races":
            return _rank_races(arguments.configuration, arguments.policy, arguments.experiment)
        if arguments.command == "compare-layouts":
            return _compare_layouts(arguments.first, arguments.second, arguments.tolerance_km)
        if arguments.command == "evaluate-policy":
            return _evaluate_policy(
                arguments.policy, arguments.configuration, arguments.attempts, save=arguments.save
            )
        if arguments.command == "policy-history":
            return _policy_history(arguments.policy)
    except GameAccessError as error:
        print(f"formula-e-agent: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
