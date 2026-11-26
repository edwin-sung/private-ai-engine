import argparse
import json
import os
import sys
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

from formula_e_agent.browser.session import GameAccessError, attach_to_game
from formula_e_agent.perception.game_state import (
    combine_catalogues,
    observe_visible_page,
    unobserved_setup_categories,
)
from formula_e_agent.perception.recognizer import (
    find_possible_barriers,
    find_possible_cones,
    find_possible_surge_strips,
)
from formula_e_agent.persistence.database import open_database
from formula_e_agent.persistence.repository import load_game_catalogue, save_game_catalogue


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
            "player", "lane geometry", "other cars", "tyre stacks",
            "complete barrier recognition",
            "slipstream trails", "lane hints",
        ],
        "warning": (
            "Experimental observations only: candidates may be missed or incorrect; "
            "bounds may be partial, and an empty list does not mean the road is clear. "
            "Do not use for driving."
        ),
    }, indent=2))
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
    arguments = parser.parse_args(argv)

    try:
        if arguments.command == "catalogue":
            return _catalogue(arguments.append)
        if arguments.command == "inspect-frame":
            edges = arguments.lane_edges
            return _inspect_frame(arguments.image, (edges[0], edges[1], edges[2], edges[3]))
    except GameAccessError as error:
        print(f"formula-e-agent: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
