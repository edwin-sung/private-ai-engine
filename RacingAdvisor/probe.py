"""Read the visible game state and save processed frames without starting a race."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import config
from browser_env import BrowserRacingEnv
from strategy import lane_debug_image
from vision_utils import save_frame_preview


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headed", action="store_true", help="Show the browser window.")
    parser.add_argument(
        "--frame-out",
        type=Path,
        default=config.LOG_DIR / "probe-frame.png",
        help="Where to save an enlarged preview of the processed frame.",
    )
    parser.add_argument(
        "--lanes-out",
        type=Path,
        default=config.LOG_DIR / "probe-lanes.png",
        help="Where to save the colour-coded lane classification (obstacle red, strip green, trail cyan).",
    )
    args = parser.parse_args()

    env = BrowserRacingEnv(headless=not args.headed)
    try:
        env.open()
        state, frame = env.observe()
        save_frame_preview(frame, args.frame_out)
        print(json.dumps(asdict(state), indent=2))
        print(f"Frame source: {env.last_frame_source}; shape: {frame.shape}; preview: {args.frame_out}")

        view = env.last_lane_view
        print(f"Lane view: player lane={view.player_lane}, dividers={view.dividers}, detected={view.geometry_ok}")
        for index, lane in enumerate(view.lanes):
            print(
                f"  lane {index}: obstacle zones={[round(v, 2) for v in lane.obstacle]} "
                f"strip zones={[round(v, 2) for v in lane.strip]} trail={lane.trail:.2f}"
            )
        if env.last_lane_capture is not None:
            rgba, canvas_height = env.last_lane_capture
            save_frame_preview(lane_debug_image(rgba, view, canvas_height), args.lanes_out)
            print(f"Lane classification preview: {args.lanes_out}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
