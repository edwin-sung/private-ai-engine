"""Open the game in a dedicated, persistent Chrome profile for manual sign-in."""

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

from config import BROWSER_CHANNEL, GAME_URL, PROFILE_DIR


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Open the game in a persistent browser profile for manual sign-in."
    )
    parser.add_argument("--url", default=GAME_URL, help="Game URL to open.")
    parser.add_argument(
        "--channel",
        choices=("chrome", "msedge"),
        default=BROWSER_CHANNEL,
        help="Installed browser channel to use.",
    )
    parser.add_argument(
        "--profile-dir",
        type=Path,
        default=PROFILE_DIR,
        help="Local directory for this dedicated browser profile.",
    )
    args = parser.parse_args()
    args.profile_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as playwright:
        context = playwright.chromium.launch_persistent_context(
            user_data_dir=str(args.profile_dir),
            channel=args.channel,
            headless=False,
        )
        page = context.pages[0] if context.pages else context.new_page()
        page.goto(args.url, wait_until="domcontentloaded")
        print("Complete sign-in yourself in the browser window.")
        print("When the game is available, close the browser window to save the profile.")
        context.wait_for_event("close", timeout=0)


if __name__ == "__main__":
    main()
