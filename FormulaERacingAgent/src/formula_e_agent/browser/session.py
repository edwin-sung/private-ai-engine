from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator
from urllib.parse import urlparse

from playwright.sync_api import Browser, BrowserType, Error as PlaywrightError, Page


CDP_URL = "http://127.0.0.1:9222"
GAME_HOST = "game.agenticengineering.aveva.com"
_AUTH_HOSTS = {
    "login.microsoftonline.com",
    "login.microsoft.com",
    "login.live.com",
    "login.windows.net",
}
_GAME_MARKERS = (
    "formula e",
    "start your run",
    "quick start guide",
    "garage",
    "run telemetry",
    "milan to cambridge",
)
_AUTH_MARKERS = (
    "sign in",
    "sign in to your account",
    "sign in to continue",
    "password",
    "enter your password",
    "verify your identity",
    "multi-factor authentication",
)


class GameAccessError(RuntimeError):
    pass


class AuthenticationRequiredError(GameAccessError):
    pass


def _is_local_cdp_url(cdp_url: str) -> bool:
    parsed = urlparse(cdp_url)
    return (
        parsed.scheme == "http"
        and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
        and parsed.port is not None
    )


def _is_authentication_page(host: str | None, title: str, text: str) -> bool:
    normalized = f"{title}\n{text}".casefold()
    auth_host = host in _AUTH_HOSTS or (
        host is not None
        and any(part in host for part in ("login.", "auth.", "identity."))
    )
    return auth_host or any(marker in normalized for marker in _AUTH_MARKERS)


def _is_game_interface(title: str, text: str) -> bool:
    normalized = f"{title}\n{text}".casefold()
    return any(marker in normalized for marker in _GAME_MARKERS)


@contextmanager
def attach_to_game(
    browser_type: BrowserType,
    cdp_url: str = CDP_URL,
) -> Iterator[Page]:
    if not _is_local_cdp_url(cdp_url):
        raise GameAccessError("The browser debugging endpoint must be local.")

    try:
        browser: Browser = browser_type.connect_over_cdp(cdp_url)
    except PlaywrightError as error:
        raise GameAccessError(
            "Could not attach to the dedicated local Edge session. "
            "Start Edge with the documented debugging port and complete sign-in manually."
        ) from error

    try:
        auth_required = False
        game_tab_found = False
        for context in browser.contexts:
            for page in context.pages:
                host = urlparse(page.url).hostname
                if host in _AUTH_HOSTS or (
                    host is not None
                    and any(part in host for part in ("login.", "auth.", "identity."))
                ):
                    auth_required = True
                    continue
                if host != GAME_HOST:
                    continue

                game_tab_found = True
                title = page.title()
                visible_text = page.locator("body").inner_text(timeout=5_000)
                if _is_authentication_page(host, title, visible_text):
                    raise AuthenticationRequiredError(
                        "The game requires sign-in. Complete AVEVA sign-in and MFA "
                        "yourself in the dedicated Edge window, then retry."
                    )
                if _is_game_interface(title, visible_text):
                    yield page
                    return

        if auth_required:
            raise AuthenticationRequiredError(
                "The dedicated Edge session is at sign-in. Complete AVEVA sign-in "
                "and MFA yourself, then open the game and retry."
            )
        if game_tab_found:
            raise GameAccessError(
                "The game tab is open, but its visible interface was not recognised. "
                "Check the page and retry."
            )
        raise GameAccessError(
            "No game tab was found in the dedicated Edge session. Open the game "
            "there, complete sign-in yourself if requested, and retry."
        )
    finally:
        browser.close()
