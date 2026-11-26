import pytest

from formula_e_agent.browser.session import (
    AuthenticationRequiredError,
    GameAccessError,
    attach_to_game,
)


class FakeLocator:
    def __init__(self, text):
        self.text = text

    def inner_text(self, timeout=None):
        return self.text


class FakePage:
    def __init__(self, url, text, title="Formula E"):
        self.url = url
        self.text = text
        self.page_title = title
        self.reads = []

    def title(self):
        self.reads.append("title")
        return self.page_title

    def locator(self, selector):
        self.reads.append(selector)
        return FakeLocator(self.text)


class FakeContext:
    def __init__(self, pages):
        self.pages = pages


class FakeBrowser:
    def __init__(self, pages):
        self.contexts = [FakeContext(pages)]
        self.disconnected = False

    def close(self):
        self.disconnected = True


class FakeBrowserType:
    def __init__(self, browser):
        self.browser = browser
        self.connected_to = None

    def connect_over_cdp(self, url):
        self.connected_to = url
        return self.browser


def test_attach_uses_local_edge_and_reads_game_without_sending_input():
    page = FakePage(
        "https://game.agenticengineering.aveva.com/",
        "Formula E\nStart your run\nGarage",
    )
    browser = FakeBrowser([page])
    browser_type = FakeBrowserType(browser)

    with attach_to_game(browser_type) as attached_page:
        assert attached_page is page
        assert page.reads == ["title", "body"]

    assert browser_type.connected_to == "http://127.0.0.1:9222"
    assert browser.disconnected


def test_attach_reports_sign_in_and_never_automates_authentication():
    page = FakePage(
        "https://login.microsoftonline.com/",
        "Sign in to your account",
        title="Sign in",
    )
    browser_type = FakeBrowserType(FakeBrowser([page]))

    with pytest.raises(AuthenticationRequiredError):
        with attach_to_game(browser_type):
            pytest.fail("Authentication must stop the workflow")
    assert browser_type.browser.disconnected


def test_attach_detects_authentication_screen_on_game_host():
    page = FakePage(
        "https://game.agenticengineering.aveva.com/",
        "Sign in to continue",
        title="Sign in",
    )
    browser_type = FakeBrowserType(FakeBrowser([page]))

    with pytest.raises(AuthenticationRequiredError):
        with attach_to_game(browser_type):
            pytest.fail("A visible sign-in screen must stop the workflow")


def test_attach_fails_explicitly_when_game_tab_is_missing():
    page = FakePage("https://example.com/", "Example page", title="Example")
    browser_type = FakeBrowserType(FakeBrowser([page]))

    with pytest.raises(GameAccessError):
        with attach_to_game(browser_type):
            pytest.fail("A non-game tab must not be used")


def test_attach_rejects_non_local_debugging_endpoint():
    browser_type = FakeBrowserType(FakeBrowser([]))

    with pytest.raises(GameAccessError, match="must be local"):
        with attach_to_game(browser_type, "https://example.com:9222"):
            pytest.fail("Remote debugging endpoints must be rejected")
    assert browser_type.connected_to is None
