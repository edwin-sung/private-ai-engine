"""Real-browser check of the live-check pipeline against a page this test owns, never the game."""
import pytest
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

from formula_e_agent.browser.live_checks import measure_page_capture_latency

_PAGE = "<body style='margin:0;background:#101010'><p style='color:#fff'>harness page</p></body>"


@pytest.fixture
def local_page():
    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(channel="msedge", headless=True)
        except PlaywrightError as error:
            pytest.skip(f"Edge cannot be launched here: {error}")
        try:
            page = browser.new_page(viewport={"width": 640, "height": 360})
            page.set_content(_PAGE)
            yield page
        finally:
            browser.close()


def test_latency_pipeline_collects_samples_from_a_real_screencast(local_page):
    measurement, calibration = measure_page_capture_latency(local_page, rounds=12, timeout_ms=1000)

    assert measurement.timeouts == 0
    assert len(measurement.samples_ms) == 12
    assert calibration.scope.endswith("|640x360")
    assert local_page.evaluate("document.getElementById('formula-e-agent-latency-marker')") is None
