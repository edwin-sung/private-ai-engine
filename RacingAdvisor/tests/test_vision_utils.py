import base64
import io
import unittest

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

import config
from vision_utils import (
    OBSERVE_SCRIPT,
    TextLine,
    decode_frame,
    decode_lane_capture,
    frame_from_image,
    hud_features,
    observe_args,
    parse_hud,
    warning_text_lines,
)


class BrowserFocusTests(unittest.TestCase):
    def test_observation_moves_space_off_restart_button_without_intercepting_game_keys(self):
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=config.BROWSER_CHANNEL, headless=True)
            try:
                page = browser.new_page()
                page.set_content(
                    '<div id="fc-stage"></div>'
                    '<button id="restart" onclick="window.starts++">Restart</button>'
                    "<script>window.starts=0; window.jumps=0;"
                    "window.addEventListener('keydown', e => {if(e.code==='Space') window.jumps++})</script>"
                )
                page.locator("#restart").focus()

                page.evaluate(OBSERVE_SCRIPT, observe_args(True))
                page.keyboard.press("Space")

                self.assertEqual(page.evaluate("document.activeElement.id"), "fc-stage")
                self.assertEqual(page.evaluate("window.starts"), 0)
                self.assertEqual(page.evaluate("window.jumps"), 1)
            finally:
                browser.close()

RUNNING_HUD = {
    "charge": "62",
    "chargeFill": "61.7%",
    "stats": {"Velocity": "312 km/h", "Run time": "48.25 s"},
    "spareHits": "2 SPARE HITS",
    "chain": "CHAIN ×3",
    "drafting": True,
    "downhill": False,
    "distance": "1,234.5 km",
    "routeTotal": "of 1,480 km",
    "resultVisible": False,
}


class ParseHudTests(unittest.TestCase):
    def test_parses_running_hud(self):
        state = parse_hud(RUNNING_HUD)

        self.assertEqual(state.charge_pct, 62.0)
        self.assertEqual(state.charge_fine_pct, 61.7)
        self.assertEqual(state.velocity_kmh, 312.0)
        self.assertEqual(state.run_time_s, 48.25)
        self.assertEqual(state.distance_km, 1234.5)
        self.assertEqual(state.route_km, 1480.0)
        self.assertEqual(state.spare_hits, 2)
        self.assertEqual(state.chain, 3)
        self.assertTrue(state.drafting)

    def test_parses_idle_and_last_hit_states(self):
        state = parse_hud({"spareHits": "NEXT HIT ENDS IT", "chain": "BUILD A CHAIN", "distance": "0 km"})

        self.assertEqual(state.spare_hits, 0)
        self.assertEqual(state.chain, 0)
        self.assertEqual(state.distance_km, 0.0)
        self.assertIsNone(state.charge_pct)
        self.assertIsNone(state.charge_fine_pct)

    def test_hud_features_are_normalized(self):
        features = hud_features(parse_hud(RUNNING_HUD))

        self.assertEqual(features.dtype, np.float32)
        self.assertTrue(np.all((features >= 0.0) & (features <= 1.0)))
        self.assertAlmostEqual(float(features[0]), 0.62, places=5)
        self.assertAlmostEqual(float(features[6]), 1234.5 / 1480.0, places=5)


class LaneCaptureTests(unittest.TestCase):
    def test_decodes_rgba_and_divider_rows(self):
        pixels = np.arange(2 * 3 * 4, dtype=np.uint8)
        raw = {
            "rgba": base64.b64encode(pixels.tobytes()).decode(),
            "width": 3,
            "height": 2,
            "rowWhite": [0, 12, 0, 9],
            "rowSamples": 40,
        }

        rgba, row_white, row_samples = decode_lane_capture(raw)

        np.testing.assert_array_equal(rgba, pixels.reshape(2, 3, 4))
        self.assertEqual(row_white.tolist(), [0.0, 12.0, 0.0, 9.0])
        self.assertEqual(row_samples, 40)

    def test_returns_none_without_a_capture(self):
        self.assertIsNone(decode_lane_capture(None))
        self.assertIsNone(decode_lane_capture({"rgba": "", "lanesError": "no canvas"}))


AMBER = (140, 120, 70, 230)  # a floating label's fill after the downscale has blended it with its dark outline
GREEN = (74, 222, 127, 230)
CREAM = (235, 220, 185, 255)


def draw_text(rgba, top, first, width, height=5, colour=AMBER):
    """Text-like pixels (every other one, as strokes are) in a block of the capture."""
    for y in range(top, top + height):
        for x in range(first, first + width):
            if (x + y) % 2 == 0:
                rgba[y, x] = colour


class WarningTextTests(unittest.TestCase):
    @staticmethod
    def capture():
        return np.zeros((96, 256, 4), dtype=np.uint8)

    def test_finds_each_amber_line_of_a_label_stack_over_the_car(self):
        rgba = self.capture()
        draw_text(rgba, top=37, first=4, width=31)
        draw_text(rgba, top=45, first=6, width=33)

        self.assertEqual(
            warning_text_lines(rgba), [TextLine(top=37, bottom=41, first=4, width=31), TextLine(45, 49, 6, 33)]
        )

    def test_ignores_what_is_not_a_strip_warning(self):
        cases = {
            "a hit label, a narrower line": dict(width=24),
            "a cone, narrower than text": dict(width=12),
            "a car-sized blob, taller than text": dict(width=31, height=12),
            "a thin streak, shorter than text": dict(width=31, height=2),
            "green pickup or vault text": dict(width=31, colour=GREEN),
            "a cream car": dict(width=31, colour=CREAM),
            "a label too faint to read": dict(width=31, colour=AMBER[:3] + (40,)),
            "text beyond the zone over the car": dict(width=31, first=60),
        }
        for name, shape in cases.items():
            with self.subTest(name):
                rgba = self.capture()
                draw_text(rgba, **{"top": 37, "first": 4, **shape})

                self.assertEqual(warning_text_lines(rgba), [])

    def test_gaps_between_letters_do_not_split_a_line_but_a_wide_one_does(self):
        rgba = self.capture()
        draw_text(rgba, top=37, first=2, width=18)
        draw_text(rgba, top=37, first=24, width=18)  # 4 columns clear between the two halves

        self.assertEqual([line.width for line in warning_text_lines(rgba)], [40])

        rgba = self.capture()
        draw_text(rgba, top=37, first=2, width=18)
        draw_text(rgba, top=37, first=27, width=18)  # 7 columns clear: two separate, too narrow, stretches

        self.assertEqual(warning_text_lines(rgba), [])


class FrameTests(unittest.TestCase):
    def test_decode_frame_restores_grayscale_shape(self):
        pixels = np.arange(8, dtype=np.uint8)
        frame = decode_frame(base64.b64encode(pixels.tobytes()).decode(), width=4, height=2)

        np.testing.assert_array_equal(frame, pixels.reshape(2, 4))

    def test_frame_from_image_crops_and_resizes(self):
        image = Image.new("RGB", (100, 100), "black")
        image.paste((255, 255, 255), (50, 0, 100, 100))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")

        frame = frame_from_image(buffer.getvalue(), crop=(0.5, 0.0, 1.0, 1.0), width=8, height=4)

        self.assertEqual(frame.shape, (4, 8))
        self.assertTrue(np.all(frame == 255))


if __name__ == "__main__":
    unittest.main()
