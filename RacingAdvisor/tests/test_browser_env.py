import base64
import io
import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
from playwright.sync_api import Error as PlaywrightError

import config
from browser_env import (
    PAGE_CLOCK_SCRIPT,
    PAGE_DIAGNOSTICS_DUMP_SCRIPT,
    BrowserRacingEnv,
    BrowserSessionError,
    LiveRunLimitError,
    LiveRunNotAllowedError,
    action_wait_seconds,
    compute_reward,
    diagnostics_record,
    episode_outcome,
    expand_view,
    hard_stop_reached,
    key_gap_seconds,
    page_clock_offset,
    page_diagnostics_script,
    run_setback,
    should_stop_before_end,
    standstill_eta_s,
)
from strategy import LaneSummary, LaneView
from telemetry import RunRecorder
from vision_utils import HUD_SCRIPT, OBSERVE_SCRIPT, HudState

WEIGHTS = {
    "step": 0.0,
    "progress_per_km": 0.1,
    "charge_gain_per_pct": 0.05,
    "hit": -2.0,
    "action": -0.02,
    "game_over": -10.0,
    "finish": 100.0,
    "finish_reference_time_s": 150.0,
    "finish_time_per_s": 2.0,
}


def hud(**values):
    defaults = {"charge_pct": 50.0, "distance_km": 100.0, "route_km": 1480.0, "spare_hits": 2, "run_time_s": 10.0}
    defaults.update(values)
    return HudState(**defaults)


class RewardTests(unittest.TestCase):
    def test_rewards_progress_and_charge_and_penalizes_hits_and_actions(self):
        reward = compute_reward(
            hud(),
            hud(distance_km=110.0, charge_pct=54.0, spare_hits=1),
            action=1,
            outcome=None,
            weights=WEIGHTS,
        )

        self.assertAlmostEqual(reward, 10 * 0.1 + 4 * 0.05 - 2.0 - 0.02)

    def test_charge_drain_and_reversed_distance_are_not_rewarded(self):
        reward = compute_reward(hud(), hud(distance_km=99.0, charge_pct=40.0), 0, None, WEIGHTS)

        self.assertEqual(reward, 0.0)

    def test_faster_finish_earns_more(self):
        previous = hud(distance_km=1479.0)
        fast = compute_reward(previous, hud(distance_km=1480.0, run_time_s=140.0), 0, "finished", WEIGHTS)
        slow = compute_reward(previous, hud(distance_km=1480.0, run_time_s=145.0), 0, "finished", WEIGHTS)

        self.assertGreater(fast, slow)
        self.assertGreater(slow, 100.0)

    def test_ended_run_is_penalized(self):
        self.assertAlmostEqual(compute_reward(hud(), hud(), 0, "ended", WEIGHTS), -10.0)


class OutcomeTests(unittest.TestCase):
    def test_outcomes(self):
        self.assertIsNone(episode_outcome(hud()))
        self.assertEqual(episode_outcome(hud(distance_km=1480.0)), "finished")
        self.assertEqual(episode_outcome(hud(result_visible=True)), "ended")
        self.assertEqual(episode_outcome(hud(distance_km=1480.0, result_visible=True)), "finished")


class LiveRunGuardTests(unittest.TestCase):
    def test_start_request_permission_is_consumed_once(self):
        env = BrowserRacingEnv(allow_live_runs=True)
        env._start_request_pending = True
        route = mock.Mock()
        route.request.url = f"https://{config.GAME_HOST}/api/runs/start"
        route.request.method = "POST"

        env._guard_run_start(route)
        env._guard_run_start(route)

        route.continue_.assert_called_once()
        route.abort.assert_called_once_with("blockedbyclient")
        self.assertTrue(env._unexpected_run_start)

    def test_closing_the_browser_clears_a_blocked_start(self):
        env = BrowserRacingEnv(allow_live_runs=True)
        env._unexpected_run_start = True

        env._close_browser()

        self.assertFalse(env._unexpected_run_start)

    def test_start_request_without_permission_is_blocked(self):
        env = BrowserRacingEnv()
        route = mock.Mock()
        route.request.url = f"https://{config.GAME_HOST}/api/runs/start"
        route.request.method = "POST"

        env._guard_run_start(route)

        route.continue_.assert_not_called()
        route.abort.assert_called_once_with("blockedbyclient")

    def test_reset_refuses_without_permission_before_opening_browser(self):
        env = BrowserRacingEnv()
        with mock.patch.object(env, "open") as open_browser:
            with self.assertRaises(LiveRunNotAllowedError):
                env.reset()
        open_browser.assert_not_called()

    def test_reset_refuses_after_run_limit(self):
        env = BrowserRacingEnv(allow_live_runs=True, max_live_runs=1)
        env.live_runs_started = 1
        with mock.patch.object(env, "open") as open_browser:
            with self.assertRaises(LiveRunLimitError):
                env.reset()
        open_browser.assert_not_called()

    def test_manual_run_brings_game_forward_before_starting(self):
        env = BrowserRacingEnv(allow_live_runs=True, manual_vault=True)
        page = env._page = mock.Mock()
        page.evaluate.return_value = True
        start = page.locator.return_value
        start.is_visible.return_value = True
        order = mock.Mock()
        order.attach_mock(page.bring_to_front, "foreground")
        order.attach_mock(start.click, "start")

        env._start_run()

        self.assertEqual([call[0] for call in order.mock_calls], ["foreground", "start"])

    def test_manual_run_does_not_start_if_window_cannot_receive_focus(self):
        env = BrowserRacingEnv(allow_live_runs=True, manual_vault=True)
        page = env._page = mock.Mock()
        page.evaluate.return_value = False

        with self.assertRaisesRegex(PlaywrightError, "focus"):
            env._start_run()

        page.locator.assert_not_called()
        self.assertEqual(env.live_runs_started, 0)

    def test_headless_or_fully_automatic_run_does_not_request_foreground(self):
        for options in ({}, {"manual_vault": True, "headless": True}):
            with self.subTest(options=options):
                env = BrowserRacingEnv(allow_live_runs=True, **options)
                page = env._page = mock.Mock()
                page.locator.return_value.is_visible.return_value = True
                env._start_run()
                page.bring_to_front.assert_not_called()


class ObservationSpaceTests(unittest.TestCase):
    def test_observation_matches_the_declared_space(self):
        env = BrowserRacingEnv()
        blank = np.zeros((config.FRAME_HEIGHT, config.FRAME_WIDTH), dtype=np.uint8)
        env._frames.extend([blank] * config.FRAME_STACK)

        self.assertTrue(env.observation_space.contains(env._observation()))


class ManualTrailInputTests(unittest.TestCase):
    def test_single_vault_schedules_one_arrow_50_ms_after_jump(self):
        env = BrowserRacingEnv(manual_vault=True, manual_trail_assist=True, quick_strip_keys=True)
        env._page, env._context, env._cdp = mock.Mock(), mock.Mock(), mock.Mock()
        env._player_lane.lane = 1
        clock, keydowns = [10.0], []

        def send(method, event):
            if event["type"] == "keyDown":
                keydowns.append((event["code"], clock[0]))
            clock[0] += 0.001

        env._cdp.send.side_effect = send
        with mock.patch("browser_env.time.perf_counter", side_effect=lambda: clock[0]), \
             mock.patch("browser_env.time.sleep", side_effect=lambda seconds: clock.__setitem__(0, clock[0] + seconds)):
            env._send_fast_actions((3, 2), 0.05)

        self.assertEqual([key for key, _ in keydowns], ["Space", "ArrowDown"])
        self.assertAlmostEqual(keydowns[1][1] - keydowns[0][1], 0.05)
        self.assertTrue(env.fast_keys_pending)

    def test_quick_vault_schedules_jump_and_arrow_gaps_separately(self):
        env = BrowserRacingEnv(manual_vault=True, manual_trail_assist=True, quick_strip_keys=True)
        env._page, env._context, env._cdp = mock.Mock(), mock.Mock(), mock.Mock()
        env._player_lane.lane = 1
        clock, keydowns = [10.0], []

        def send(method, event):
            if event["type"] == "keyDown":
                keydowns.append((event["code"], clock[0]))
            clock[0] += 0.001

        env._cdp.send.side_effect = send
        with mock.patch("browser_env.time.perf_counter", side_effect=lambda: clock[0]), \
             mock.patch("browser_env.time.sleep", side_effect=lambda seconds: clock.__setitem__(0, clock[0] + seconds)):
            env._send_fast_actions((3, 2, 1), 0.107)

        self.assertEqual([key for key, _ in keydowns], ["Space", "ArrowDown", "ArrowUp"])
        self.assertAlmostEqual(keydowns[1][1] - keydowns[0][1], 0.005)
        self.assertAlmostEqual(keydowns[2][1] - keydowns[1][1], 0.107)

    def test_return_vault_sends_both_gaps_100_ms_without_changing_quick_vault_timing(self):
        env = BrowserRacingEnv(manual_vault=True, manual_trail_assist=True, quick_strip_keys=True)
        env._page, env._context, env._cdp = mock.Mock(), mock.Mock(), mock.Mock()
        env._player_lane.lane = 1
        clock, keydowns = [10.0], []

        def send(method, event):
            if event["type"] == "keyDown":
                keydowns.append((event["code"], clock[0]))
            clock[0] += 0.001

        env._cdp.send.side_effect = send
        with mock.patch("browser_env.time.perf_counter", side_effect=lambda: clock[0]), \
             mock.patch("browser_env.time.sleep", side_effect=lambda seconds: clock.__setitem__(0, clock[0] + seconds)):
            env._send_fast_actions((3, 2, 1), 0.1, jump_gap_s=0.1)

        self.assertEqual([key for key, _ in keydowns], ["Space", "ArrowDown", "ArrowUp"])
        self.assertAlmostEqual(keydowns[1][1] - keydowns[0][1], 0.1)
        self.assertAlmostEqual(keydowns[2][1] - keydowns[1][1], 0.1)

    def test_manual_keys_update_lane_without_replaying_automated_events(self):
        env = BrowserRacingEnv(manual_vault=True, manual_trail_assist=True)
        env._player_lane.lane = 1
        env._page = mock.Mock()
        env._page.evaluate.return_value = {
            "now": 2000, "cursor": 4,
            "events": [
                {"key": "ArrowUp", "type": "keydown", "repeat": False, "automation": True, "t_ms": 1900},
                {"key": "ArrowDown", "type": "keydown", "repeat": False, "automation": False, "t_ms": 1950},
                {"key": "ArrowDown", "type": "keydown", "repeat": True, "automation": False, "t_ms": 1960},
                {"key": "Space", "type": "keydown", "repeat": False, "automation": False, "t_ms": 1970},
            ],
        }

        env._poll_manual_inputs()

        self.assertEqual(env._player_lane.lane, 2)
        self.assertEqual(env.take_manual_actions(), (2, 3))
        self.assertEqual(env.take_manual_actions(), ())

    def test_missing_manual_observer_is_an_error(self):
        env = BrowserRacingEnv(manual_vault=True, manual_trail_assist=True)
        env._page = mock.Mock()
        env._page.evaluate.return_value = None

        with self.assertRaisesRegex(PlaywrightError, "Manual control observer"):
            env._poll_manual_inputs()

    def test_fast_crossing_confirms_the_observed_lane_not_the_assumed_lane(self):
        env = BrowserRacingEnv(manual_vault=True, manual_trail_assist=True, quick_strip_keys=True)
        env._player_lane.lane = 2
        env._fast_lane_pending = True
        env._fast_lane_after = 0.0
        env._fast_lane_deadline = time.perf_counter() + 10
        capture = (np.zeros((2, 2, 4), dtype=np.uint8), None, None)
        seen = replace(LaneView.empty(), player_lane=1)
        with mock.patch("browser_env.decode_lane_capture", return_value=capture), \
             mock.patch("browser_env.build_lane_view", return_value=seen):
            env._lane_view({"canvasHeight": 100})
            self.assertTrue(env.fast_keys_pending)
            result = env._lane_view({"canvasHeight": 100})

        self.assertFalse(env.fast_keys_pending)
        self.assertEqual(result.player_lane, 1)
        self.assertEqual(env._player_lane.lane, 1)

    def test_unconfirmed_fast_crossing_reports_an_error(self):
        env = BrowserRacingEnv(manual_vault=True, manual_trail_assist=True, quick_strip_keys=True)
        env._fast_lane_pending = True
        env._fast_lane_deadline = time.perf_counter() - 1
        with self.assertRaisesRegex(PlaywrightError, "Could not confirm"):
            env._lane_view(None)

    def test_resized_race_canvas_warns_once(self):
        env = BrowserRacingEnv()
        capture = (np.zeros((2, 2, 4), dtype=np.uint8), None, None)
        with mock.patch("browser_env.decode_lane_capture", return_value=capture), \
             mock.patch("browser_env.build_lane_view", return_value=LaneView.empty()), \
             mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            env._lane_view({"canvasHeight": 396, "trackHeight": 396})
            self.assertEqual(err.getvalue(), "")
            env._lane_view({"canvasHeight": 396, "trackHeight": 554})
            env._lane_view({"canvasHeight": 396, "trackHeight": 554})

        self.assertEqual(err.getvalue().count("Ctrl+0"), 1)


class StepWiringTests(unittest.TestCase):
    RAW = {
        "hud": {"charge": "80", "distance": "10 km", "routeTotal": "of 1,480 km", "spareHits": "3 SPARE HITS"},
        "frame": base64.b64encode(bytes(config.FRAME_WIDTH * config.FRAME_HEIGHT)).decode(),
    }

    def env(self, **kwargs):
        env = BrowserRacingEnv(step_interval_ms=0, action_cooldown_ms=0, **kwargs)
        env._page = mock.Mock()
        env._page.evaluate.side_effect = lambda script, *args: self.RAW if script == OBSERVE_SCRIPT else None
        env._state = hud(distance_km=9.0, charge_pct=80.0, spare_hits=3)
        env._frames.extend([np.zeros((config.FRAME_HEIGHT, config.FRAME_WIDTH), dtype=np.uint8)] * config.FRAME_STACK)
        blocked = LaneSummary(obstacle=(1.0, 0.0, 0.0))
        env.last_lane_view = LaneView(
            lanes=(blocked, LaneSummary(), LaneSummary()), player_lane=1, geometry_ok=True, dividers=(251.5, 317.5)
        )
        return env

    def test_step_adds_strategy_shaping_and_returns_a_valid_observation(self):
        observation, reward, _, _, info = self.env().step(1)

        self.assertAlmostEqual(info["shaping_reward"], config.STRATEGY_WEIGHTS["blocked_lane_change"])
        self.assertTrue(BrowserRacingEnv().observation_space.contains(observation))
        self.assertIsInstance(reward, float)

    def test_planned_fast_observation_does_not_wait_a_full_step(self):
        env = self.env()
        env.step_interval_s = 0.1
        with mock.patch("browser_env.time.perf_counter", return_value=100.0), mock.patch.object(
            env, "_pause_until"
        ) as pause:
            env.step(1, observation_delay_s=0.04)
        pause.assert_called_once_with(100.04)

    def test_shaping_can_be_disabled(self):
        _, _, _, _, info = self.env(strategy_shaping=False).step(1)

        self.assertEqual(info["shaping_reward"], 0.0)

    def test_unexpected_start_stops_the_episode_before_another_key(self):
        env = self.env()
        page = env._page
        env._unexpected_run_start = True

        _, _, terminated, truncated, info = env.step(3)

        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertIn("Unexpected run-start request", info["error"])
        page.keyboard.press.assert_not_called()

    def test_manual_opening_blocks_driving_keys_until_handover_and_resynchronizes_lane(self):
        env = self.env(manual_start=True)
        env._page.evaluate.side_effect = lambda script, *args: (
            False if script == "() => window.__racingHandover"
            else self.RAW if script == OBSERVE_SCRIPT else None
        )
        self.assertFalse(env.handover_ready())
        env.step(0)
        with self.assertRaisesRegex(ValueError, "manual opening"):
            env.step(3)
        env._page.keyboard.press.assert_not_called()

        env._page.evaluate.side_effect = lambda script, *args: (
            True if script == "() => window.__racingHandover" else None
        )
        self.assertFalse(env.handover_ready())
        env._vision_lane = 2
        self.assertFalse(env.handover_ready())
        env._vision_lane = None
        self.assertFalse(env.handover_ready())
        env._vision_lane = 2
        self.assertFalse(env.handover_ready())
        self.assertTrue(env.handover_ready())
        self.assertEqual(env.last_lane_view.player_lane, 2)
        self.assertEqual(env._player_lane.lane, 2)
        self.assertFalse(env.manual_opening)

    def test_manual_only_never_hands_over_even_after_h(self):
        env = self.env(manual_start=True, manual_only=True)
        env._page.evaluate.side_effect = lambda script, *args: (
            True if script == "() => window.__racingHandover" else None
        )
        env._vision_lane = 2
        for _ in range(3):
            self.assertFalse(env.handover_ready())
        self.assertTrue(env.manual_opening)
        with self.assertRaisesRegex(ValueError, "manual opening"):
            env.step(3)
        env._page.keyboard.press.assert_not_called()

    def test_manual_handover_fails_explicitly_if_the_observer_is_missing(self):
        env = self.env(manual_start=True)
        env._page.evaluate.return_value = None
        env._page.evaluate.side_effect = None
        with self.assertRaisesRegex(RuntimeError, "observer is unavailable"):
            env.handover_ready()
        env._page.keyboard.press.assert_not_called()

    def test_manual_opening_still_stops_on_a_hit(self):
        env = self.env(manual_start=True, stop_on_hit=True)
        env._state = hud(distance_km=9.0, charge_pct=80.0, spare_hits=4)
        _, _, terminated, truncated, info = env.step(0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["outcome"], "hit")


class StopBeforeEndTests(unittest.TestCase):
    def test_stops_when_the_next_hit_charge_or_finish_could_end_the_run(self):
        self.assertFalse(should_stop_before_end(hud()))
        self.assertTrue(should_stop_before_end(hud(spare_hits=0)))
        self.assertTrue(should_stop_before_end(hud(charge_pct=2.5)))
        self.assertTrue(should_stop_before_end(hud(distance_km=1460.0)))

    def env(self, spare_hits_text, **kwargs):
        raw = dict(StepWiringTests.RAW, hud=dict(StepWiringTests.RAW["hud"], spareHits=spare_hits_text))
        env = StepWiringTests().env(**kwargs)
        env._page.evaluate.side_effect = lambda script, *args: raw if script == OBSERVE_SCRIPT else None
        return env

    def test_closes_the_browser_and_truncates_before_the_game_can_end_the_run(self):
        env = self.env("NEXT HIT ENDS IT", stop_before_end=True)

        _, _, terminated, truncated, info = env.step(0)

        self.assertEqual((terminated, truncated, info["outcome"]), (False, True, "stopped"))
        self.assertTrue(info["stopped_before_end"])
        self.assertIsNone(env._page)

    def test_keeps_driving_when_disabled_or_not_near_the_end(self):
        _, _, _, truncated, info = self.env("NEXT HIT ENDS IT").step(0)
        self.assertFalse(truncated or info["stopped_before_end"])
        _, _, _, truncated, _ = self.env("3 SPARE HITS", stop_before_end=True).step(0)
        self.assertFalse(truncated)


class SetbackTests(unittest.TestCase):
    def test_a_lost_spare_hit_or_a_reset_chain_is_a_setback_and_the_hit_counts_first(self):
        self.assertIsNone(run_setback(hud(chain=3), hud(chain=4)))
        self.assertIsNone(run_setback(hud(spare_hits=None), hud(spare_hits=1)))
        self.assertEqual(run_setback(hud(chain=3), hud(chain=0)), "missed-strip")
        self.assertEqual(run_setback(hud(spare_hits=2, chain=3), hud(spare_hits=1, chain=0)), "hit")

    def test_closes_the_browser_only_for_the_setbacks_asked_for(self):
        env = StopBeforeEndTests().env("2 SPARE HITS", stop_on_hit=True)
        _, _, terminated, truncated, info = env.step(0)
        self.assertEqual((terminated, truncated, info["outcome"], info["setback"]), (False, True, "hit", "hit"))
        self.assertIsNone(env._page)

        env = StopBeforeEndTests().env("3 SPARE HITS", stop_on_hit=True)
        env._state = hud(distance_km=9.0, charge_pct=80.0, spare_hits=3, chain=2)
        _, _, _, truncated, info = env.step(0)
        self.assertEqual((truncated, info["outcome"], info["setback"]), (False, "", "missed-strip"))

        env = StopBeforeEndTests().env("3 SPARE HITS", stop_on_missed_strip=True)
        env._state = hud(distance_km=9.0, charge_pct=80.0, spare_hits=3, chain=2)
        _, _, _, truncated, info = env.step(0)
        self.assertEqual((truncated, info["outcome"]), (True, "missed-strip"))
        self.assertIsNone(env._page)

    def test_stop_at_last_hit_cuts_off_only_once_the_next_hit_ends_the_run(self):
        env = StopBeforeEndTests().env("NEXT HIT ENDS IT", stop_at_last_hit=True)
        _, _, terminated, truncated, info = env.step(0)
        self.assertEqual((terminated, truncated, info["outcome"]), (False, True, "last-hit"))
        self.assertIsNone(env._page)

        env = StopBeforeEndTests().env("1 SPARE HIT", stop_at_last_hit=True)
        _, _, _, truncated, _ = env.step(0)
        self.assertFalse(truncated)

    def test_restart_in_page_pauses_a_cut_off_run_and_falls_back_to_closing(self):
        for prompt_shows in (True, False):
            with self.subTest(prompt_shows=prompt_shows):
                env = StopBeforeEndTests().env("2 SPARE HITS", stop_on_hit=True, restart_in_page=True)
                page = env._page
                page.is_closed.return_value = False
                locators = {}
                page.locator.side_effect = lambda selector: locators.setdefault(selector, mock.Mock())
                if not prompt_shows:
                    page.locator(config.RESTART_CONFIRM_SELECTOR).wait_for.side_effect = PlaywrightError("none")
                env._context = mock.Mock()

                _, _, _, truncated, info = env.step(0)

                self.assertEqual((truncated, info["outcome"]), (True, "hit"))
                locators[config.RESTART_BUTTON_SELECTOR].click.assert_called_once()
                self.assertEqual(env._page is page, prompt_shows)

    def test_restart_in_page_starts_the_next_run_from_the_confirm_button(self):
        env = BrowserRacingEnv(allow_live_runs=True, max_live_runs=2, restart_in_page=True)
        page = env._page = mock.Mock()
        start, restart, confirm = mock.Mock(), mock.Mock(), mock.Mock()
        start.is_visible.return_value = False
        confirm.is_visible.return_value = True
        page.locator.side_effect = {
            config.START_BUTTON_SELECTOR: start,
            config.RESTART_BUTTON_SELECTOR: restart,
            config.RESTART_CONFIRM_SELECTOR: confirm,
        }.get

        env._start_run()

        confirm.click.assert_called_once()
        restart.click.assert_not_called()
        start.click.assert_not_called()
        page.reload.assert_not_called()
        self.assertEqual(env.live_runs_started, 1)

    def test_larger_view_is_switched_back_on_before_each_run_starts(self):
        env = BrowserRacingEnv(allow_live_runs=True, max_live_runs=2, restart_in_page=True, larger_view=True)
        env._page = mock.Mock()
        env._page.locator.return_value.is_visible.return_value = False
        with mock.patch("browser_env.expand_view") as expand, mock.patch.object(env, "_restart_in_page") as restart:
            restart.side_effect = lambda: expand.assert_called_once_with(env._page) or True
            env._start_run()
        restart.assert_called_once()

    def test_restart_in_page_waits_for_h_then_reopens_the_prompt_before_confirming(self):
        env = BrowserRacingEnv(allow_live_runs=True, max_live_runs=2, restart_in_page=True, manual_start=True)
        page = env._page = mock.Mock()
        start, restart, confirm = mock.Mock(), mock.Mock(), mock.Mock()
        start.is_visible.return_value = False
        confirm.is_visible.return_value = False  # pressing H closed the pause panel
        page.locator.side_effect = {
            config.START_BUTTON_SELECTOR: start,
            config.RESTART_BUTTON_SELECTOR: restart,
            config.RESTART_CONFIRM_SELECTOR: confirm,
        }.get
        order = mock.Mock()
        order.attach_mock(page.wait_for_function, "wait")
        order.attach_mock(restart.click, "restart")
        order.attach_mock(confirm.click, "confirm")

        env._start_run()

        self.assertEqual([c[0] for c in order.mock_calls][:3], ["wait", "restart", "confirm"])
        self.assertEqual(order.mock_calls[0].args[0], "() => window.__racingHandover")


class StripWarningTests(unittest.TestCase):
    """The amber "+2% - clipped it" style text the game floats over the car when a strip is not run through whole."""

    @staticmethod
    def amber_text():
        rgba = np.zeros((96, 256, 4), dtype=np.uint8)
        rgba[37:42, 4:35] = (140, 120, 70, 230)
        return rgba

    def env(self, spare_hits_text="3 SPARE HITS", **kwargs):
        env = StopBeforeEndTests().env(spare_hits_text, **kwargs)
        rgba = self.amber_text()

        def lane_view(raw):
            env.last_lane_capture = (rgba, 900.0)
            return LaneView.empty()

        env._lane_view = lane_view
        return env

    def test_closes_the_browser_at_the_warning_when_asked_to(self):
        env = self.env(stop_on_strip_warning=True)

        _, _, terminated, truncated, info = env.step(0)

        self.assertEqual((terminated, truncated), (False, True))
        self.assertEqual((info["outcome"], info["setback"]), ("strip-warning", "strip-warning"))
        self.assertIsNone(env._page)

    def test_keeps_driving_when_not_asked_to_or_when_nothing_is_up(self):
        _, _, _, truncated, info = self.env().step(0)
        self.assertEqual((truncated, info["setback"]), (False, None))

        env = StopBeforeEndTests().env("3 SPARE HITS", stop_on_strip_warning=True)
        _, _, _, truncated, info = env.step(0)
        self.assertEqual((truncated, info["setback"]), (False, None))

    def test_a_hit_labels_amber_text_is_not_a_strip_warning(self):
        env = self.env("2 SPARE HITS", stop_on_strip_warning=True)

        _, _, _, truncated, info = env.step(0)
        self.assertEqual((truncated, info["setback"]), (False, "hit"))
        for _ in range(config.HIT_LABEL_QUIET_STEPS):
            _, _, _, truncated, info = env.step(0)
            self.assertEqual((truncated, info["setback"]), (False, None))
        # Text still up after the hit label is long gone is a warning of its own.
        _, _, _, truncated, info = env.step(0)
        self.assertEqual((truncated, info["outcome"]), (True, "strip-warning"))

    def test_a_clip_the_advisor_chose_is_not_a_strip_warning(self):
        env = self.env(stop_on_strip_warning=True)

        env.excuse_strip_warning()
        for _ in range(config.HIT_LABEL_QUIET_STEPS + 1):
            _, _, _, truncated, info = env.step(0)
            self.assertEqual((truncated, info["setback"]), (False, None))
        # Text still up once the chosen clip's label is long gone is a warning of its own.
        _, _, _, truncated, info = env.step(0)
        self.assertEqual((truncated, info["outcome"]), (True, "strip-warning"))

    def test_the_hit_is_what_is_reported_for_a_hit_that_shows_the_text(self):
        env = self.env("2 SPARE HITS", stop_on_hit=True, stop_on_strip_warning=True)

        _, _, _, truncated, info = env.step(0)

        self.assertEqual((truncated, info["outcome"]), (True, "hit"))


class HardStopTests(unittest.TestCase):
    def test_stops_only_a_run_still_going_when_the_timer_reaches_the_limit(self):
        self.assertTrue(hard_stop_reached(hud(run_time_s=133.0), 133.0))
        self.assertFalse(hard_stop_reached(hud(run_time_s=132.99), 133.0))
        self.assertFalse(hard_stop_reached(hud(run_time_s=None), 133.0))
        self.assertFalse(hard_stop_reached(hud(run_time_s=140.0), None))
        self.assertFalse(hard_stop_reached(hud(run_time_s=140.0), 0.0))
        # A finish or result the game already shows is not the stop's to cut off.
        self.assertFalse(hard_stop_reached(hud(run_time_s=134.0, distance_km=1480.0), 133.0))
        self.assertFalse(hard_stop_reached(hud(run_time_s=134.0, result_visible=True), 133.0))

    def env(self, full_s, previous_s, light_s=(), hud_fields=None, **kwargs):
        """A stepping environment whose last look showed `previous_s` seconds on the timer. The full look shows
        `full_s`; the light HUD reads of the pauses show the times in `light_s` in turn, then the last again."""
        light = list(light_s) or [full_s]

        def hud_at(seconds):
            return dict(StepWiringTests.RAW["hud"], stats={"RUN TIME": f"{seconds} s"}, **(hud_fields or {}))

        def answer(script, *args):
            if script == OBSERVE_SCRIPT:
                return dict(StepWiringTests.RAW, hud=hud_at(full_s))
            if script == HUD_SCRIPT:
                return hud_at(light.pop(0) if len(light) > 1 else light[0])
            return {PAGE_DIAGNOSTICS_DUMP_SCRIPT: PageDiagnosticsTests.RAW, PAGE_CLOCK_SCRIPT: 5000.0}.get(script)

        env = StepWiringTests().env(**{"hard_stop_s": 133.0, **kwargs})
        env._page.is_closed.return_value = False
        env._page.evaluate.side_effect = answer
        env._state = replace(env._state, run_time_s=previous_s)
        return env

    @staticmethod
    def looked_in_full(page):
        return any(call.args[0] == OBSERVE_SCRIPT for call in page.evaluate.call_args_list)

    def test_closes_the_browser_when_the_full_look_shows_the_timer_past_the_limit(self):
        env = self.env(full_s=133.2, previous_s=100.0)

        _, _, terminated, truncated, info = env.step(0)

        self.assertEqual((terminated, truncated, info["outcome"]), (False, True, "hard-stop"))
        self.assertEqual(info["run_time_s"], 133.2)
        self.assertIsNone(env._page)

    def test_closes_the_browser_as_a_pause_near_the_limit_sees_it_and_before_the_waiting_key_goes(self):
        env = self.env(full_s=133.3, previous_s=132.9, light_s=[132.95, 133.01])
        # The key has to wait out its cooldown, and the timer reaches the limit during that wait.
        env.action_cooldown_s = 0.5
        env._last_action_at = time.perf_counter()
        page = env._page

        _, _, terminated, truncated, info = env.step(3)

        self.assertEqual((terminated, truncated, info["outcome"]), (False, True, "hard-stop"))
        self.assertEqual(info["run_time_s"], 133.01)
        page.keyboard.press.assert_not_called()
        self.assertFalse(self.looked_in_full(page))
        self.assertIsNone(env._page)

    def test_closes_the_browser_as_the_pause_after_the_key_sees_the_limit(self):
        env = self.env(full_s=133.3, previous_s=132.9, light_s=[133.01])
        page = env._page

        _, _, _, truncated, info = env.step(3)

        self.assertEqual((truncated, info["outcome"], info["run_time_s"]), (True, "hard-stop", 133.01))
        page.keyboard.press.assert_called_once()
        self.assertFalse(self.looked_in_full(page))

    def test_leaves_a_finish_or_result_to_the_game_even_past_the_limit(self):
        for fields, outcome in (({"distance": "1,480 km"}, "finished"), ({"resultVisible": True}, "ended")):
            env = self.env(full_s=133.5, previous_s=132.9, light_s=[133.4], hud_fields=fields)

            _, _, terminated, truncated, info = env.step(0)

            self.assertEqual((terminated, truncated, info["outcome"]), (True, False, outcome))
            self.assertEqual(info["run_time_s"], 133.5)

    def test_keeps_driving_below_the_limit_and_when_switched_off(self):
        _, _, _, truncated, info = self.env(full_s=132.9, previous_s=132.8, light_s=[132.85]).step(0)
        self.assertEqual((truncated, info["outcome"]), (False, ""))

        for off in (0, None):
            _, _, _, truncated, info = self.env(full_s=140.0, previous_s=139.9, hard_stop_s=off).step(0)
            self.assertEqual((truncated, info["outcome"]), (False, ""))

    def test_reads_the_timer_between_looks_only_close_to_the_limit(self):
        for previous_s, reads in ((100.0, False), (132.5, True)):
            env = self.env(full_s=previous_s + 0.1, previous_s=previous_s)
            env.step_interval_s = 0.02
            page = env._page

            env.step(0)

            self.assertEqual(any(call.args[0] == HUD_SCRIPT for call in page.evaluate.call_args_list), reads)

    def test_refuses_a_negative_limit(self):
        with self.assertRaises(ValueError):
            BrowserRacingEnv(hard_stop_s=-1.0)

    def test_saves_the_stopped_run_with_its_reason_the_stop_in_its_events_and_the_page_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = RunRecorder(Path(directory))
            recorder.start()
            recorder.record(0, hud(), LaneView.empty(), None)
            env = self.env(full_s=133.3, previous_s=132.9, light_s=[133.01], recorder=recorder, page_diagnostics=True)

            _, _, _, _, info = env.step(0)

            meta = json.loads(Path(info["telemetry"]).with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(meta["reason"], "hard-stop")
        self.assertIn("hard-stop", [event["event"] for event in meta["events"]])
        self.assertEqual(meta["page"]["long_tasks"][0][1], 0.25)


class StandstillStopTests(unittest.TestCase):
    def test_puts_the_standstill_at_the_speed_over_the_rate_it_fell_at_over_the_last_half_second(self):
        self.assertAlmostEqual(standstill_eta_s([(10.0, 100.0), (10.5, 70.0)]), 70.0 / 60.0)
        # Only the last STANDSTILL_WINDOW_S counts, not the faster fall before it.
        self.assertAlmostEqual(standstill_eta_s([(9.0, 300.0), (10.0, 100.0), (10.5, 70.0)]), 70.0 / 60.0)
        self.assertIsNone(standstill_eta_s([]))
        self.assertIsNone(standstill_eta_s([(10.0, 100.0), (10.1, 90.0)]))  # too short a span to measure
        self.assertIsNone(standstill_eta_s([(10.0, 100.0), (10.5, 99.0)]))  # hardly slowing
        self.assertIsNone(standstill_eta_s([(10.0, 100.0), (10.5, 110.0)]))  # speeding up

    @staticmethod
    def reading(run_time_s, kmh, charge="0", spare_hits="3 SPARE HITS", **fields):
        return dict(
            StepWiringTests.RAW["hud"],
            charge=charge,
            spareHits=spare_hits,
            stats={"RUN TIME": f"{run_time_s} s", "VELOCITY": f"{kmh} km/h"},
            **fields,
        )

    def env(self, looks, light=(), **kwargs):
        """A stepping environment whose full looks show the HUD readings in `looks` in turn, and whose light HUD
        reads in the pauses show those in `light` in turn, then the last again."""
        looks, light = list(looks), list(light)

        def answer(script, *args):
            if script == OBSERVE_SCRIPT:
                return dict(StepWiringTests.RAW, hud=looks.pop(0))
            if script == HUD_SCRIPT:
                return light.pop(0) if len(light) > 1 else light[0]
            return None

        kwargs.setdefault("stop_before_standstill_s", 0.5)
        env = StepWiringTests().env(**kwargs)
        env._page.is_closed.return_value = False
        env._page.evaluate.side_effect = answer
        env._state = replace(env._state, run_time_s=99.9)
        return env

    def outcomes(self, env, steps):
        return [env.step(0)[4]["outcome"] for _ in range(steps)]

    def test_closes_the_browser_when_a_full_look_puts_the_standstill_within_the_margin(self):
        env = self.env([self.reading(100.0, 30), self.reading(100.4, 6)])

        self.assertEqual(env.step(0)[4]["outcome"], "")
        _, _, terminated, truncated, info = env.step(0)

        self.assertEqual((terminated, truncated, info["outcome"]), (False, True, "standstill-stop"))
        self.assertEqual((info["run_time_s"], env.hud_state.velocity_kmh), (100.4, 6.0))
        self.assertIsNone(env._page)

    def test_closes_the_browser_as_a_pause_near_the_standstill_sees_it(self):
        # 60 km/h a second: 0.7 s left after the second look, close enough for the next pause to watch the HUD.
        env = self.env(
            [self.reading(100.0, 60), self.reading(100.3, 42), self.reading(100.9, 6)],
            light=[self.reading(100.45, 33), self.reading(100.5, 30)],
        )
        self.assertEqual(self.outcomes(env, 2), ["", ""])
        page = env._page
        page.evaluate.reset_mock()
        env.step_interval_s = 0.05

        _, _, _, truncated, info = env.step(0)

        self.assertEqual((truncated, info["outcome"], info["run_time_s"]), (True, "standstill-stop", 100.5))
        self.assertFalse(HardStopTests.looked_in_full(page))

    def test_keeps_driving_while_charge_is_left_or_when_switched_off(self):
        falling = [self.reading(100.0, 30, charge="5"), self.reading(100.4, 6, charge="5")]
        self.assertEqual(self.outcomes(self.env(falling), 2), ["", ""])

        for off in (0, None):
            env = self.env([self.reading(100.0, 30), self.reading(100.4, 6)], stop_before_standstill_s=off)
            self.assertEqual(self.outcomes(env, 2), ["", ""])

    def test_a_hit_starts_the_coast_afresh(self):
        env = self.env(
            [
                self.reading(100.0, 60),
                self.reading(100.4, 6, spare_hits="2 SPARE HITS"),
                self.reading(100.8, 3, spare_hits="2 SPARE HITS"),
            ]
        )

        self.assertEqual(self.outcomes(env, 3), ["", "", "standstill-stop"])

    def test_leaves_a_finish_or_result_to_the_game(self):
        for fields, outcome in (({"distance": "1,480 km"}, "finished"), ({"resultVisible": True}, "ended")):
            env = self.env([self.reading(100.0, 30), self.reading(100.4, 6, **fields)])

            self.assertEqual(self.outcomes(env, 2), ["", outcome])

    def test_refuses_a_negative_margin(self):
        with self.assertRaises(ValueError):
            BrowserRacingEnv(stop_before_standstill_s=-0.5)


class WaitUntilClosedTests(unittest.TestCase):
    def env(self, is_closed):
        env = BrowserRacingEnv()
        env._page = mock.Mock()
        env._page.is_closed.side_effect = is_closed
        return env

    def test_waits_until_the_window_is_closed_by_hand(self):
        env = self.env([False, False, True])
        page = env._page

        env.wait_until_closed(poll_ms=1)

        self.assertEqual(page.wait_for_timeout.call_count, 2)
        self.assertIsNone(env._page)

    def test_stops_waiting_when_the_browser_goes(self):
        env = self.env(PlaywrightError("Target page, context or browser has been closed"))

        env.wait_until_closed(poll_ms=1)

        self.assertIsNone(env._page)


class TelemetryTests(unittest.TestCase):
    def test_saves_control_inputs_with_clock_alignment_provenance_and_surrounding_looks(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = RunRecorder(Path(directory))
            recorder.start()
            with mock.patch.object(recorder, "elapsed", side_effect=[0.5, 1.0, 1.5]):
                for _ in range(3):
                    recorder.record(0, hud(), LaneView.empty(), None)
            recorder.input_command("Space", 0.9, 1.1)
            recorder.record_inputs(
                {
                    "events": [
                        {"t_ms": -600.0, "key": "ArrowUp", "type": "keydown", "repeat": False},
                        {"t_ms": 500.0, "key": "Space", "type": "keydown", "repeat": False},
                        {"t_ms": 700.0, "key": "ArrowDown", "type": "keydown", "repeat": False},
                        {"t_ms": 720.0, "key": "ArrowDown", "type": "keyup", "repeat": False},
                    ],
                    "dropped": 0,
                },
                offset_s=0.5,
                round_trip_s=0.02,
            )
            path = recorder.save("hit")
            inputs = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["inputs"]

        self.assertEqual(inputs["status"], "recorded")
        auto, down, up = inputs["events"]
        self.assertEqual((auto["t"], auto["source"]), (1.0, "automation-window"))
        self.assertEqual((down["t"], down["source"]), (1.2, "manual-candidate"))
        self.assertEqual((down["before_look"], down["after_look"]), (1, 2))
        self.assertEqual((up["key"], up["type"]), ("ArrowDown", "keyup"))
        self.assertEqual(inputs["clock_round_trip_s"], 0.02)

    def test_rejects_non_game_control_evidence_and_reports_unavailable_capture_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = RunRecorder(Path(directory))
            recorder.start()
            recorder.record(0, hud(), LaneView.empty(), None)
            with self.assertRaisesRegex(ValueError, "control"):
                recorder.input_command("KeyA", 0.1, 0.2)
            recorder.inputs_unavailable("page closed")
            path = recorder.save("hit")
            inputs = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["inputs"]
        self.assertEqual(inputs, {"status": "unavailable", "reason": "page closed"})

    def test_records_automated_command_intervals_in_manual_mode_even_when_sending_fails(self):
        for fails in (False, True):
            with self.subTest(fails=fails), tempfile.TemporaryDirectory() as directory:
                recorder = RunRecorder(Path(directory))
                recorder.start()
                env = StepWiringTests().env(manual_vault=True, recorder=recorder)
                env._page.is_closed.return_value = False
                raw = {"now": 1000.0, "events": [], "dropped": 0}
                env._page.evaluate.side_effect = (
                    lambda script, *args: StepWiringTests.RAW if script == OBSERVE_SCRIPT else raw
                )
                if fails:
                    env._page.keyboard.press.side_effect = PlaywrightError("test disconnect")
                with mock.patch.object(recorder, "input_command", wraps=recorder.input_command) as command:
                    env.step(1)
                key, before, after, completed = command.call_args.args
                self.assertEqual((key, completed), ("ArrowUp", not fails))
                self.assertLessEqual(before, after)

    def test_captures_page_controls_before_closing_and_omits_them_without_manual_mode(self):
        from browser_env import CONTROL_INPUT_DUMP_SCRIPT

        for manual in (False, True):
            with self.subTest(manual=manual), tempfile.TemporaryDirectory() as directory:
                recorder = RunRecorder(Path(directory))
                recorder.start()
                recorder.record(0, hud(), LaneView.empty(), None)
                env = StepWiringTests().env(manual_vault=manual, recorder=recorder)
                page = env._page
                page.is_closed.return_value = False
                page.evaluate.side_effect = None
                page.evaluate.return_value = {"now": 1000.0, "events": [], "dropped": 0}
                env._context = mock.Mock()
                env._close_browser()
                path = recorder.save("hit")
                meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
                self.assertEqual("inputs" in meta, manual)
                if manual:
                    page.evaluate.assert_called_once_with(CONTROL_INPUT_DUMP_SCRIPT)
                    self.assertEqual(meta["inputs"]["status"], "recorded")
                else:
                    page.evaluate.assert_not_called()

    def test_saves_steps_and_request_paths_without_queries_or_static_files(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = RunRecorder(Path(directory))
            recorder.start()
            recorder.note_request("fetch", "POST", "https://game.example/api/runs?token=secret")
            recorder.note_request("image", "GET", "https://game.example/sprite.png")
            recorder.record(0, HudState(charge_pct=50.0), LaneView.empty(), None)

            path = recorder.save("stopped", canvas_height=396.0)

            meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            with np.load(path) as arrays:
                self.assertEqual(arrays["capture"].shape[0], 1)
        self.assertEqual(
            [(r["method"], r["host"], r["path"]) for r in meta["requests"]], [("POST", "game.example", "/api/runs")]
        )
        self.assertNotIn("secret", json.dumps(meta))
        self.assertEqual(meta["reason"], "stopped")

    def test_saves_the_pages_own_timing_entries_only_when_given(self):
        def saved(page):
            recorder.start()
            recorder.record(0, HudState(charge_pct=50.0), LaneView.empty(), None)
            path = recorder.save("stopped", page=page)
            return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as directory:
            recorder = RunRecorder(Path(directory))
            without, with_page = saved(None), saved({"long_tasks": [[1.0, 0.2]]})

        self.assertNotIn("page", without)
        self.assertEqual(with_page["page"], {"long_tasks": [[1.0, 0.2]]})


class PageDiagnosticsTests(unittest.TestCase):
    RAW = {
        "now": 5000.0,
        "long_tasks": [[1000.0, 250.0]],
        "frame_gaps": [[2000.0, 310.0]],
        "resources": [[3000.0, 3120.0, "fetch", "game.example", "/api/events"]],
    }

    def test_puts_the_page_clock_on_the_recorder_clock_by_the_shortest_round_trip(self):
        offset, uncertainty = page_clock_offset([(10.0, 5.0, 10.2), (20.0, 14.9, 20.02), (30.0, 25.0, 30.1)])

        self.assertAlmostEqual(offset, 20.01 - 14.9)
        self.assertAlmostEqual(uncertainty, 0.02)

    def test_saves_the_page_times_in_recorder_seconds_and_the_durations_in_seconds(self):
        record = diagnostics_record(self.RAW, 5.0, 0.01)

        self.assertEqual(record["long_tasks"], [[6.0, 0.25]])
        self.assertEqual(record["frame_gaps"], [[7.0, 0.31]])
        self.assertEqual(record["resources"], [[8.0, 8.12, "fetch", "game.example", "/api/events"]])
        self.assertEqual((record["clock_offset_s"], record["clock_round_trip_s"]), (5.0, 0.01))

    def test_collects_only_in_the_games_own_top_page(self):
        script = page_diagnostics_script("game.example")

        self.assertIn('location.hostname !== "game.example"', script)
        self.assertIn("window.top !== window", script)

    def stopped_run(self, directory, answer, **kwargs):
        """Step an environment that stops before the run ends; the page answers the diagnostics scripts by `answer`."""
        raw = dict(StepWiringTests.RAW, hud=dict(StepWiringTests.RAW["hud"], spareHits="NEXT HIT ENDS IT"))
        recorder = RunRecorder(Path(directory))
        recorder.start()
        env = StepWiringTests().env(stop_before_end=True, recorder=recorder, **kwargs)
        env._page.is_closed.return_value = False
        env._page.evaluate.side_effect = lambda script, *args: raw if script == OBSERVE_SCRIPT else answer(script)
        page = env._page
        _, _, _, truncated, info = env.step(0)
        meta = json.loads(Path(info["telemetry"]).with_suffix(".json").read_text(encoding="utf-8"))
        return env, page, truncated, meta

    def test_saves_the_page_entries_with_a_run_stopped_before_its_window_closes(self):
        def answer(script):
            return {PAGE_DIAGNOSTICS_DUMP_SCRIPT: self.RAW, PAGE_CLOCK_SCRIPT: 5000.0}.get(script)

        with tempfile.TemporaryDirectory() as directory:
            env, _, truncated, meta = self.stopped_run(directory, answer, page_diagnostics=True)

        self.assertTrue(truncated)
        self.assertIsNone(env._page)
        self.assertEqual(meta["page"]["long_tasks"][0][1], 0.25)
        self.assertEqual(meta["page"]["resources"][0][2:], ["fetch", "game.example", "/api/events"])

    def test_saves_the_run_without_page_entries_when_the_page_is_already_gone(self):
        def answer(script):
            if script in (PAGE_DIAGNOSTICS_DUMP_SCRIPT, PAGE_CLOCK_SCRIPT):
                raise PlaywrightError("Target page, context or browser has been closed")

        with tempfile.TemporaryDirectory() as directory:
            _, _, truncated, meta = self.stopped_run(directory, answer, page_diagnostics=True)

        self.assertTrue(truncated)
        self.assertNotIn("page", meta)

    def test_does_not_read_the_page_without_the_option(self):
        with tempfile.TemporaryDirectory() as directory:
            _, page, _, meta = self.stopped_run(directory, lambda script: None)

        scripts = [call.args[0] for call in page.evaluate.call_args_list]
        self.assertNotIn(PAGE_DIAGNOSTICS_DUMP_SCRIPT, scripts)
        self.assertNotIn("page", meta)


class HumanPacingTests(unittest.TestCase):
    def test_action_cooldown_delays_rapid_inputs_but_not_first_or_later_inputs(self):
        self.assertEqual(action_wait_seconds(None, 0.0, 0.35), 0.0)
        self.assertAlmostEqual(action_wait_seconds(1.0, 1.1, 0.35), 0.25)
        self.assertEqual(action_wait_seconds(1.0, 1.4, 0.35), 0.0)
        # A key timed within the step waits for its delay, or for the cooldown if that ends later.
        self.assertAlmostEqual(action_wait_seconds(1.0, 1.4, 0.35, 0.08), 0.08)
        self.assertAlmostEqual(action_wait_seconds(1.0, 1.1, 0.35, 0.08), 0.25)

    def test_a_planned_key_sequence_may_shorten_the_gap_but_not_below_the_floor(self):
        floor = config.MIN_KEY_GAP_MS / 1000.0
        self.assertEqual(key_gap_seconds(0.35), 0.35)
        self.assertAlmostEqual(key_gap_seconds(0.35, 0.12), 0.12)
        self.assertAlmostEqual(key_gap_seconds(0.35, 0.01), floor)
        self.assertEqual(key_gap_seconds(0.35, 1.0), 0.35)


class LargerViewTests(unittest.TestCase):
    def page(self, labels):
        page = mock.Mock()
        button = page.locator.return_value
        button.inner_text.side_effect = labels
        return page, button

    def test_clicks_larger_view_once_and_waits_for_the_compact_view_label(self):
        page, button = self.page(["\u2922 Larger view", "\u2922 Larger view", "\u2921 Compact view"])

        expand_view(page, timeout_s=1.0, poll_s=0.0)

        page.locator.assert_called_with(config.LARGER_VIEW_SELECTOR)
        button.click.assert_called_once()

    def test_leaves_a_page_already_in_larger_view_alone(self):
        page, button = self.page(["\u2921 Compact view"])

        expand_view(page, timeout_s=1.0, poll_s=0.0)

        button.click.assert_not_called()

    def test_raises_if_the_view_never_switches(self):
        page, button = self.page(None)
        button.inner_text.return_value = "Larger view"

        with self.assertRaises(BrowserSessionError):
            expand_view(page, timeout_s=0.05, poll_s=0.01)

    def test_hands_larger_view_to_the_environment_off_by_default(self):
        self.assertFalse(BrowserRacingEnv().larger_view)
        self.assertTrue(BrowserRacingEnv(larger_view=True).larger_view)


if __name__ == "__main__":
    unittest.main()
