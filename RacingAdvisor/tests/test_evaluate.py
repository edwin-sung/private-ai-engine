import contextlib
from dataclasses import replace
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from playwright.sync_api import Error as PlaywrightError

import config
from evaluate import (
    ADAPTIVE_FIELDS,
    FEED_RANGES_MS,
    FEED_WARMUP,
    LEG2_VAULT_ARMS_MS,
    LEG2_VAULT_FROM_KM,
    LEG2_FUZZY_RANGES_MS,
    LEG2_FUZZY_WARMUP,
    append_log,
    choose_feed_point,
    choose_leg2_vault_arm,
    choose_leg2_vault_fuzzy,
    feed_score,
    leg2_vault_reward,
    load_advisor_params,
    main,
    result_panel_text,
    with_feed_point,
    FEED_MANUAL_PRIOR,
    with_jump_timing,
    with_quick_cross_gap,
    with_quick_vault_gap,
    with_trail_timing,
    with_vault_strips,
)
from strategy import AdvisorParams, LaneView, StrategyAdvisor
from vision_utils import HudState


def load(saved):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "advisor-learning.csv"
        append_log(path, {"next_params_json": json.dumps(saved)}, ADAPTIVE_FIELDS)
        return load_advisor_params(path, adaptive=True)


class AdvisorParamsLoadingTests(unittest.TestCase):
    def test_restores_tuned_values_over_the_current_defaults_and_drops_stale_ones(self):
        params = load(
            {
                "strip_value": 4.6,
                "trail_min_s": 0.9,
                # Saved before the strip planner, when these two timings meant something else.
                "strip_switch_hold_s": 1.0,
                "strip_late_switch_s": 0.345,
                "strip_jump_point": 0.5,
                "strip_clear_s": 0.04,  # not tuned: the current default applies
            }
        )

        defaults = AdvisorParams()
        self.assertEqual((params.strip_value, params.trail_min_s), (4.6, 0.9))
        self.assertEqual(params.strip_switch_hold_s, defaults.strip_switch_hold_s)
        self.assertEqual(params.strip_late_switch_s, defaults.strip_late_switch_s)
        self.assertEqual(params.strip_clear_s, defaults.strip_clear_s)

    def test_keeps_restored_strip_timings_within_bounds(self):
        params = load({"strip_switch_hold_s": 0.9, "strip_late_switch_s": 0.12})

        self.assertEqual((params.strip_switch_hold_s, params.strip_late_switch_s), (0.5, 0.12))


class TrailTimingTests(unittest.TestCase):
    def test_leaves_the_params_alone_without_trail_timings(self):
        params = AdvisorParams()

        self.assertIs(with_trail_timing(params, None, None), params)

    def test_sets_the_given_trail_timings_within_bounds_and_keeps_the_tuned_values(self):
        tuned = AdvisorParams(strip_value=4.2)

        both = with_trail_timing(tuned, -0.05, 0.05)
        late_only = with_trail_timing(tuned, -5.0)
        margin_only = with_trail_timing(tuned, None, 5.0)

        self.assertEqual((both.strip_value, both.trail_late_switch_s, both.trail_rival_margin_s), (4.2, -0.05, 0.05))
        self.assertEqual((late_only.trail_late_switch_s, late_only.trail_rival_margin_s), (-0.10, None))
        self.assertEqual((margin_only.trail_late_switch_s, margin_only.trail_rival_margin_s), (None, 0.15))

    def test_quick_cross_gap_is_chosen_once_per_run_or_explicitly_fixed(self):
        params = AdvisorParams(quick_strip_keys=True)
        with mock.patch("evaluate.random.randint", side_effect=[101, 112]) as choose:
            first = with_quick_cross_gap(params, None)
            second = with_quick_cross_gap(first, None)
            fixed = with_quick_cross_gap(second, 10)
        self.assertEqual((first.quick_cross_gap_s, second.quick_cross_gap_s, fixed.quick_cross_gap_s), (0.101, 0.112, 0.01))
        self.assertEqual(choose.call_args_list, [mock.call(101, 112), mock.call(101, 112)])

    def test_quick_vault_arrow_gap_is_randomized_per_run(self):
        params = AdvisorParams(quick_strip_keys=True)
        with mock.patch("evaluate.random.randint", side_effect=[102, 112]) as choose:
            first = with_quick_vault_gap(params)
            second = with_quick_vault_gap(first)
        self.assertEqual((first.quick_vault_gap_s, second.quick_vault_gap_s), (0.102, 0.112))
        self.assertEqual(choose.call_args_list, [mock.call(102, 112), mock.call(102, 112)])


class JumpTimingTests(unittest.TestCase):
    def test_leaves_the_params_alone_without_jump_timings(self):
        params = AdvisorParams()

        self.assertIs(with_jump_timing(params, None), params)

    def test_sets_the_ground_long_length_within_bounds_and_keeps_the_tuned_values(self):
        tuned = AdvisorParams(strip_value=4.2)

        set_to = with_jump_timing(tuned, 34.0)

        self.assertEqual((set_to.strip_value, set_to.ground_long_px), (4.2, 34.0))
        self.assertEqual(with_jump_timing(tuned, 500.0).ground_long_px, 60.0)


class VaultStripTests(unittest.TestCase):
    def test_leaves_the_params_alone_without_a_strip_margin(self):
        params = AdvisorParams()

        self.assertIs(with_vault_strips(params, None), params)
        self.assertIsNone(params.vault_strip_margin_s)

    def test_sets_the_strip_margin_within_bounds_and_keeps_the_tuned_values(self):
        tuned = AdvisorParams(strip_value=4.2)

        set_to = with_vault_strips(tuned, 0.1)

        self.assertEqual((set_to.strip_value, set_to.vault_strip_margin_s), (4.2, 0.1))
        self.assertEqual(with_vault_strips(tuned, 5.0).vault_strip_margin_s, 0.5)


class OptionCheckTests(unittest.TestCase):
    def refused(self, *argv):
        """The exit code and message of `main` for a command line that is refused before any run starts."""
        errors = io.StringIO()
        with mock.patch.object(sys, "argv", ["evaluate.py", *argv]), contextlib.redirect_stderr(errors):
            code = main()
        return code, errors.getvalue()

    def test_prints_the_help_of_every_option(self):
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["evaluate.py", "--help"]), contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as exit:
                main()

        self.assertEqual(exit.exception.code, 0)
        self.assertIn('"+2% - clipped it"', " ".join(out.getvalue().split()))

    def test_refuses_the_ground_long_option_for_a_model(self):
        code, message = self.refused("model.zip", "--allow-live-runs", "--ground-long-px", "34")

        self.assertEqual(code, 2)
        self.assertIn("--ground-long-px requires --policy heuristic", message)

    def test_refuses_a_feed_loop_without_the_leg2_vault_planner(self):
        code, message = self.refused(
            "--policy", "heuristic", "--allow-live-runs", "--manual-vault", "--manual-trail-assist", "--telemetry",
            "--feed-loop",
        )

        self.assertEqual(code, 2)
        self.assertIn("--feed-loop requires --leg2-vault", message)

    def test_refuses_every_vault_and_double_car_option_in_autoplay(self):
        for flags in (
            ("--strip-vault",), ("--side-vault-s", "0.06"), ("--single-strip-vault",), ("--auto-double-trail",),
            ("--vault-strip-margin-s", "0.1"), ("--air-trail",), ("--quick-strip-keys",),
        ):
            for policy in (("--policy", "heuristic"), ("model.zip",)):
                with self.subTest(flags=flags, policy=policy):
                    code, message = self.refused(*policy, "--allow-live-runs", *flags)
                    self.assertEqual(code, 2)
                    self.assertIn(f"{flags[0]}: vaulting and the double-car trail are disabled in autoplay", message)

    def test_autoplay_plays_strips_and_trails_only_without_any_vaults(self):
        for extra in ([], ["--manual-vault", "--manual-trail-assist"]):
            with self.subTest(extra=extra), mock.patch("evaluate.StrategyAdvisor") as advisor_class:
                kwargs = self.env_kwargs(*extra)
            params = advisor_class.call_args.args[0]
            self.assertTrue(params.strip_trail_only and params.steady_lanes)
            self.assertFalse(params.vault or params.air_vault or params.manual_trail_assist)
            self.assertIsNone(params.strip_vault_from_km)
            self.assertEqual(kwargs["manual_trail_assist"], bool(extra))

    def test_leg2_vault_vaults_from_calais_with_fast_keys_and_needs_manual_assist_and_telemetry(self):
        code, message = self.refused("--policy", "heuristic", "--allow-live-runs", "--leg2-vault")
        self.assertEqual(code, 2)
        self.assertIn("--leg2-vault requires --manual-trail-assist and --telemetry", message)
        code, message = self.refused(
            "--policy", "heuristic", "--allow-live-runs", "--manual-vault", "--manual-trail-assist", "--telemetry",
            "--learn-leg2-vault",
        )
        self.assertEqual(code, 2)
        self.assertIn("--learn-leg2-vault requires --leg2-vault", message)
        with mock.patch("evaluate.StrategyAdvisor") as advisor_class:
            kwargs = self.env_kwargs("--manual-vault", "--manual-trail-assist", "--telemetry", "--leg2-vault")
        params = advisor_class.call_args.args[0]
        self.assertTrue(params.strip_trail_only)
        self.assertEqual(params.strip_vault_from_km, LEG2_VAULT_FROM_KM)
        self.assertTrue(kwargs["quick_strip_keys"])

    def test_early_post_strip_jump_is_heuristic_only_and_opt_in(self):
        code, message = self.refused("model.zip", "--allow-live-runs", "--early-post-strip-jump")
        self.assertEqual(code, 2)
        self.assertIn("--early-post-strip-jump requires --policy heuristic", message)
        with mock.patch("evaluate.StrategyAdvisor", wraps=StrategyAdvisor) as advisor:
            self.env_kwargs("--early-post-strip-jump")
        self.assertTrue(advisor.call_args.args[0].early_post_strip_jump)

    def test_refuses_page_diagnostics_without_telemetry_to_save_them_with(self):
        code, message = self.refused("--policy", "heuristic", "--allow-live-runs", "--page-diagnostics")

        self.assertEqual(code, 2)
        self.assertIn("--page-diagnostics needs --telemetry", message)

    def test_manual_trail_assist_requires_visible_manual_vault_heuristic(self):
        for options in (
            ("--policy", "heuristic"),
            ("--policy", "heuristic", "--manual-vault", "--headless"),
            ("--policy", "model", "--manual-vault"),
        ):
            with self.subTest(options=options):
                code, message = self.refused("--allow-live-runs", "--manual-trail-assist", *options)
                self.assertEqual(code, 2)
                self.assertIn("--manual-trail-assist requires", message)

    def test_quick_trail_crossing_requires_manual_assist_and_telemetry(self):
        code, message = self.refused(
            "--allow-live-runs", "--policy", "heuristic", "--manual-vault",
            "--manual-trail-assist", "--quick-trail-crossing",
        )
        self.assertEqual(code, 2)
        self.assertIn("--quick-trail-crossing requires", message)

    def test_quick_trail_crossing_enables_fast_input_without_automatic_vaults(self):
        with mock.patch("evaluate.StrategyAdvisor", wraps=StrategyAdvisor) as advisor:
            kwargs = self.env_kwargs(
                "--manual-vault", "--manual-trail-assist", "--telemetry", "--quick-trail-crossing",
                "--quick-cross-gap-ms", "107",
            )
        self.assertTrue(kwargs["quick_strip_keys"])
        self.assertTrue(advisor.call_args.args[0].quick_trail_crossing)
        self.assertFalse(advisor.call_args.args[0].quick_strip_keys)

    def test_quick_cross_gap_requires_the_experiment_and_valid_bounds(self):
        for options in (
            ("--quick-cross-gap-ms", "10"),
            ("--manual-vault", "--manual-trail-assist", "--telemetry", "--quick-trail-crossing",
             "--quick-cross-gap-ms", "4"),
        ):
            with self.subTest(options=options):
                code, message = self.refused("--allow-live-runs", "--policy", "heuristic", *options)
                self.assertEqual(code, 2)
                self.assertIn("--quick-cross-gap-ms requires", message)

    def test_refuses_a_negative_hard_stop(self):
        code, message = self.refused("--policy", "heuristic", "--allow-live-runs", "--hard-stop-s", "-1")

        self.assertEqual(code, 2)
        self.assertIn("--hard-stop-s must be zero (off) or greater", message)

    def test_refuses_a_negative_standstill_stop(self):
        code, message = self.refused(
            "--policy", "heuristic", "--allow-live-runs", "--stop-before-standstill-s", "-0.5"
        )

        self.assertEqual(code, 2)
        self.assertIn("--stop-before-standstill-s must be zero (off) or greater", message)

    def env_kwargs(self, *extra):
        """What `main` builds the environment with, for a live heuristic run that is never started."""
        with mock.patch("evaluate.BrowserRacingEnv") as env_class:
            env_class.return_value.reset.side_effect = RuntimeError("no run is started in this test")
            argv = ["evaluate.py", "--policy", "heuristic", "--allow-live-runs", *extra]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    main()
        return env_class.call_args.kwargs

    def test_hands_the_hard_stop_to_the_environment_on_by_default(self):
        cases = (([], config.HARD_STOP_RUN_TIME_S), (["--hard-stop-s", "120"], 120.0), (["--hard-stop-s", "0"], 0.0))
        for extra, expected in cases:
            self.assertEqual(self.env_kwargs(*extra)["hard_stop_s"], expected)

    def test_hands_the_standstill_stop_to_the_environment_off_by_default(self):
        for extra, expected in (([], 0.0), (["--stop-before-standstill-s", "0.5"], 0.5)):
            self.assertEqual(self.env_kwargs(*extra)["stop_before_standstill_s"], expected)

    def test_a_feed_loop_may_drive_on_after_a_failure_and_stop_only_near_a_standstill(self):
        kwargs = self.env_kwargs(
            "--manual-vault", "--manual-trail-assist", "--telemetry", "--leg2-vault", "--feed-loop",
            "--stop-before-standstill-s", "0.5",
        )

        self.assertEqual(
            (kwargs["stop_on_hit"], kwargs["stop_on_missed_strip"], kwargs["stop_on_strip_warning"]),
            (False, False, False),
        )
        self.assertEqual(kwargs["stop_before_standstill_s"], 0.5)

    def test_hands_manual_vaults_to_the_environment_off_by_default(self):
        for extra, expected in (([], False), (["--manual-vault"], True)):
            self.assertEqual(self.env_kwargs(*extra)["manual_vault"], expected)

    def test_larger_view_is_opt_in_and_switches_the_capture_geometry(self):
        self.addCleanup(config.use_view, larger=False)
        self.assertFalse(self.env_kwargs()["larger_view"])
        self.assertEqual(config.VIEWPORT, {"width": 1440, "height": 900})

        self.assertTrue(self.env_kwargs("--larger-view")["larger_view"])
        self.assertIsNone(config.VIEWPORT)

        code, message = self.refused("--policy", "heuristic", "--allow-live-runs", "--larger-view", "--headless")
        self.assertEqual(code, 2)
        self.assertIn("--larger-view needs a visible browser", message)

    def test_manual_opening_requires_a_visible_heuristic_and_is_opt_in(self):
        for extra in (("model.zip", "--allow-live-runs", "--manual-start"),
                      ("--policy", "heuristic", "--allow-live-runs", "--manual-start", "--headless")):
            code, message = self.refused(*extra)
            self.assertEqual(code, 2)
            self.assertIn("--manual-start needs a visible browser and --policy heuristic", message)
        self.assertFalse(self.env_kwargs()["manual_start"])
        self.assertTrue(self.env_kwargs("--manual-start")["manual_start"])

    def test_manual_opening_does_not_consult_the_advisor_until_handover(self):
        finished = {"outcome": "hit", "finished": False, "distance_km": 10.0, "run_time_s": 12.0}
        with (
            mock.patch("evaluate.BrowserRacingEnv") as env_class,
            mock.patch("evaluate.StrategyAdvisor.act", return_value=3) as act,
            mock.patch("evaluate.append_log"),
            mock.patch.object(
                sys, "argv",
                ["evaluate.py", "--policy", "heuristic", "--allow-live-runs", "--manual-start"],
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            env = env_class.return_value
            env.reset.return_value = (None, {})
            env.last_lane_view, env.hud_state, env.recorder = LaneView.empty(), HudState(), None
            env.handover_ready.side_effect = [False, False, True]
            env.step.side_effect = [
                (None, 0.0, False, False, {}),
                (None, 0.0, False, False, {}),
                (None, 0.0, False, True, finished),
            ]
            self.assertEqual(main(), 0)
            self.assertEqual([call.args[0] for call in env.step.call_args_list], [0, 0, 3])
            self.assertEqual(act.call_count, 1)

    def finished_batch(self, *extra):
        """The environment and printed output of a three-run batch whose every run finishes."""
        finished = {"outcome": "finished", "finished": True, "distance_km": 1480.0, "run_time_s": 132.5}
        out = io.StringIO()
        with mock.patch("evaluate.BrowserRacingEnv") as env_class, mock.patch("evaluate.append_log"):
            env = env_class.return_value
            env.reset.return_value = (None, {})
            env.step.return_value = (None, 0.0, True, False, finished)
            env.last_lane_view, env.hud_state, env.recorder = LaneView.empty(), HudState(), None
            argv = ["evaluate.py", "--policy", "heuristic", "--allow-live-runs", "--runs", "3", *extra]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
                self.assertEqual(main(), 0)
        return env, out.getvalue()

    def test_keeps_the_browser_open_after_a_finish_and_starts_no_more_runs_only_when_asked_to(self):
        env, out = self.finished_batch("--keep-open-on-finish")

        self.assertEqual(env.reset.call_count, 1)
        env.wait_until_closed.assert_called_once()
        self.assertIn("the browser stays open until its window is closed", out)
        self.assertIn("Best finish time: 132.5 s", out)

        env, _ = self.finished_batch()

        self.assertEqual(env.reset.call_count, 3)
        env.wait_until_closed.assert_not_called()

    def test_hands_each_setback_stop_to_the_environment_only_when_asked_to(self):
        names = {
            "--stop-on-hit": "stop_on_hit",
            "--stop-on-missed-strip": "stop_on_missed_strip",
            "--stop-on-strip-warning": "stop_on_strip_warning",
        }
        off = dict.fromkeys(names.values(), False)
        kwargs = self.env_kwargs()
        self.assertEqual({name: kwargs[name] for name in off}, off)
        for flag, name in names.items():
            kwargs = self.env_kwargs(flag)
            self.assertEqual({other: kwargs[other] for other in off}, {**off, name: True})

    def test_logs_a_five_millisecond_trail_switch_without_rounding(self):
        finished = {"outcome": "hit", "finished": False, "distance_km": 10.0, "run_time_s": 12.0}
        argv = [
            "evaluate.py", "--policy", "heuristic", "--allow-live-runs", "--trail-late-switch-s", "0.005",
        ]
        with (
            mock.patch("evaluate.BrowserRacingEnv") as env_class,
            mock.patch("evaluate.append_log") as append,
            mock.patch.object(sys, "argv", argv),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            env = env_class.return_value
            env.reset.return_value = (None, {})
            env.step.return_value = (None, 0.0, False, True, finished)
            env.last_lane_view, env.hud_state, env.recorder = LaneView.empty(), HudState(), None
            self.assertEqual(main(), 0)
        models = [call.args[1]["model"] for call in append.call_args_list if "model" in call.args[1]]
        self.assertTrue(models)
        self.assertTrue(all("+trail-late+0.005" in model for model in models))

    def test_hands_the_lane_options_to_the_advisor_within_bounds_only_when_asked_to(self):
        cases = (
            ([], (None, 1, False)),
            (["--ahead-cone-cost", "0.5", "--trail-reach-lanes", "2", "--trail-cone-jump"], (0.5, 2, True)),
            (["--ahead-cone-cost", "9"], (1.5, 1, False)),
        )
        for extra, expected in cases:
            with mock.patch("evaluate.StrategyAdvisor") as advisor_class:
                self.env_kwargs(*extra)

            params = advisor_class.call_args.args[0]
            self.assertEqual((params.ahead_cone_cost, params.trail_reach_lanes, params.trail_cone_jump), expected)

    def test_refuses_the_lane_options_for_a_model(self):
        for flags in (("--ahead-cone-cost", "0.5"), ("--trail-reach-lanes", "2"), ("--trail-cone-jump",)):
            code, message = self.refused("model.zip", "--allow-live-runs", *flags)

            self.assertEqual(code, 2)
            self.assertIn(
                "--ahead-cone-cost, --trail-reach-lanes and --trail-cone-jump require --policy heuristic", message
            )

    def test_hands_steady_lanes_to_the_advisor_only_when_asked_and_rejects_it_for_a_model(self):
        # Autoplay always keeps to steady lanes now; the option is still accepted.
        for flags in ([], ["--steady-lanes"]):
            with mock.patch("evaluate.StrategyAdvisor") as advisor_class:
                self.env_kwargs(*flags)
            self.assertTrue(advisor_class.call_args.args[0].steady_lanes)
        code, message = self.refused("model.zip", "--allow-live-runs", "--steady-lanes")
        self.assertEqual(code, 2)
        self.assertIn("--steady-lanes requires --policy heuristic", message)

    def test_hands_the_escape_options_to_the_advisor_within_bounds_only_when_asked_to(self):
        cases = (
            ([], (None, False, False)),
            (["--strip-jump-commit-s", "0.3", "--cornered-exit", "--trail-stay-jump"], (0.3, True, True)),
            (["--strip-jump-commit-s", "9"], (0.5, False, False)),
        )
        for extra, expected in cases:
            with mock.patch("evaluate.StrategyAdvisor") as advisor_class:
                self.env_kwargs(*extra)

            params = advisor_class.call_args.args[0]
            self.assertEqual((params.strip_jump_commit_s, params.cornered_exit, params.trail_stay_jump), expected)

    def test_refuses_the_escape_options_for_a_model(self):
        for flags in (("--strip-jump-commit-s", "0.3"), ("--cornered-exit",), ("--trail-stay-jump",)):
            code, message = self.refused("model.zip", "--allow-live-runs", *flags)

            self.assertEqual(code, 2)
            self.assertIn(
                "--strip-jump-commit-s, --cornered-exit and --trail-stay-jump require --policy heuristic", message
            )


class Leg2VaultLearningTests(unittest.TestCase):
    @staticmethod
    def row(arm, reward):
        return {"arm_ms": str(arm), "reward": "" if reward is None else str(reward)}

    def test_tries_every_arm_before_trusting_any(self):
        rows = [self.row(arm, 8.0) for arm in LEG2_VAULT_ARMS_MS for _ in range(2)]
        rows += [self.row(LEG2_VAULT_ARMS_MS[0], 8.0), self.row(LEG2_VAULT_ARMS_MS[1], None)]
        self.assertEqual(choose_leg2_vault_arm(rows), LEG2_VAULT_ARMS_MS[1])

    def test_then_prefers_the_arm_with_the_best_leg2_charge(self):
        best = LEG2_VAULT_ARMS_MS[2]
        rows = [self.row(arm, 9.5 if arm == best else 6.0) for arm in LEG2_VAULT_ARMS_MS for _ in range(30)]
        self.assertEqual(choose_leg2_vault_arm(rows), best)

    @staticmethod
    def fuzzy_row(point, reward, vaults=1):
        return {**{name: str(value) for name, value in point.items()}, "reward": str(reward), "vaults": str(vaults)}

    def test_fuzzy_search_samples_uniformly_until_enough_runs_have_vaulted(self):
        centre = {name: low for name, (low, high) in LEG2_FUZZY_RANGES_MS.items()}
        rows = [self.fuzzy_row(centre, 12.0)] * (LEG2_FUZZY_WARMUP - 1)
        rows += [self.fuzzy_row(centre, 12.0, vaults=0)] * 50
        rng = random.Random(1)
        points = [choose_leg2_vault_fuzzy(rows, rng) for _ in range(200)]
        for name, (low, high) in LEG2_FUZZY_RANGES_MS.items():
            values = [point[name] for point in points]
            self.assertTrue(all(low <= value <= high for value in values))
            self.assertGreater(sum(value > (low + high) / 2 for value in values), 60)

    def test_fuzzy_search_then_mostly_samples_near_the_best_vaulting_runs(self):
        best = {name: round(low + 0.8 * (high - low)) for name, (low, high) in LEG2_FUZZY_RANGES_MS.items()}
        worst = {name: low for name, (low, high) in LEG2_FUZZY_RANGES_MS.items()}
        rows = [self.fuzzy_row(best, 12.0)] * 5 + [self.fuzzy_row(worst, 0.0)] * LEG2_FUZZY_WARMUP
        rng = random.Random(2)
        points = [choose_leg2_vault_fuzzy(rows, rng) for _ in range(300)]
        name, (low, high) = "arm_ms", LEG2_FUZZY_RANGES_MS["arm_ms"]
        near = sum(abs(point[name] - best[name]) <= 0.3 * (high - low) for point in points)
        self.assertGreater(near, 0.6 * len(points))

    def test_rewards_leg2_charge_scores_a_leg2_crash_zero_and_ignores_runs_short_of_leg2(self):
        self.assertEqual(leg2_vault_reward(True, 7.4), 7.4)
        self.assertEqual(leg2_vault_reward(True, None), 0.0)
        self.assertIsNone(leg2_vault_reward(False, None))


class FeedLoopTests(unittest.TestCase):
    def test_scores_a_finish_above_any_distance_and_faster_finishes_higher(self):
        self.assertEqual(feed_score(1196.0, 72.0, False), 1196.0)
        self.assertEqual(feed_score(900.0, 60.0, False, 40.0), 920.0)
        self.assertEqual(feed_score(1480.0, 133.0, True, 5.0), 1610.0)
        self.assertEqual(feed_score(None, 5.3, False), 0.0)
        self.assertGreater(feed_score(1480.0, 133.9, True), 1480.0)
        self.assertAlmostEqual(feed_score(1480.0, 133.5, True) - feed_score(1480.0, 134.5, True), 10.0)

    def test_ranks_runs_stopped_near_the_line_by_their_late_charge_and_never_above_a_finish(self):
        # Runs alive at 124.5 s all stop within a few km of the line; the charge left then decides their pace.
        self.assertEqual(feed_score(1478.0, 134.0, False, 0.0, late_charge_pct=12.0), 1490.0)
        self.assertGreater(
            feed_score(1477.0, 134.0, False, 0.0, late_charge_pct=14.0),
            feed_score(1479.0, 134.0, False, 0.0, late_charge_pct=6.0),
        )
        self.assertGreater(feed_score(1480.0, 133.98, True), feed_score(1479.0, 134.0, False, 0.0, 100.0))

    def test_samples_within_range_with_the_minimum_lead_no_more_than_the_strip_lead(self):
        rng = random.Random(3)
        self.assertLess(FEED_RANGES_MS["vault_min_lead_ms"][0], 0)
        for _ in range(300):
            point = choose_feed_point([], rng)
            for name, (low, high) in FEED_RANGES_MS.items():
                self.assertTrue(low <= point[name] <= high, name)
            self.assertLessEqual(point["min_jump_lead_ms"], point["strip_jump_lead_ms"])

    def test_then_mostly_samples_near_the_best_runs(self):
        best = {name: round(low + 0.8 * (high - low)) for name, (low, high) in FEED_RANGES_MS.items()}
        worst = {name: low for name, (low, high) in FEED_RANGES_MS.items()}
        rows = [{**{k: str(v) for k, v in best.items()}, "score": "1300"}] * 5 + [
            {**{k: str(v) for k, v in worst.items()}, "score": "10"}
        ] * FEED_WARMUP
        rng = random.Random(4)
        points = [choose_feed_point(rows, rng) for _ in range(300)]
        low, high = FEED_RANGES_MS["jump_rise_ms"]
        near = sum(abs(point["jump_rise_ms"] - best["jump_rise_ms"]) <= 0.3 * (high - low) for point in points)
        self.assertGreater(near, 0.6 * len(points))

    def test_applies_the_timing_and_turns_second_leg_vaults_on_or_off(self):
        point = choose_feed_point([], random.Random(5))
        on = with_feed_point(AdvisorParams(), {**point, "vault": 80})
        off = with_feed_point(replace(AdvisorParams(), strip_vault_from_km=LEG2_VAULT_FROM_KM), {**point, "vault": 20})

        self.assertAlmostEqual(on.jump_rise_s, point["jump_rise_ms"] / 1000.0)
        self.assertAlmostEqual(on.strip_clear_s, point["strip_clear_ms"] / 1000.0)
        self.assertAlmostEqual(on.strip_vault_strip_clear_s, point["vault_strip_clear_ms"] / 1000.0)
        self.assertLessEqual(on.strip_clear_s, 0.16)
        self.assertAlmostEqual(off.enter_lane_s, point["enter_lane_ms"] / 1000.0)
        self.assertAlmostEqual(on.strip_trail_exit_lead_s, point["strip_trail_exit_lead_ms"] / 1000.0)
        self.assertAlmostEqual(on.early_trail_value, point["early_trail_value_pct"] / 100.0)
        self.assertEqual(with_feed_point(AdvisorParams(), {**point, "trail_reach_two": 70}).trail_reach_lanes, 2)
        self.assertEqual(with_feed_point(AdvisorParams(), {**point, "trail_reach_two": 30}).trail_reach_lanes, 1)
        self.assertEqual(on.strip_vault_from_km, LEG2_VAULT_FROM_KM)
        self.assertAlmostEqual(on.auto_vault_gap_s, point["vault_arm_ms"] / 1000.0)
        self.assertIsNone(off.strip_vault_from_km)

    def test_warm_up_samples_mostly_near_the_manual_runs(self):
        rng = random.Random(7)
        points = [choose_feed_point([], rng) for _ in range(400)]
        arms = sorted(point["vault_arm_ms"] for point in points)
        min_leads = sorted(point["vault_min_lead_ms"] for point in points)
        strip_exit_leads = sorted(point["strip_trail_exit_lead_ms"] for point in points)

        self.assertLess(abs(arms[len(arms) // 2] - FEED_MANUAL_PRIOR["vault_arm_ms"]), 30)
        self.assertLess(abs(min_leads[len(min_leads) // 2] - FEED_MANUAL_PRIOR["vault_min_lead_ms"]), 30)
        self.assertLess(abs(strip_exit_leads[len(strip_exit_leads) // 2] - 460), 50)
        self.assertFalse(any(point["opening_vault"] >= 50 or point["vault"] >= 50 for point in points))
        self.assertTrue(all(60 <= point["enter_lane_ms"] <= 80 for point in points))
        self.assertTrue(all(70 <= point["strip_jump_lead_ms"] <= 115 for point in points))
        self.assertTrue(all(point["trail_reach_two"] < 50 for point in points))

    def test_second_leg_vaults_bring_the_double_car_trail_and_its_jump_lead(self):
        point = choose_feed_point([], random.Random(8))
        on = with_feed_point(AdvisorParams(), {**point, "vault": 80, "trail_jump_lead_ms": 40})
        off = with_feed_point(AdvisorParams(), {**point, "vault": 20})

        self.assertTrue(on.auto_double_trail)
        self.assertIsNotNone(on.strip_vault_pair_gap_s)
        self.assertAlmostEqual(on.auto_trail_jump_lead_s, 0.04)
        self.assertFalse(off.auto_double_trail)

    def test_turns_opening_vaults_on_or_off_independently_of_second_leg_vaults(self):
        point = choose_feed_point([], random.Random(6))
        opening = with_feed_point(AdvisorParams(), {**point, "vault": 20, "opening_vault": 80})
        neither = with_feed_point(
            replace(AdvisorParams(), strip_vault_opening_km=30.0), {**point, "vault": 20, "opening_vault": 20}
        )

        self.assertIsNotNone(opening.strip_vault_opening_km)
        self.assertIsNone(opening.strip_vault_from_km)
        self.assertAlmostEqual(opening.auto_vault_gap_s, point["vault_arm_ms"] / 1000.0)
        self.assertIsNone(neither.strip_vault_opening_km)


class ResultPanelTextTests(unittest.TestCase):
    def test_reads_the_text_from_a_fresh_observation(self):
        env = SimpleNamespace(observe=lambda: (SimpleNamespace(result_text="PANEL TEXT"), None))

        self.assertEqual(result_panel_text(env), "PANEL TEXT")

    def test_gives_none_instead_of_raising_when_the_page_is_gone_or_was_never_opened(self):
        for error in (PlaywrightError("Target page, context or browser has been closed"), RuntimeError("not open")):
            def observe(error=error):
                raise error

            self.assertIsNone(result_panel_text(SimpleNamespace(observe=observe)))


if __name__ == "__main__":
    unittest.main()
