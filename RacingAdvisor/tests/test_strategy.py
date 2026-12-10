import math
import unittest
from unittest import mock
from dataclasses import replace

import numpy as np

import config
from browser_env import key_gap_seconds
from strategy import (
    AdvisorParams,
    JUMP,
    LANE_FEATURE_COUNT,
    MOVE_DOWN,
    MOVE_UP,
    PLAYER_LENGTH_PX,
    STAY,
    DrivingMetrics,
    LaneSummary,
    LaneView,
    ObstacleTracker,
    PlayerLaneTracker,
    ScrollEstimator,
    StrategyAdvisor,
    StrategyShaper,
    adapt_advisor_params,
    air_time_s,
    best_shift,
    bound_advisor_params,
    build_lane_view,
    classify_cells,
    detect_dividers,
    lane_bands,
    time_to,
)
from vision_utils import HudState

CANVAS_HEIGHT = 396.0
CAPTURE_HEIGHT, CAPTURE_WIDTH = 96, 256
DIVIDERS = (251.5, 317.5)
# Measured colours of the track canvas: cone, drafting trail, charge strip and drop shadow.
CONE = (231, 133, 50, 255)
TRAIL = (119, 221, 255, 45)
STRIP = (74, 222, 128, 255)
CHARGE_TEXT = (71, 183, 119, 236)  # brightest "+N% CHARGE" text floating above the car after a pickup
SHADOW = (0, 0, 0, 75)
STRIP_ICON = (160, 192, 176, 160)  # pale "+" drawn on a strip
MARKER = (240, 106, 102, 200)  # red warning marker drawn above an obstacle in the player's lane
EMPTY = (0, 0, 0, 0)
# Capture columns of the lookahead zones for the default LANE_CAPTURE_X and LOOKAHEAD_EDGES.
NEAR, MID, FAR, PLAYER = (50, 80), (100, 140), (170, 210), (10, 30)
PLAYER_FRONT = 39  # capture column of the front of the player's car


def paint(rgba, lane, columns, color):
    top, bottom = lane_bands(DIVIDERS, CANVAS_HEIGHT, CAPTURE_HEIGHT)[lane]
    rgba[top + 4 : bottom - 2, columns[0] : columns[1]] = color


def divider_rows():
    rows = np.zeros(int(CANVAS_HEIGHT), dtype=np.float32)
    for row in (251, 252, 317, 318):
        rows[row] = 100
    return rows


def lane(
    obstacle=(0.0, 0.0, 0.0),
    strip=(0.0, 0.0, 0.0),
    trail=0.0,
    obstacle_proximity=0.0,
    gap=None,
    strip_gap=None,
    strip_here=0.0,
    trail_here=0.0,
    obstacle_here=0.0,
    length=0.0,
    behind=(),
    strip_length=0.0,
):
    return LaneSummary(
        obstacle=obstacle,
        strip=strip,
        trail=trail,
        obstacle_proximity=obstacle_proximity,
        obstacle_gap=gap,
        strip_gap=strip_gap,
        strip_here=strip_here,
        trail_here=trail_here,
        obstacle_here=obstacle_here,
        obstacle_length=length,
        obstacles=(((gap, length),) if gap is not None else ()) + tuple(behind),
        strip_length=strip_length,
    )


SCROLL = 100.0  # capture px/s in advisor tests, so a gap of 100 px is one second away
GAME_SCROLL = 160.0  # scroll speed measured in the game


def view(lanes, player=1, scroll=SCROLL):
    return LaneView(lanes=tuple(lanes), player_lane=player, geometry_ok=True, dividers=DIVIDERS, scroll_px_s=scroll)


CLEAR = lane()


def send_time(advisor, keys, now):
    """When the environment sends the key the advisor chose at `now`: its press delay after the look, and no
    sooner after the previous key in `keys` than the gap the advisor asked for (the key cooldown by default)."""
    gap = key_gap_seconds(advisor.params.key_cooldown_s, advisor.key_gap_s)
    return max(now + advisor.press_delay_s, keys[-1][1] + gap if keys else now)


def drive(advisor, lanes, player, looks, start=1.0, step=0.1, scroll=GAME_SCROLL):
    """Drive the advisor along a scripted road and return the keys it sends as (action, send time, key gap asked
    for).

    `lanes` gives, per lane, obstacles and strips as (when its front reaches the front of the car, length in
    px). Obstacles nearer than 20 px are not looked for, as in the game, and the car's lane follows its keys.
    """
    keys: list[tuple[int, float, float | None]] = []
    for tick in range(looks):
        now = start + step * tick
        summaries = []
        for obstacles, strips in lanes:
            seen = sorted((scroll * (at - now), length) for at, length in obstacles if scroll * (at - now) >= 20)
            ahead = [(scroll * (at - now), length) for at, length in sorted(strips) if at >= now]
            here = any(at < now and scroll * (now - at) < length for at, length in strips)
            kwargs = {"strip_here": 1.0 if here else 0.0}
            if seen:
                kwargs.update(obstacle=(1.0, 0.0, 0.0), gap=seen[0][0], length=seen[0][1], behind=tuple(seen[1:]))
            if ahead:
                kwargs.update(strip=(0.0, 1.0, 0.0), strip_gap=ahead[0][0], strip_length=ahead[0][1])
            summaries.append(lane(**kwargs))
        action = advisor.act(view(summaries, player=player, scroll=scroll), None, now)
        if action != STAY:
            keys.append((action, send_time(advisor, keys, now), advisor.key_gap_s))
            player += {MOVE_UP: -1, MOVE_DOWN: 1}.get(action, 0)
    return keys


def leave_rival_trail(params, rival_at, strip_at, first=1.2, looks=12):
    """The first key (action, send time) of an advisor drafting a rival car in the middle lane that reaches the car at
    `rival_at`, with a strip in the lane above reaching it at `strip_at`; looks 0.1 s apart from `first`."""
    advisor = StrategyAdvisor(params)
    for tick in range(looks):
        now = first + 0.1 * tick
        rival = lane(
            obstacle=(1.0, 0.0, 0.0), trail=1.0, trail_here=1.0, gap=0.8 * GAME_SCROLL * (rival_at - now), length=40
        )
        strip = lane(strip=(1.0, 0.0, 0.0), strip_gap=GAME_SCROLL * (strip_at - now), strip_length=17)
        state = HudState(distance_km=100.0, route_km=1480.0, drafting=True)
        action = advisor.act(view([strip, rival, CLEAR], player=1, scroll=GAME_SCROLL), state, now)
        if action != STAY:
            return action, send_time(advisor, [], now)
    return STAY, None


def draft_over_cone(params, rival_at, side_cones=(), cone_at=1.6, looks=20):
    """The keys (action, send time, note, key gap asked for) of an advisor drafting a rival car in the middle lane
    that reaches the car at `rival_at`, with a cone in its trail reaching the car at `cone_at` and cones in the side
    lanes as (lane, when it reaches the car); looks 0.1 s apart from 1.0 s, the car's lane following its keys."""
    advisor = StrategyAdvisor(params)
    sent, player = [], 1
    for tick in range(looks):
        now = 1.0 + 0.1 * tick
        ahead = sorted(
            (gap, length)
            for gap, length in ((GAME_SCROLL * (cone_at - now), 7), (0.8 * GAME_SCROLL * (rival_at - now), 28))
            if gap >= 20
        )
        trail = lane(trail=1.0, trail_here=1.0)
        if ahead:
            trail = lane(
                obstacle=(1.0, 0.0, 0.0),
                trail=1.0,
                trail_here=1.0,
                gap=ahead[0][0],
                length=ahead[0][1],
                behind=tuple(ahead[1:]),
            )
        sides = {0: CLEAR, 2: CLEAR}
        for index, at in side_cones:
            if GAME_SCROLL * (at - now) >= 20:
                sides[index] = lane(obstacle=(1.0, 0.0, 0.0), gap=GAME_SCROLL * (at - now), length=7)
        state = HudState(distance_km=100.0, route_km=1480.0, drafting=player == 1)
        action = advisor.act(view([sides[0], trail, sides[2]], player=player, scroll=GAME_SCROLL), state, now)
        if action != STAY:
            sent.append((action, send_time(advisor, sent, now), advisor.note, advisor.key_gap_s))
            player += {MOVE_UP: -1, MOVE_DOWN: 1}.get(action, 0)
    return sent


class ClassificationTests(unittest.TestCase):
    def test_classes_are_separated_by_colour_and_alpha(self):
        pixels = np.array([[CONE, TRAIL, STRIP, SHADOW]], dtype=np.uint8)

        masks = classify_cells(pixels)

        self.assertEqual(masks.obstacle.tolist(), [[True, False, False, False]])
        self.assertEqual(masks.trail.tolist(), [[False, True, False, False]])
        self.assertEqual(masks.strip.tolist(), [[False, False, True, False]])
        self.assertEqual(masks.shadow.tolist(), [[False, False, False, True]])

    def test_charge_text_over_the_car_is_not_a_strip(self):
        masks = classify_cells(np.array([[STRIP, EMPTY, EMPTY, EMPTY, CHARGE_TEXT]], dtype=np.uint8))

        self.assertEqual(masks.strip.tolist(), [[True, False, False, False, False]])

    def test_strip_icon_is_part_of_the_strip_but_the_same_colour_elsewhere_is_an_obstacle(self):
        pixels = np.array([[STRIP, STRIP_ICON, EMPTY, EMPTY, EMPTY, EMPTY, STRIP_ICON]], dtype=np.uint8)

        masks = classify_cells(pixels)

        self.assertTrue(masks.strip[0, 1])
        self.assertFalse(masks.obstacle[0, 1])
        self.assertTrue(masks.obstacle[0, 6])

    def test_narrow_red_warning_marker_is_not_an_obstacle_but_a_wide_red_car_is(self):
        pixels = np.zeros((2, 40, 4), dtype=np.uint8)
        pixels[0, 2:6] = MARKER
        pixels[1, 10:30] = MARKER

        masks = classify_cells(pixels)

        self.assertTrue(masks.marker[0, 2:6].all())
        self.assertFalse(masks.obstacle[0].any())
        self.assertTrue(masks.obstacle[1, 10:30].all())


class DividerTests(unittest.TestCase):
    def test_finds_the_two_divider_rows(self):
        self.assertEqual(detect_dividers(divider_rows(), row_samples=100), DIVIDERS)

    def test_rejects_missing_or_implausible_dividers(self):
        self.assertIsNone(detect_dividers(np.zeros(396, dtype=np.float32), row_samples=100))
        self.assertIsNone(detect_dividers(None, row_samples=0))
        close = np.zeros(396, dtype=np.float32)
        close[[250, 255]] = 100
        self.assertIsNone(detect_dividers(close, row_samples=100))


class LargerViewGeometryTests(unittest.TestCase):
    def tearDown(self):
        config.use_view(larger=False)

    def columns(self):
        from strategy import _columns

        width = config.LANE_CAPTURE_SIZE[0]
        player = tuple(_columns(x, width) for x in config.PLAYER_ZONE_X)
        edges = tuple(_columns(x, width) for x in config.LOOKAHEAD_EDGES)
        return width, player, edges, _columns(config.TEXT_CLEAR_X, width), config.WARNING_TEXT_MAX_COL

    def test_larger_view_keeps_the_car_columns_and_road_per_column_and_widens_the_lookahead(self):
        width, player, edges, text_clear, warning_col = self.columns()
        config.use_view(larger=True)
        wide, wide_player, wide_edges, wide_text_clear, wide_warning_col = self.columns()

        self.assertEqual(config.VIEWPORT, None)
        for compact, larger in zip(player + edges[:-1] + (text_clear, warning_col),
                                   wide_player + wide_edges[:-1] + (wide_text_clear, wide_warning_col)):
            self.assertLessEqual(abs(compact - larger), 1)
        self.assertEqual(wide_edges[-1], wide)
        # Larger view shows about 2027 world units of road to compact's 1374: 1.5x the columns at the same scale.
        self.assertGreater(wide, width * 1.5)

    def test_larger_view_scans_no_more_background_pixels_for_dividers_than_compact(self):
        compact = (1374 // config.DIVIDER_SAMPLE_STRIDE) * 396
        config.use_view(larger=True)

        self.assertLessEqual((2534 // config.DIVIDER_SAMPLE_STRIDE) * 991, compact)

    def test_compact_view_is_restored(self):
        before = self.columns()
        config.use_view(larger=True)
        config.use_view(larger=False)

        self.assertEqual(self.columns(), before)
        self.assertEqual(config.VIEWPORT, {"width": 1440, "height": 900})


class LaneViewTests(unittest.TestCase):
    def capture(self):
        rgba = np.zeros((CAPTURE_HEIGHT, CAPTURE_WIDTH, 4), dtype=np.uint8)
        paint(rgba, 1, PLAYER, SHADOW)
        paint(rgba, 0, NEAR, CONE)
        paint(rgba, 2, FAR, STRIP)
        paint(rgba, 1, MID, TRAIL)
        return rgba

    def test_places_entities_in_their_lane_and_zone(self):
        result = build_lane_view(self.capture(), divider_rows(), 100, CANVAS_HEIGHT)

        self.assertTrue(result.geometry_ok)
        self.assertEqual(result.player_lane, 1)
        self.assertEqual(result.lanes[0].obstacle[0], 1.0)
        self.assertEqual(result.lanes[0].obstacle[1:], (0.0, 0.0))
        self.assertEqual(result.lanes[2].strip[2], 1.0)
        self.assertGreater(result.lanes[1].trail, 0.0)
        self.assertEqual(result.lanes[2].obstacle, (0.0, 0.0, 0.0))
        self.assertGreater(result.lanes[0].obstacle_proximity, 0.0)

    def test_features_match_the_declared_size_and_range(self):
        features = build_lane_view(self.capture(), divider_rows(), 100, CANVAS_HEIGHT).features()

        self.assertEqual(features.shape, (LANE_FEATURE_COUNT,))
        self.assertTrue(np.all((features >= 0.0) & (features <= 1.0)))

    def test_falls_back_to_last_good_dividers_when_rows_are_not_found(self):
        result = build_lane_view(self.capture(), None, 0, CANVAS_HEIGHT, fallback_dividers=DIVIDERS)

        self.assertFalse(result.geometry_ok)
        self.assertEqual(result.dividers, DIVIDERS)
        self.assertEqual(result.player_lane, 1)

    def test_measures_gap_and_length_and_ignores_solid_cells_under_the_floating_text(self):
        rgba = np.zeros((CAPTURE_HEIGHT, CAPTURE_WIDTH, 4), dtype=np.uint8)
        paint(rgba, 1, PLAYER, SHADOW)
        paint(rgba, 0, (60, 70), CONE)
        paint(rgba, 2, (41, 47), CONE)  # where "3 HITS LEFT" floats up from the car

        result = build_lane_view(rgba, divider_rows(), 100, CANVAS_HEIGHT)

        self.assertEqual(result.lanes[0].obstacle_gap, 60 - PLAYER_FRONT)
        self.assertEqual(result.lanes[0].obstacle_length, 10)
        self.assertIsNone(result.lanes[2].obstacle_gap)
        self.assertEqual(result.lanes[2].obstacle, (0.0, 0.0, 0.0))

    def test_skips_a_speck_in_front_of_the_cone_behind_it(self):
        rgba = np.zeros((CAPTURE_HEIGHT, CAPTURE_WIDTH, 4), dtype=np.uint8)
        paint(rgba, 1, PLAYER, SHADOW)
        paint(rgba, 0, (55, 56), CONE)
        paint(rgba, 0, (70, 78), CONE)
        paint(rgba, 0, (120, 127), CONE)

        result = build_lane_view(rgba, divider_rows(), 100, CANVAS_HEIGHT)

        self.assertEqual(result.lanes[0].obstacle_gap, 70 - PLAYER_FRONT)
        self.assertEqual(result.lanes[0].obstacle_length, 8)
        self.assertEqual(result.lanes[0].obstacles, ((70 - PLAYER_FRONT, 8), (120 - PLAYER_FRONT, 7)))


class PlayerLaneTrackerTests(unittest.TestCase):
    def test_follows_lane_keys_and_lets_vision_correct_only_after_it_persists(self):
        tracker = PlayerLaneTracker(confirm_frames=3, settle_s=0.3)
        self.assertEqual(tracker.update(1, now=0.0), 1)

        tracker.press(MOVE_UP, now=1.0)
        self.assertEqual(tracker.update(1, now=1.1), 0)  # the car is still on its way
        self.assertEqual(tracker.update(2, now=1.4), 0)
        self.assertEqual(tracker.update(2, now=1.5), 0)
        self.assertEqual(tracker.update(2, now=1.6), 2)

    def test_ignores_vision_while_the_car_is_in_the_air(self):
        tracker = PlayerLaneTracker(confirm_frames=2, airtime_s=0.7)
        tracker.update(2, now=0.0)

        tracker.press(JUMP, now=1.0)
        for now in (1.1, 1.3, 1.5, 1.65):
            self.assertEqual(tracker.update(1, now=now), 2)

    def test_with_landing_confirm_frames_settles_where_the_car_landed_soon_after_a_jump(self):
        # A lane key pressed by hand in the air moved the car from lane 1 to lane 2.
        for name, landing_frames, settled in (("set", 2, [1, 1, 2]), ("unset", None, [1, 1, 1])):
            with self.subTest(name):
                tracker = PlayerLaneTracker(confirm_frames=5, landing_confirm_frames=landing_frames)
                tracker.update(1, now=0.0)

                tracker.press(JUMP, now=1.0, airtime_s=0.6)
                self.assertEqual([tracker.update(2, now=now) for now in (1.5, 1.65, 1.75)], settled)

        tracker = PlayerLaneTracker(confirm_frames=5, landing_confirm_frames=2, landing_window_s=0.6)
        tracker.update(1, now=0.0)
        tracker.press(JUMP, now=1.0, airtime_s=0.6)
        # Long after the landing, five looks in a row are needed again.
        self.assertEqual([tracker.update(0, now=now) for now in (2.3, 2.4, 2.5, 2.6, 2.7)], [1, 1, 1, 1, 0])

    def test_with_landing_lookback_reads_a_hand_vault_lane_at_the_first_look_on_the_ground(self):
        # The car jumps from lane 2 at 1.0 and lands at 1.6; a hand key in the air took it to lane 0.
        def settled(lookback, votes):
            tracker = PlayerLaneTracker(confirm_frames=5, landing_confirm_frames=2, landing_lookback_s=lookback)
            tracker.update(2, now=0.0)
            tracker.press(JUMP, now=1.0, airtime_s=0.6)
            return [tracker.update(seen, now=now) for now, seen in votes]

        landing = [(1.35, 0), (1.45, 0), (1.55, 0), (1.65, 0), (1.75, 0)]
        self.assertEqual(settled(0.3, landing), [2, 2, 2, 0, 0])
        self.assertEqual(settled(0.0, landing), [2, 2, 2, 2, 0])
        # A single look of the new lane in the air, as over a rival car, does not settle it at the first look on the ground.
        stray = [(1.35, 2), (1.45, 2), (1.55, 0), (1.65, 0), (1.75, 0)]
        self.assertEqual(settled(0.3, stray), [2, 2, 2, 2, 0])


class ObstacleTrackerTests(unittest.TestCase):
    @staticmethod
    def feed(tracker, gaps, lane_index=1, start=1.0, step=0.125, scroll=GAME_SCROLL, length=0.0):
        for index, gap in enumerate(gaps):
            lanes = [CLEAR] * 3
            if gap is not None:
                lanes[lane_index] = lane(gap=gap, length=length)
            tracker.update(view(lanes, scroll=scroll), start + index * step)
        return start + (len(gaps) - 1) * step

    def test_measures_a_rival_closing_slower_than_the_road(self):
        tracker = ObstacleTracker()
        now = self.feed(tracker, [110.0, 97.5, 85.0])

        self.assertAlmostEqual(tracker.closing_speed(1), 100.0)
        self.assertAlmostEqual(tracker.until(1, now), 0.85)
        self.assertEqual(tracker.closing_speed(0), GAME_SCROLL)

    def test_does_not_split_a_cone_crawling_closer_at_the_start_of_the_race_into_two(self):
        # Run 125747Z: before the road speed was measured (140 px/s taken), a cone crept 1 px a look; when the
        # speed then read 8 px/s, a 2 px step was over twice that and the cone was handed off as passing at a
        # quarter of the road's speed, blocking its lane, and the first strip in it, for 4 s.
        tracker = ObstacleTracker()
        now = 1.0
        for gap, scroll in [(39, 140), (38, 140), (38, 140), (37, 140), (35, 8), (33, 8), (31, 8)]:
            tracker.update(view([CLEAR, lane(gap=gap, length=6.0), CLEAR], scroll=scroll), now)
            now += 0.12

        self.assertEqual(len(tracker.windows(1)), 1)

    def test_keeps_an_obstacle_that_disappears_beside_the_car_until_it_has_passed(self):
        tracker = ObstacleTracker()
        self.feed(tracker, [30.0, None])

        # Seen 30 px ahead at t=1.0: beside the car from 1.19 s until it clears the rear at 1.41 s.
        self.assertTrue(tracker.blocked(1, 1.2, 1.3))
        self.assertEqual(tracker.until(1, 1.3), 0.0)
        self.assertFalse(tracker.blocked(1, 1.45, 2.0))

    def test_ignores_an_obstacle_that_first_appears_beside_the_floating_text(self):
        tracker = ObstacleTracker()
        tracker.update(view([lane(gap=100, length=10), CLEAR, lane(gap=10, length=4)], scroll=GAME_SCROLL), now=1.0)
        tracker.update(view([lane(gap=10, length=4), CLEAR, CLEAR], scroll=GAME_SCROLL), now=1.125)

        self.assertEqual(tracker.until(2, 1.125), math.inf)
        # The obstacle hidden behind the text is still on its way: 80 px at 160 px/s.
        self.assertAlmostEqual(tracker.until(0, 1.125), 0.5, places=2)

    def test_does_not_take_the_floating_text_for_a_rival_car_close_ahead(self):
        # Runs 012248Z and 012529Z, drafting close behind a rival: a blob 10 px ahead, nearer than the rival
        # closing at 100 px/s could have come since the last look, is the floating text in front of the car.
        tracker = ObstacleTracker()
        now = self.feed(tracker, [60.0, 47.5, 35.0, 10.0], length=28.0)
        self.assertAlmostEqual(tracker.until(1, now), 0.225)  # the rival, 22.5 px off

        tracker = ObstacleTracker()
        now = self.feed(tracker, [60.0, 47.5, 35.0, 22.5, 10.0], length=28.0)
        self.assertAlmostEqual(tracker.until(1, now), 0.1)  # the rival itself, closing in as measured

    def test_keeps_a_cone_a_stall_hides_beside_the_car_though_last_seen_beyond_the_hide_gap(self):
        # Run 084706Z: a cone 48 px ahead, then a 0.35 s look gap; it is beside the car by then, out of sight.
        tracker = ObstacleTracker()
        self.feed(tracker, [48.0, None], step=0.35, scroll=GAME_SCROLL, length=6.0)

        self.assertTrue(tracker.blocked(1, 1.35, 1.4))

    def test_forgets_a_far_obstacle_that_disappears(self):
        tracker = ObstacleTracker()
        self.feed(tracker, [120.0, None])

        self.assertFalse(tracker.blocked(1, 1.0, 3.0))

    def test_follows_the_cone_behind_one_gone_beside_the_car_even_once_it_is_as_near_as_the_floating_text(self):
        # Run 025540Z, 4 km in: cones 14 px and 36 px ahead, then one 18 px ahead. That is the second cone, which
        # the road brought 17 px nearer, not the floating text: it is beside the car until 0.42 s later.
        tracker = ObstacleTracker()
        tracker.update(view([CLEAR, lane(gap=32, length=6, behind=((54.0, 7.0),)), CLEAR], scroll=145.0), now=15.83)
        tracker.update(view([CLEAR, lane(gap=14, length=6, behind=((36.0, 6.0),)), CLEAR], scroll=145.0), now=15.96)
        tracker.update(view([CLEAR, lane(gap=18, length=7), CLEAR], scroll=145.0), now=16.07)

        self.assertTrue(tracker.blocked(1, 16.05, 16.1))  # the first cone, beside the car
        self.assertTrue(tracker.blocked(1, 16.45, 16.47))
        self.assertFalse(tracker.blocked(1, 16.52, 17.0))

    def test_keeps_a_cone_seen_behind_another_that_goes_out_of_sight_near_the_car(self):
        tracker = ObstacleTracker()
        tracker.update(view([CLEAR, lane(gap=32, length=6, behind=((48.0, 6.0),)), CLEAR], scroll=145.0), now=15.83)
        tracker.update(view([CLEAR, lane(gap=14, length=6, behind=((30.0, 6.0),)), CLEAR], scroll=145.0), now=15.96)
        tracker.update(view([CLEAR, CLEAR, CLEAR], scroll=145.0), now=16.07)

        self.assertTrue(tracker.blocked(1, 16.40, 16.45))

    def test_hands_on_to_the_cone_behind_even_when_it_comes_to_where_the_one_before_was(self):
        tracker = ObstacleTracker()
        tracker.update(view([CLEAR, lane(gap=30, length=6, behind=((46.0, 6.0),)), CLEAR], scroll=145.0), now=15.83)
        tracker.update(view([CLEAR, lane(gap=14, length=6, behind=((30.0, 6.0),)), CLEAR], scroll=145.0), now=15.96)
        tracker.update(view([CLEAR, lane(gap=14, length=6), CLEAR], scroll=145.0), now=16.07)

        self.assertTrue(tracker.blocked(1, 16.1, 16.15))  # the first cone, beside the car
        self.assertFalse(tracker.blocked(1, 16.5, 16.6))  # the second, closing at the road's speed, has gone by

    def test_keeps_measuring_a_rival_car_seen_twice_far_ahead(self):
        # The detector often sees a rival car twice a few px apart (305 near-matches in 279 runs): the second
        # sighting, moved on as a rival's would be, is about where the nearest is. That is not a hand-off.
        tracker = ObstacleTracker()
        for k in range(4):
            gap = 140.0 - 11.5 * k  # closing at 104.5 px/s against the road's 145
            tracker.update(view([CLEAR, lane(gap=gap, length=28, behind=((gap + 3.0, 28.0),)), CLEAR], scroll=145.0),
                           now=10.0 + 0.11 * k)

        self.assertTrue(tracker.rivals(1))
        self.assertTrue(tracker.blocked(1, 11.8, 11.9))  # beside the car until about 11.95 at its own speed

    def test_drops_a_rival_car_that_pulls_into_the_next_lane(self):
        # Run 200706Z, 1 km in: the rival ahead of the car is seen in both lanes for a look, then only beside them.
        # It changed lanes rather than going behind the floating text, so the car's lane is clear up to the cone.
        tracker = ObstacleTracker()
        looks = [
            (6.13, CLEAR, lane(gap=48, length=28, behind=((148.0, 6.0),))),
            (6.26, CLEAR, lane(gap=41, length=28, behind=((136.0, 6.0),))),
            (6.38, lane(gap=35, length=26), lane(gap=37, length=26, behind=((125.0, 7.0),))),
            (6.49, lane(gap=28, length=28), lane(gap=114, length=7)),
        ]
        for now, beside, own in looks:
            tracker.update(view([beside, own, CLEAR], scroll=85.0), now)

        self.assertFalse(tracker.blocked(1, 6.5, 7.6))
        self.assertTrue(tracker.blocked(0, 6.5, 7.6))


class AdvisorTests(unittest.TestCase):
    def test_adapts_strip_and_trail_costs_from_each_run_with_bounded_safety(self):
        baseline = AdvisorParams()
        low_pickups = adapt_advisor_params(
            baseline, {"strip_pickups": 4, "drafting_s": 0.5, "hits": 1}
        )
        self.assertGreater(low_pickups.strip_value, baseline.strip_value)
        self.assertGreater(low_pickups.strip_reach_s, baseline.strip_reach_s)
        self.assertGreater(low_pickups.early_trail_value, baseline.early_trail_value)
        self.assertLess(low_pickups.trail_min_s, baseline.trail_min_s)
        self.assertLess(low_pickups.trail_exit_s, baseline.trail_exit_s)

        risky = adapt_advisor_params(
            baseline, {"strip_pickups": 4, "drafting_s": 0.5, "hits": 4}
        )
        self.assertGreater(risky.early_trail_value, baseline.early_trail_value)
        self.assertLess(risky.trail_min_s, baseline.trail_min_s)
        self.assertLess(risky.trail_exit_s, baseline.trail_exit_s)

        for _ in range(100):
            low_pickups = adapt_advisor_params(
                low_pickups, {"strip_pickups": 0, "drafting_s": 0.0, "hits": 0}
            )
        self.assertLessEqual(low_pickups.strip_value, 5.0)
        self.assertLessEqual(low_pickups.strip_reach_s, 3.5)
        self.assertLess(low_pickups.early_trail_value, low_pickups.strip_value)
        self.assertGreaterEqual(low_pickups.strip_switch_hold_s, 0.2)
        self.assertLessEqual(low_pickups.strip_late_switch_s, 0.15)
        self.assertGreaterEqual(low_pickups.trail_min_s, 0.8)
        self.assertGreaterEqual(low_pickups.trail_exit_s, 0.6)
    # Defaults: lane change 0.2 s, early dodge 1.0 s, late margin 0.15 s, decision step 0.125 s, input latency
    # 0.04 s; a jump clears obstacles 0.1 s after the key and lands 0.58 s after it.
    def test_dodges_early_to_the_neighbour_with_the_strip_rather_than_jumping(self):
        lanes = [CLEAR, lane(obstacle=(1.0, 0.0, 0.0), gap=120), lane(strip=(0.0, 1.0, 0.0))]

        self.assertEqual(StrategyAdvisor().act(view(lanes), None, now=1.0), MOVE_DOWN)

    def test_times_a_boxed_in_jump_to_land_just_after_the_obstacle_has_passed(self):
        def boxed(gap, scroll=GAME_SCROLL):
            return view([lane(obstacle=(1.0, 0.0, 0.0), gap=gap, length=10)] * 3, scroll=scroll)

        # A cone takes (10 + 36) / 160 = 0.29 s to pass under the car. The car lands 0.58 s after the key leaves,
        # which reaches the game 0.04 s after the look, and is low enough to hit a cone 0.05 s before landing,
        # so a clean jump reaches the game between 0.1 s and 0.58 - 0.04 - 0.05 - 0.29 = 0.20 s before it.
        self.assertEqual(StrategyAdvisor().act(boxed(40), None, now=1.0), JUMP)  # 0.21 s, nearer than the next look
        self.assertEqual(StrategyAdvisor().act(boxed(51), None, now=1.0), STAY)  # the next look is nearer the middle
        self.assertEqual(StrategyAdvisor().act(boxed(70), None, now=1.0), STAY)  # would land on it
        self.assertEqual(StrategyAdvisor().act(boxed(10), None, now=1.0), STAY)  # too late to leave the ground
        self.assertEqual(StrategyAdvisor().act(boxed(70, scroll=300.0), None, now=1.0), JUMP)

    def test_times_a_boxed_in_jump_from_this_look_within_strip_jump_commit_s_rather_than_waiting(self):
        # Run 120942Z at 902 km: waiting for a look nearer the middle of the window, the next one came 0.35 s on.
        def boxed(gap):
            return view([lane(obstacle=(1.0, 0.0, 0.0), gap=gap, length=10)] * 3, scroll=GAME_SCROLL)

        self.assertEqual(StrategyAdvisor().act(boxed(51), None, now=1.0), STAY)
        advisor = StrategyAdvisor(AdvisorParams(strip_jump_commit_s=0.3))
        self.assertEqual(advisor.act(boxed(51), None, now=1.0), JUMP)
        first = advisor.press_delay_s
        self.assertGreater(first, 0.0)
        # Ten pixels further off, the key goes out ten pixels' time later, to reach the game at the same point.
        advisor = StrategyAdvisor(AdvisorParams(strip_jump_commit_s=0.3))
        self.assertEqual(advisor.act(boxed(61), None, now=1.0), JUMP)
        self.assertAlmostEqual(advisor.press_delay_s - first, 10 / GAME_SCROLL, places=3)
        # Due more than strip_jump_commit_s after this look: a later look sends it.
        self.assertEqual(StrategyAdvisor(AdvisorParams(strip_jump_commit_s=0.3)).act(boxed(90), None, now=1.0), STAY)

    def test_jumps_later_at_top_speed_where_the_car_lands_sooner(self):
        # A jump lands 0.58 s after its key at 400 km/h but 0.54 s after it at 436 km/h, where 022359Z came down
        # on a 9 px cone it had jumped 0.24 s ahead of. That cone takes (9 + 36) / 200 = 0.225 s to pass under the
        # car, so the latest clean lead drops from 0.267 s to 0.226 s: a lead of 0.24 s waits for the next look.
        cones = view([lane(obstacle=(1.0, 0.0, 0.0), gap=56, length=9)] * 3, scroll=200.0)

        def at(kmh):
            return HudState(velocity_kmh=kmh, distance_km=1200.0, route_km=1480.0)

        self.assertEqual(StrategyAdvisor().act(cones, at(400.0), now=1.0), JUMP)
        self.assertEqual(StrategyAdvisor().act(cones, at(436.0), now=1.0), STAY)

    def test_never_sends_a_jump_before_the_game_takes_another(self):
        # Back on the ground 0.58 s after a jump at cruising speed, and the game drops a jump key sent before the
        # car is about to land, nor takes one sooner than rejump_s after the last.
        def boxed(gap):
            return view([lane(obstacle=(1.0, 0.0, 0.0), gap=gap, length=6)] * 3, scroll=GAME_SCROLL)

        advisor = StrategyAdvisor()
        self.assertEqual(advisor.act(boxed(40), None, now=1.0), JUMP)

        self.assertEqual(advisor.act(boxed(36), None, now=1.6), JUMP)
        self.assertGreaterEqual(1.6 + advisor.press_delay_s, 1.0 + advisor.params.rejump_s - 1e-9)

    def test_waits_for_a_long_slow_jump_to_land_before_jumping_again(self):
        # At 218 km/h a jump lands 0.94 s after its key, not 0.58 s, and the game drops a jump key sent while the
        # car is still well up: second keys 0.60-0.65 s after the first were all dropped. One sent as the car
        # is about to land, 0.02 s before, is held until it has.
        slow = HudState(velocity_kmh=218.0, distance_km=10.0, route_km=1480.0)
        scroll = 96.0  # px/s at 218 km/h

        def jumps(second_cone_at):
            advisor = StrategyAdvisor()
            keys = []
            for tick in range(14):
                now = 1.0 + 0.125 * tick
                first = 30 - scroll * (now - 1.0)
                gap = first if first > -(6 + PLAYER_LENGTH_PX) else scroll * (second_cone_at - now)
                action = advisor.act(view([lane(obstacle=(1.0, 0.0, 0.0), gap=gap, length=6)] * 3, scroll=scroll), slow, now)
                if action != STAY:
                    keys.append((action, send_time(advisor, keys, now)))
            return keys

        for second_cone_at in (2.0, 2.2):
            with self.subTest(second_cone_at=second_cone_at):
                keys = jumps(second_cone_at)
                self.assertEqual({action for action, _ in keys}, {JUMP})
                sent = [at for _, at in keys]
                self.assertTrue(all(later - earlier >= 0.92 - 1e-9 for earlier, later in zip(sent, sent[1:])), sent)
        self.assertEqual(len(jumps(2.2)), 2)  # once down, it still jumps the second cone

    def test_times_a_jump_over_the_first_of_a_chain_of_cones_to_land_just_after_it(self):
        # Boxed in by rival cars, with a second cone 0.5 s behind the first: landing as soon as the first has
        # passed leaves the most time for the second, so the key is timed within the step for the late bound.
        def boxed(cone_s):
            second = ((GAME_SCROLL * (cone_s + 0.5), 7.0),)
            cones = lane(obstacle=(1.0, 0.0, 0.0), gap=GAME_SCROLL * cone_s, length=7, behind=second)
            rival = lane(obstacle=(1.0, 0.0, 0.0), gap=GAME_SCROLL * cone_s, length=40)
            return view([rival, cones, rival], scroll=GAME_SCROLL)

        advisor = StrategyAdvisor()
        params = advisor.params
        self.assertEqual(advisor.act(boxed(0.34), None, now=1.0), JUMP)
        latest = params.airborne_s - params.input_latency_s - params.land_clear_s - (7 + PLAYER_LENGTH_PX) / GAME_SCROLL
        lead = 0.34 - (advisor.press_delay_s + params.input_latency_s)
        self.assertAlmostEqual(lead, latest - params.chain_margin_s, places=3)
        self.assertEqual(StrategyAdvisor().act(boxed(0.4), None, now=1.0), STAY)  # the next look is in time

    def test_times_the_next_jump_from_the_air_for_a_cone_just_after_landing(self):
        # Boxed in by rival cars, the car jumps the first of two cones 0.5 s apart. Its last look in the air comes
        # just before the game takes another jump key, and times one for then: by the next look, once the car is
        # down, the second cone is too close to jump.
        advisor = StrategyAdvisor()
        keys = []
        for tick in range(6):
            now = 1.0 + 0.125 * tick
            first, second = GAME_SCROLL * (1.25 - now), GAME_SCROLL * (1.75 - now)
            if first >= 20:
                cones = lane(obstacle=(1.0, 0.0, 0.0), gap=first, length=7, behind=((second, 7.0),))
                rival = lane(obstacle=(1.0, 0.0, 0.0), gap=first, length=40)
            else:  # beside the car, nearer than obstacles are looked for
                cones, rival = lane(obstacle=(1.0, 0.0, 0.0), gap=second, length=7), CLEAR
            action = advisor.act(view([rival, cones, rival], scroll=GAME_SCROLL), None, now)
            if action != STAY:
                keys.append((action, send_time(advisor, keys, now)))

        params = advisor.params
        self.assertEqual([action for action, _ in keys], [JUMP, JUMP])
        rejump = max(params.rejump_s, params.airborne_s + params.rejump_margin_s)
        self.assertAlmostEqual(keys[1][1] - keys[0][1], rejump, places=3)
        lead = 1.75 - (keys[1][1] + params.input_latency_s)
        latest = params.airborne_s - params.input_latency_s - params.land_clear_s - (7 + PLAYER_LENGTH_PX) / GAME_SCROLL
        self.assertGreaterEqual(lead, params.jump_rise_s)
        self.assertLessEqual(lead, latest)

    def test_squeezes_past_an_obstacle_too_long_to_jump(self):
        rival = lane(obstacle=(1.0, 0.0, 0.0), gap=40, length=60)
        lanes = [lane(obstacle=(0.0, 1.0, 0.0), gap=120), rival, lane(obstacle=(1.0, 0.0, 0.0), gap=60)]

        self.assertEqual(StrategyAdvisor().act(view(lanes, scroll=GAME_SCROLL), None, now=1.0), MOVE_UP)

    def test_squeezes_in_front_of_a_cone_only_if_the_key_cooldown_leaves_time_to_jump_it(self):
        # Boxed in, with a second cone 0.5 s behind the first in the car's lane. A jump key cannot follow a lane
        # key for key_cooldown_s, so a cone reaching lane 2 0.21 s or 0.40 s after the lane key would be hit
        # there; one 0.46 s after it can still be jumped.
        def boxed(beside_gap):
            cones = lane(obstacle=(1.0, 0.0, 0.0), gap=40, length=8, behind=((120, 8.0),))
            rival = lane(obstacle=(1.0, 0.0, 0.0), gap=40, length=28)
            beside = lane(obstacle=(1.0, 0.0, 0.0), gap=beside_gap, length=8)
            return view([rival, cones, beside], scroll=GAME_SCROLL)

        self.assertEqual(StrategyAdvisor().act(boxed(40), None, now=1.0), JUMP)
        self.assertEqual(StrategyAdvisor().act(boxed(70), None, now=1.0), JUMP)
        self.assertEqual(StrategyAdvisor().act(boxed(80), None, now=1.0), MOVE_DOWN)

    def test_never_trades_a_cone_for_a_rival_car(self):
        # The rival arrives later, but cannot be jumped, so moving in front of it only swaps a cone for a car.
        cone = lane(obstacle=(0.0, 1.0, 0.0), gap=70, length=6)
        rival = lane(obstacle=(0.0, 0.0, 1.0), gap=160, length=28)

        self.assertNotEqual(StrategyAdvisor().act(view([rival, cone, cone], scroll=GAME_SCROLL), None, now=1.0), MOVE_UP)

    def test_jumps_a_cone_too_close_to_change_lanes_in_time(self):
        lanes = [CLEAR, lane(obstacle=(1.0, 0.0, 0.0), gap=25, length=6), CLEAR]

        self.assertEqual(StrategyAdvisor().act(view(lanes, scroll=GAME_SCROLL), None, now=1.0), JUMP)

    def test_leaves_a_cone_too_close_for_an_ordinary_dodge_for_a_strip_beside_it(self):
        # Look -0.33 s of run 185413Z: the car is out of its lane 0.03 s after the key reaches the game, so a
        # strip plan still beats the cone 0.19 s off; jumping it instead left the car no time for the strip.
        cones = lane(obstacle=(1.0, 0.0, 0.0), gap=36, length=6, behind=((106.0, 6.0),))
        strip = lane(strip=(1.0, 0.0, 0.0), strip_gap=56, strip_length=17, gap=101, length=6)
        rival = lane(obstacle=(1.0, 0.0, 0.0), gap=26, length=40)

        self.assertEqual(StrategyAdvisor().act(view([cones, strip, rival], player=0, scroll=GAME_SCROLL), None, now=1.0), MOVE_DOWN)

    def test_prefers_a_safe_trail_escape_to_jumping_a_clearable_cone(self):
        state = HudState(distance_km=1000.0, route_km=1480.0)
        # At racing speed, where a jump lands 0.58 s after its key: cones 0.8, 0.6 and 0.9 s off.
        lanes = [
            lane(obstacle=(1.0, 0.0, 0.0), gap=0.8 * 176, length=6),
            lane(obstacle=(1.0, 0.0, 0.0), gap=0.6 * 176, length=6),
            lane(obstacle=(1.0, 0.0, 0.0), gap=0.9 * 176, length=6, trail=1.0),
        ]

        self.assertEqual(StrategyAdvisor().act(view(lanes, scroll=176.0), state, now=1.0), MOVE_DOWN)

    def test_plans_for_the_next_cone_while_one_is_passing_beside_the_car(self):
        advisor = StrategyAdvisor()
        advisor.obstacles.update(view([CLEAR, lane(obstacle=(1.0, 0.0, 0.0), gap=20, length=6), CLEAR], scroll=GAME_SCROLL), 1.0)
        next_cone = view([CLEAR, lane(obstacle=(1.0, 0.0, 0.0), gap=70, length=6), CLEAR], scroll=GAME_SCROLL)

        self.assertIn(advisor.act(next_cone, None, now=1.15), (MOVE_UP, MOVE_DOWN))

    def test_never_squeezes_into_a_lane_where_a_rival_car_arrives_next(self):
        # Row 382 of run 194453Z: a chain of cones in the car's lane, a rival 0.38 s off in the only neighbour.
        lanes = [
            lane(obstacle=(1.0, 0.0, 0.0), gap=60, length=7),
            lane(obstacle=(1.0, 0.0, 0.0), gap=43, length=28),
            lane(obstacle=(1.0, 0.0, 0.0), gap=50, length=7, behind=((90.0, 7.0),)),
        ]

        self.assertNotEqual(StrategyAdvisor().act(view(lanes, player=2, scroll=GAME_SCROLL), None, now=1.0), MOVE_UP)

    def test_leaves_a_strip_at_the_last_moment_when_the_cone_ahead_is_one_of_a_chain(self):
        def riding(gap, behind):
            cones = lane(strip_here=1.0, obstacle=(0.0, 1.0, 0.0), gap=gap, length=7, behind=behind)
            return view([CLEAR, cones, lane(obstacle=(0.0, 1.0, 0.0), gap=100, length=7)], scroll=176.0)

        # A lone cone is jumped at the last moment; landing between two 0.4 s apart leaves no time for the second,
        # so the car rides the strip on and dodges just in time instead.
        self.assertEqual(StrategyAdvisor().act(riding(120, ()), None, now=1.0), STAY)
        self.assertEqual(StrategyAdvisor().act(riding(120, ((190.0, 7.0),)), None, now=1.0), STAY)
        self.assertEqual(StrategyAdvisor().act(riding(50, ((120.0, 7.0),)), None, now=1.0), MOVE_UP)

    def test_does_not_steer_into_a_lane_where_an_obstacle_is_passing_out_of_sight(self):
        advisor = StrategyAdvisor()
        first = [lane(gap=30), lane(obstacle=(0.0, 1.0, 0.0), gap=100), lane(obstacle=(0.0, 1.0, 0.0), gap=110)]
        self.assertEqual(advisor.act(view(first, scroll=GAME_SCROLL), None, now=1.0), STAY)

        # The cone in lane 0 is now beside the car, nearer than obstacles are looked for.
        second = [CLEAR, lane(obstacle=(1.0, 0.0, 0.0), gap=40), lane(obstacle=(1.0, 0.0, 0.0), gap=60)]
        self.assertEqual(advisor.act(view(second, scroll=GAME_SCROLL), None, now=1.125), JUMP)

    def test_keeps_an_obstacle_passing_out_of_sight_through_a_freeze_of_the_game(self):
        # As above, but the game froze between the looks (run 223510Z at 119.5 s: 0.79 s went by and the HUD's run
        # time moved 0.12 s): the cone has moved on only as far as the game has, not as far as the clock.
        advisor = StrategyAdvisor()
        first = [lane(gap=30), lane(obstacle=(0.0, 1.0, 0.0), gap=100), lane(obstacle=(0.0, 1.0, 0.0), gap=110)]
        self.assertEqual(advisor.act(view(first, scroll=GAME_SCROLL), HudState(run_time_s=50.0), now=1.0), STAY)

        second = [CLEAR, lane(obstacle=(1.0, 0.0, 0.0), gap=40), lane(obstacle=(1.0, 0.0, 0.0), gap=60)]
        self.assertEqual(advisor.act(view(second, scroll=GAME_SCROLL), HudState(run_time_s=50.125), now=1.9), JUMP)

    def test_plans_by_the_game_through_a_short_pause_of_the_game(self):
        # The game pauses about 0.16 s at about 901 km in most runs (manual runs of 10 Dec 2026): a cone 50 px off
        # at the last look has moved on only as far as the run time has, so its jump is not yet due.
        def cone(gap):
            return [CLEAR, lane(obstacle=(1.0, 0.0, 0.0), gap=gap, length=7), lane(obstacle=(1.0, 0.0, 0.0), gap=200)]

        looks = [(1.0 + 0.13 * k, 50.0 + 0.13 * k) for k in range(4)]
        paused = StrategyAdvisor()
        for now, run in looks:
            paused.act(view(cone(150), scroll=GAME_SCROLL), HudState(run_time_s=run), now=now)
        now, run = looks[-1][0] + 0.13 + 0.16, looks[-1][1] + 0.13
        self.assertAlmostEqual(paused._game_clock(HudState(run_time_s=run), now), now - 0.16, delta=0.02)

    def test_rides_a_strip_to_its_end_and_jumps_what_follows_at_the_last_safe_moment(self):
        def riding(gap):
            return [lane(strip=(0.0, 1.0, 1.0)), lane(strip_here=1.0, obstacle=(1.0, 0.0, 0.0), gap=gap), CLEAR]

        self.assertEqual(StrategyAdvisor().act(view(riding(None)), None, now=1.0), STAY)
        self.assertEqual(StrategyAdvisor().act(view(riding(100)), None, now=1.0), STAY)
        self.assertEqual(StrategyAdvisor().act(view(riding(50)), None, now=1.0), STAY)
        # With no measured strip end, do not assume a jump can leave it intact.
        self.assertEqual(StrategyAdvisor().act(view(riding(25)), None, now=1.0), MOVE_UP)

    def test_times_the_jump_after_a_strip_for_once_the_whole_strip_has_passed_the_car(self):
        # At racing speed a cone often lies 35 px behind a strip. A key sent before the end of the strip reaches
        # the front of the car clips it and resets the chain, and the window before the cone is under a step.
        def riding(strip_length, gap):
            strip_lane = lane(strip_here=1.0, strip_gap=1, strip_length=strip_length, obstacle=(1.0, 0.0, 0.0), gap=gap, length=7)
            return view([CLEAR, strip_lane, CLEAR], scroll=176.0)

        advisor = StrategyAdvisor()
        params = advisor.params
        self.assertEqual(advisor.act(riding(14, 50), None, now=1.0), JUMP)
        # The key reaches the game strip_clear_s after the strip's end has passed, and still in time for the cone.
        self.assertGreaterEqual(advisor.press_delay_s + params.input_latency_s, 15 / 176 + params.strip_clear_s - 1e-9)
        self.assertLessEqual(advisor.press_delay_s + params.input_latency_s, 50 / 176 - params.min_jump_lead_s)

        # With time to spare, the car stays on until strip_jump_lead_s before the cone.
        advisor = StrategyAdvisor()
        self.assertEqual(advisor.act(riding(14, 55), None, now=1.0), JUMP)
        self.assertAlmostEqual(advisor.press_delay_s + params.input_latency_s, 55 / 176 - params.strip_jump_lead_s, places=3)

        # A strip ending too close to the cone is never jumped from: take a safe adjacent escape instead.
        advisor = StrategyAdvisor()
        self.assertEqual(advisor.act(riding(30, 41), None, now=1.0), MOVE_UP)
        self.assertIsNone(advisor._last_jump_at)

    def test_dodges_a_cone_chain_after_a_strip_only_once_the_strip_has_passed_if_there_is_time(self):
        # Run 132025Z: a cone 39 px after the strip with more behind it cannot be jumped, and the dodge was sent with
        # 4 px of the strip left, clipping it. The car is out of its lane leave_lane_s after the key, so the key can
        # wait for the end of the strip when strip_exit_margin_s still remains before the cone.
        def riding(gap):
            here = lane(strip_here=1.0, strip_gap=1, strip_length=10, obstacle=(1.0, 0.0, 0.0), gap=gap, length=7,
                        behind=((gap + 55.0, 7.0),))
            return view([CLEAR, here, CLEAR], scroll=176.0)

        advisor = StrategyAdvisor()
        params = advisor.params
        self.assertIn(advisor.act(riding(55), None, now=1.0), (MOVE_UP, MOVE_DOWN))
        reach = 1.0 + advisor.press_delay_s + params.input_latency_s
        self.assertGreaterEqual(reach, advisor._strip_clear_at(1, 1.04, 1.04) - 1e-9)
        self.assertLessEqual(reach + params.leave_lane_s + params.strip_exit_margin_s, 1.0 + 55 / 176)

    def test_early_post_strip_jump_follows_estimated_full_clearance(self):
        advisor = StrategyAdvisor(AdvisorParams(
            early_post_strip_jump=True, strip_jump_commit_s=0.3,
            manual_vault=True, manual_trail_assist=True,
        ))
        here = lane(
            strip_here=1.0, strip_gap=1, strip_length=14,
            obstacle=(1.0, 0.0, 0.0), gap=55, length=7,
        )
        self.assertEqual(advisor.act(view([CLEAR, here, CLEAR], scroll=176.0), None, now=1.0), JUMP)
        clear = 15 / 176 + advisor._strip_clear_s(176)
        reach = advisor.press_delay_s + advisor.params.input_latency_s
        self.assertAlmostEqual(reach - clear, 0.005)
        self.assertEqual(advisor.fast_actions, ())

    def test_early_post_strip_jump_for_adjacent_rival_without_a_cone_ahead(self):
        for side in (0, 2):
            with self.subTest(side=side):
                advisor = StrategyAdvisor(AdvisorParams(
                    early_post_strip_jump=True, manual_vault=True, manual_trail_assist=True,
                ))
                here = lane(strip_here=1.0, strip_gap=1, strip_length=14)
                lanes = [CLEAR, here, CLEAR]
                lanes[side] = lane(gap=20, length=35)
                road = view(lanes, scroll=176.0)
                advisor._last_key_at = 0.95
                self.assertEqual(advisor.act(road, HudState(velocity_kmh=418), now=1.0), JUMP)
                clear = 1.0 + 15 / 176 + advisor._strip_clear_s(176)
                reach = send_time(advisor, [(MOVE_DOWN, 0.95)], 1.0) + advisor.params.input_latency_s
                self.assertAlmostEqual(reach, clear + 0.005)
                self.assertEqual(advisor.fast_actions, ())
                self.assertGreater(advisor._manual_jump_until, advisor._last_jump_at)

    def test_post_strip_rival_jump_uses_recent_measured_end_and_only_jumps_once(self):
        advisor = StrategyAdvisor(AdvisorParams(
            early_post_strip_jump=True, manual_vault=True, manual_trail_assist=True,
        ))
        first = lane(strip_here=1.0, strip_gap=10, strip_length=14)
        second = lane(strip_here=1.0, strip_gap=1, strip_length=14)
        self.assertEqual(advisor.act(view([CLEAR, first, CLEAR], scroll=176), None, 0.95), STAY)
        self.assertEqual(advisor.act(view([CLEAR, second, CLEAR], scroll=176), None, 1.0), STAY)
        road = view([lane(gap=20, length=35), CLEAR, CLEAR], scroll=176)
        self.assertEqual(advisor.act(road, None, 1.125), JUMP)
        jump_at = advisor._last_jump_at
        self.assertEqual(advisor.act(road, None, 1.25), STAY)
        self.assertEqual(advisor._last_jump_at, jump_at)
        advisor.act(road, None, 1.8)
        self.assertEqual(advisor._last_jump_at, jump_at)

    def test_post_strip_rival_jump_does_not_skip_the_next_strip(self):
        advisor = StrategyAdvisor(AdvisorParams(
            early_post_strip_jump=True, manual_vault=True, manual_trail_assist=True,
        ))
        first = lane(strip_here=1.0, strip_gap=10, strip_length=14)
        second = lane(strip_here=1.0, strip_gap=1, strip_length=14)
        advisor.act(view([CLEAR, first, CLEAR], scroll=176), None, 0.95)
        advisor.act(view([CLEAR, second, CLEAR], scroll=176), None, 1.0)
        advisor._strip_times[1].append([1.32, 1.42, 2.0])
        road = view([lane(gap=20, length=35), CLEAR, CLEAR], scroll=176)
        self.assertEqual(advisor.act(road, None, 1.125), STAY)
        self.assertIsNone(advisor._last_jump_at)

    def test_post_strip_rival_jump_requires_a_measured_strip_and_nearby_rival(self):
        for strip, windows in (
            (lane(strip_here=1.0, strip_gap=1, strip_length=14), []),
            (lane(strip_here=1.0, strip_gap=1, strip_length=14), [(3.0, 3.5)]),
            (lane(strip_here=1.0, strip_gap=1), [(1.15, 1.5)]),
            (lane(strip_here=1.0), [(1.15, 1.5)]),
        ):
            with self.subTest(strip=strip, windows=windows):
                advisor = StrategyAdvisor(AdvisorParams(
                    early_post_strip_jump=True, manual_vault=True, manual_trail_assist=True,
                ))
                with mock.patch.object(advisor.obstacles, "long_windows", return_value=windows):
                    self.assertEqual(advisor.act(view([CLEAR, strip, CLEAR], scroll=176), None, 1.0), STAY)
                self.assertIsNone(advisor._last_jump_at)

    def test_post_strip_rival_jump_does_not_land_on_own_lane_obstacle(self):
        advisor = StrategyAdvisor(AdvisorParams(
            early_post_strip_jump=True, manual_vault=True, manual_trail_assist=True,
        ))
        here = lane(strip_here=1.0, strip_gap=1, strip_length=14, gap=45, length=35)
        with mock.patch.object(advisor.obstacles, "long_windows", return_value=[(1.15, 1.5)]):
            self.assertEqual(advisor.act(view([CLEAR, here, CLEAR], scroll=176), None, 1.0), MOVE_UP)
        self.assertIsNone(advisor._last_jump_at)

    def test_post_strip_rival_jump_preserves_manual_trail_entry(self):
        advisor = StrategyAdvisor(AdvisorParams(
            early_post_strip_jump=True, manual_vault=True, manual_trail_assist=True,
        ))
        here = lane(strip_here=1.0, strip_gap=1, strip_length=14)
        rival = lane(gap=20, length=35)
        self.assertEqual(advisor.act(view([rival, here, CLEAR], scroll=176), None, 1.0), JUMP)
        jump_at = advisor._last_jump_at
        self.assertEqual(advisor.act(
            view([rival, CLEAR, CLEAR], player=0, scroll=176), None, 1.2, (MOVE_UP,),
        ), STAY)
        self.assertEqual(advisor._last_jump_at, jump_at)
        self.assertEqual(advisor.fast_actions, ())
        self.assertEqual(advisor.note, "manual trail: player exit")

    def test_early_post_strip_jump_waits_if_early_landing_would_hit_the_obstacle(self):
        advisor = StrategyAdvisor(AdvisorParams(early_post_strip_jump=True, strip_jump_commit_s=0.5))
        advisor._current_lane = 1
        with mock.patch.object(advisor, "_latest_lead", return_value=0.2):
            action = advisor._jump_after_strip(lead=0.5, now=1.0, wait=0.0, step_s=0.125, clear_at=1.1)
        self.assertEqual(action, JUMP)
        self.assertAlmostEqual(advisor.press_delay_s + advisor.params.input_latency_s, 0.34)

    def test_early_post_strip_jump_never_jumps_before_an_unfinished_strip(self):
        advisor = StrategyAdvisor(AdvisorParams(early_post_strip_jump=True))
        here = lane(strip_here=1.0, strip_gap=1, strip_length=45, gap=41, length=7)
        blocked = lane(gap=20, length=28)
        self.assertEqual(advisor.act(view([blocked, here, blocked], scroll=176.0), None, now=1.0), STAY)
        self.assertIsNone(advisor._last_jump_at)

    def test_a_strip_is_not_rideable_when_the_cone_after_it_comes_too_soon_to_jump(self):
        # Runs 082322Z/083202Z: moved onto a strip whose cone followed its end too closely, then "jump blocked" and a hit.
        advisor = StrategyAdvisor(AdvisorParams())
        params = advisor.params
        ends = 2.0
        key = ends + advisor._strip_clear_s(176.0)
        with mock.patch.object(advisor, "_dodge_after", return_value=False):
            for enter, expected in ((key + params.jump_rise_s / 2 - 0.02, None), (key + params.jump_rise_s, 0)):
                with self.subTest(enter=enter):
                    windows = [(enter, enter + 0.02)]
                    self.assertEqual(advisor._rideable(0, windows, 1.0, 1.0, 1.5, ends, 176.0), expected)

    def test_never_jumps_from_a_strip_even_when_a_hit_cannot_be_avoided(self):
        for known_end in (False, True):
            with self.subTest(known_end=known_end):
                advisor = StrategyAdvisor(AdvisorParams(steady_lanes=True, manual_vault=True))
                strip = {"strip_gap": 1, "strip_length": 45} if known_end else {}
                here = lane(strip_here=1.0, obstacle=(1.0, 0.0, 0.0), gap=41, length=7, **strip)
                blocked = lane(obstacle=(1.0, 0.0, 0.0), gap=20, length=28)
                action = advisor.act(view([blocked, here, blocked], scroll=176.0), None, now=1.0)
                self.assertEqual(action, STAY)
                self.assertIsNone(advisor._last_jump_at)
                self.assertIsNone(advisor._last_key_at)
                self.assertEqual(advisor.note, "strip hold: jump blocked")
                after = lane(obstacle=(1.0, 0.0, 0.0), gap=35, length=7)
                self.assertEqual(advisor.act(view([blocked, after, blocked], scroll=176.0), None, now=2.0), JUMP)

    def test_jumps_immediately_after_full_strip_clearance_when_the_usual_lead_is_unavailable(self):
        # Run 163011Z: a 16 px strip followed by a cone leaves about 68 ms after full pickup, not 80 ms.
        for previous_key in (None, 0.9):
            with self.subTest(previous_key=previous_key):
                params = AdvisorParams(steady_lanes=True, manual_vault=True, strip_jump_commit_s=0.3)
                advisor = StrategyAdvisor(params)
                advisor._last_key_at = previous_key
                here = lane(
                    strip_here=1.0, strip_gap=2, strip_length=16,
                    obstacle=(1.0, 0.0, 0.0), gap=51, length=7,
                )
                action = advisor.act(view([CLEAR, here, CLEAR], scroll=197.0), None, now=1.0)

                self.assertEqual(action, JUMP)
                keys = [] if previous_key is None else [(MOVE_DOWN, previous_key, None)]
                reach = send_time(advisor, keys, 1.0) + params.input_latency_s
                self.assertAlmostEqual(reach, 1.0 + 18 / 197 + params.strip_clear_s)
                lead = 1.0 + 51 / 197 - reach
                self.assertLess(lead, params.min_jump_lead_s)
                self.assertGreaterEqual(lead, params.jump_rise_s / 2)
                self.assertEqual(advisor.note, "post-strip jump: tight gap")

    def test_post_strip_attempt_still_requires_half_the_jump_rise_time(self):
        params = AdvisorParams(steady_lanes=True, manual_vault=True, strip_jump_commit_s=0.3)
        for remaining in (0.049, 0.05):
            with self.subTest(remaining=remaining):
                advisor = StrategyAdvisor(params)
                gap = 18 + 197 * (params.strip_clear_s + remaining)
                here = lane(
                    strip_here=1.0, strip_gap=2, strip_length=16,
                    obstacle=(1.0, 0.0, 0.0), gap=gap, length=7,
                )
                action = advisor.act(view([CLEAR, here, CLEAR], scroll=197.0), None, now=1.0)
                self.assertEqual(action == JUMP, remaining >= params.jump_rise_s / 2)

    def test_dodges_into_a_free_lane_when_the_jump_after_a_strip_is_blocked(self):
        # Run 120229Z: a strip ending too close to its cone blocked the jump; lane 2 was free, yet the car stayed.
        params = AdvisorParams(
            steady_lanes=True, manual_vault=True, strip_jump_commit_s=0.3, early_post_strip_jump=True,
        )
        advisor = StrategyAdvisor(params)
        gap = 18 + 197 * (params.strip_clear_s + params.jump_rise_s / 2 + 0.003)
        here = lane(strip_here=1.0, strip_gap=2, strip_length=16, obstacle=(1.0, 0.0, 0.0), gap=gap, length=7)
        action = advisor.act(view([CLEAR, here, CLEAR], scroll=197.0), None, now=1.0)
        self.assertEqual(advisor.note, "strip hold: jump blocked, escape")
        self.assertIn(action, (MOVE_UP, MOVE_DOWN))

    def test_never_commits_a_strip_lane_jump_ahead_while_the_car_is_still_outside_that_lane(self):
        # Runs 124912Z and 13 more of 10 Dec 2026: a strip-lane jump committed 0.56 s ahead from the lane before the
        # strip's left the car blind and keyless in that lane until it hit the cone there.
        params = AdvisorParams(
            steady_lanes=True, strip_trail_only=True, vault=False, early_post_strip_jump=True,
            strip_jump_commit_s=0.3,
        )
        advisor = StrategyAdvisor(params)
        scroll = 193.0
        end = 0.17 * scroll
        strip = lane(strip_gap=end - 15, strip_length=15, obstacle=(1.0, 0.0, 0.0), gap=end + 0.2 * scroll, length=7)
        action = advisor.act(view([CLEAR, CLEAR, strip], scroll=scroll), None, now=1.0)
        self.assertNotEqual(action, JUMP)
        self.assertIsNone(advisor._last_jump_at)

    def test_a_blocked_strip_lane_jump_does_not_hold_the_jump_over_the_cars_own_cone(self):
        # Run 125753Z: the strip's cone in the next lane followed too closely to jump, yet it held the car's own jump.
        params = AdvisorParams(steady_lanes=True, strip_trail_only=True, vault=False, early_post_strip_jump=True)
        advisor = StrategyAdvisor(params)
        scroll = 184.0
        rival = lane(gap=30, length=28)
        cone = lane(obstacle=(1.0, 0.0, 0.0), gap=0.15 * scroll, length=7)
        tail = advisor._strip_clear_s(scroll) + 0.02
        strip = lane(strip_gap=60, strip_length=17, obstacle=(1.0, 0.0, 0.0), gap=77 + tail * scroll, length=6)
        action = advisor.act(view([rival, cone, strip], scroll=scroll), None, now=1.0)
        self.assertNotEqual(advisor.note, "strip lane: jump held")
        self.assertEqual(action, JUMP)

    def test_times_a_jump_off_a_strip_due_within_strip_jump_commit_s_from_this_look_rather_than_waiting(self):
        # Runs 055808Z and 060015Z: the look after such a wait came off a stale frame 0.2 s late, too late for the cone.
        def jump_off(commit):
            advisor = StrategyAdvisor(AdvisorParams(strip_jump_commit_s=commit))
            strip_lane = lane(strip_here=1.0, strip_gap=1, strip_length=14, obstacle=(1.0, 0.0, 0.0), gap=67, length=7)
            return advisor.act(view([CLEAR, strip_lane, CLEAR], scroll=176.0), None, now=1.0), advisor

        # The key is due 0.24 s after this look, more than 1.5 steps off.
        self.assertEqual(jump_off(None)[0], STAY)
        self.assertEqual(jump_off(0.2)[0], STAY)
        action, advisor = jump_off(0.3)
        self.assertEqual(action, JUMP)
        params = advisor.params
        self.assertAlmostEqual(advisor.press_delay_s + params.input_latency_s, 67 / 176 - params.strip_jump_lead_s, places=3)

    # Run 203437Z: looks at the first strip (time, scroll, gap, length) while the car speeds up from the start.
    OPENING_STRIP_LOOKS = (
        (2.48, 25, 213, 4), (2.61, 25, 207, 10), (2.73, 25, 200, 17), (2.85, 25, 194, 18), (2.98, 34, 187, 18),
        (3.10, 34, 180, 17), (3.22, 34, 172, 18), (3.34, 40, 165, 18), (3.45, 51, 157, 18), (3.57, 51, 150, 18),
        (3.70, 53, 142, 18), (3.82, 56, 133, 19), (3.95, 60, 124, 18), (4.07, 60, 116, 18), (4.19, 64, 107, 18),
        (4.31, 64, 98, 18), (4.43, 65, 88, 18), (4.55, 66, 79, 18), (4.67, 72, 70, 17), (4.79, 72, 61, 17),
        (4.92, 74, 50, 18), (5.04, 76, 40, 17), (5.15, 77, 30, 17), (5.27, 76, 20, 18), (5.39, 77, 10, 18),
    )

    def test_keeps_one_strip_in_mind_while_the_car_speeds_up_towards_it(self):
        # Each faster scroll reading predicts the strip earlier; the earlier predictions are not further strips.
        advisor = StrategyAdvisor()
        for now, scroll, gap, length in self.OPENING_STRIP_LOOKS:
            road = view([CLEAR, CLEAR, lane(strip=(1.0, 0.0, 0.0), strip_gap=gap, strip_length=length)], scroll=scroll)
            advisor._note_strip_times(road, now)

        self.assertEqual(len(advisor._strip_times[2]), 1)
        self.assertAlmostEqual(advisor._strip_times[2][0][1], 5.39 + 28 / 77, places=3)

    def test_rides_a_slow_strip_for_longer_before_leaving_it(self):
        # Run 203437Z: at 77-85 px/s a key 0.1 s after the strip's end passed the front of the car clipped it.
        params = AdvisorParams()
        advisor = StrategyAdvisor(params)
        for now, scroll, gap, length in self.OPENING_STRIP_LOOKS:
            road = view([CLEAR, CLEAR, lane(strip=(1.0, 0.0, 0.0), strip_gap=gap, strip_length=length)], scroll=scroll)
            advisor._note_strip_times(road, now)
        end = 5.39 + 28 / 77

        self.assertGreaterEqual(advisor._strip_clear_at(2, 5.79, 5.79), end + params.strip_clear_px / 77 - 1e-9)

    def test_escapes_a_strip_rather_than_jumping_before_its_end_for_a_cone_too_close_behind(self):
        # Run 025351Z: the next cone arrives 0.05 s after the strip ends, less than the full-strip clearance
        # plus the minimum jump lead. A shortened key gap must not make a strip-clipping jump permissible.
        advisor = StrategyAdvisor()
        cones = ((1.6, 7), (2.25, 7))
        keys = drive(advisor, [((), ()), ((), ()), (cones, ((2.0, 32),))], player=1, looks=16)

        self.assertEqual([action for action, _, _ in keys], [MOVE_DOWN, MOVE_UP])
        self.assertIsNone(advisor._last_jump_at)

    def test_jumps_a_cone_before_a_strip_in_its_lane_rather_than_leaving_the_lane(self):
        def ahead(cone_s, strip_s):
            # At racing speed, where a jump lands 0.58 s after its key.
            gaps = dict(gap=176 * cone_s, strip_gap=176 * strip_s)
            cone_and_strip = lane(obstacle=(0.0, 1.0, 0.0), length=7, strip=(0.0, 0.0, 1.0), **gaps)
            return view([CLEAR, cone_and_strip, CLEAR], scroll=176.0)

        # Jumping 0.1 s before the cone lands the car 0.58 s after the key, before the strip arrives.
        self.assertEqual(StrategyAdvisor().act(ahead(0.8, 1.5), None, now=1.0), STAY)
        advisor = StrategyAdvisor()
        self.assertEqual(advisor.act(ahead(0.3, 1.0), None, now=1.0), JUMP)
        params = advisor.params
        self.assertAlmostEqual(advisor.press_delay_s + params.input_latency_s, 0.3 - params.strip_jump_lead_s, places=3)
        # A cone too close to the strip to land before it is dodged as usual.
        self.assertIn(StrategyAdvisor().act(ahead(0.8, 1.0), None, now=1.0), (MOVE_UP, MOVE_DOWN))

    def test_times_a_move_onto_a_strip_for_once_a_cone_before_it_has_left_that_lane(self):
        # A cone in lane 2 is beside the car from 1.6 s until 2.03 s, and a strip arrives there at 2.5 s.
        advisor = StrategyAdvisor()
        params = advisor.params
        for tick in range(12):
            now = 1.0 + 0.1 * tick
            cone = dict(obstacle=(0.0, 1.0, 0.0), gap=60 - 10 * tick, length=7) if tick <= 2 else {}
            lanes = [CLEAR, CLEAR, lane(strip=(0.0, 0.0, 1.0), strip_gap=150 - 10 * tick, **cone)]
            action = advisor.act(view(lanes), None, now)
            if action != STAY:
                break
        # Not moved early to jump the cone, nor held back once it has gone. The car's body reaches the next lane
        # about 0.08 s after the key reaches the game (calibrated over 194 runs), so the cone has cleared by then.
        self.assertEqual(action, MOVE_DOWN)
        landed = now + advisor.press_delay_s + params.input_latency_s
        self.assertGreaterEqual(landed + 0.08, 2.03 - 1e-9)
        self.assertLess(landed, 2.03 + 0.1)

    def test_leaves_the_lane_for_an_obstacle_once_the_strip_has_ended(self):
        ended = [lane(strip=(0.0, 1.0, 1.0)), lane(obstacle=(1.0, 0.0, 0.0), gap=50), CLEAR]

        self.assertIn(StrategyAdvisor().act(view(ended), None, now=1.0), (MOVE_UP, MOVE_DOWN))

    def test_takes_a_strip_with_a_cone_just_behind_it_and_does_not_dodge_off_it(self):
        # The cone comes 0.3 s after the strip has passed: too soon for the lane to count as free, but it is
        # jumped once the strip is done. At racing speed, where a jump lands 0.58 s after its key.
        strip_then_cone = lane(strip=(1.0, 0.0, 0.0), strip_gap=0.6 * 176, gap=1.3 * 176, length=6)
        self.assertEqual(StrategyAdvisor().act(view([strip_then_cone, CLEAR, CLEAR], scroll=176.0), None, now=1.0), MOVE_UP)

        lined_up = lane(strip=(1.0, 0.0, 0.0), strip_gap=0.15 * 176, gap=0.4 * 176, length=6)
        # This cone leaves no full-strip jump window with strip_pass_s and strip_clear_s: escape, do not jump.
        self.assertIn(
            StrategyAdvisor().act(view([CLEAR, lined_up, CLEAR], scroll=176.0), None, now=1.0),
            (MOVE_UP, MOVE_DOWN),
        )

    def test_dodges_onto_a_strip_that_passes_before_that_lanes_own_cone(self):
        # Neither neighbour is free for a whole dodge, but the strip lane's cone comes only after the strip.
        strip_lane = lane(strip=(1.0, 0.0, 0.0), strip_gap=50, strip_length=20, gap=150, length=6)
        lanes = [strip_lane, lane(obstacle=(0.0, 1.0, 0.0), gap=120, length=6), lane(obstacle=(1.0, 0.0, 0.0), gap=60, length=6)]

        self.assertEqual(StrategyAdvisor().act(view(lanes), None, now=1.0), MOVE_UP)

    def test_takes_a_strip_at_slow_speed_with_a_cone_too_long_to_jump_just_behind_it(self):
        # Start of run 153813Z: at 72 px/s a cone takes longer to pass than a jump stays up, and it comes 0.3 s
        # after the strip; there is time to ride the whole strip and dodge it at the last moment.
        strip_then_cone = lane(strip=(1.0, 0.0, 0.0), strip_gap=30, strip_length=18, gap=70, length=7)

        self.assertEqual(StrategyAdvisor().act(view([strip_then_cone, CLEAR, CLEAR], scroll=72.0), None, now=1.0), MOVE_UP)

    def test_stays_in_a_trail_until_the_car_ahead_is_close(self):
        drafting = HudState(drafting=True)
        lanes = [CLEAR, lane(trail_here=1.0, obstacle=(0.0, 1.0, 0.0), gap=100), CLEAR]

        self.assertEqual(StrategyAdvisor().act(view(lanes), drafting, now=1.0), STAY)
        lanes[1] = lane(trail_here=1.0, obstacle=(1.0, 0.0, 0.0), gap=40)
        self.assertIn(StrategyAdvisor().act(view(lanes), drafting, now=1.0), (MOVE_UP, MOVE_DOWN))

    def test_does_not_dodge_into_a_neighbour_that_would_need_dodging_at_once(self):
        lanes = [CLEAR, lane(obstacle=(0.0, 0.0, 1.0), gap=185, length=6), lane(strip=(0.0, 0.0, 1.0), gap=180, length=6)]

        self.assertEqual(StrategyAdvisor().act(view(lanes, scroll=GAME_SCROLL), None, now=1.0), MOVE_UP)

    def test_crosses_the_middle_lane_to_a_clear_far_lane_instead_of_jumping(self):
        advisor = StrategyAdvisor()
        pair = lane(obstacle=(0.0, 1.0, 0.0), gap=100, length=10)
        self.assertEqual(advisor.act(view([CLEAR, pair, pair], player=2, scroll=GAME_SCROLL), None, now=1.0), MOVE_UP)

        closer = lane(obstacle=(1.0, 0.0, 0.0), gap=40, length=10)
        self.assertEqual(advisor.act(view([CLEAR, closer, closer], scroll=GAME_SCROLL), None, now=1.375), MOVE_UP)

    def test_crosses_toward_the_far_lane_only_once_the_middle_lanes_cone_clears_in_time(self):
        # From lane 0, with a cone due at 2.8 s and the far lane clear, a cone in the middle lane clears the car at
        # 1.62 s: 0.08 s after a key sent at the 1.5 s look would reach the game. Cones clearing 0.05-0.10 s after
        # the key were hit 2.5-4.5% of the time.
        advisor = StrategyAdvisor()
        params = advisor.params
        cone = 7.0
        middle_clears = 1.62
        lanes = [([(2.8, cone)], []), ([(middle_clears - (cone + PLAYER_LENGTH_PX) / GAME_SCROLL, cone)], []), ([], [])]

        keys = drive(advisor, lanes, player=0, looks=8)

        action, sent, _gap = keys[0]
        self.assertEqual(action, MOVE_DOWN)
        self.assertGreaterEqual(sent + params.input_latency_s + params.enter_lane_s - params.plan_margin_s, middle_clears)

    def test_holds_a_trail_longer_behind_a_rival_closing_slower_than_the_road(self):
        drafting = HudState(drafting=True)

        def behind(gap):
            return view([CLEAR, lane(trail_here=1.0, obstacle=(1.0, 0.0, 0.0), gap=gap), CLEAR], scroll=GAME_SCROLL)

        advisor = StrategyAdvisor()
        for index, gap in enumerate((110.0, 97.5, 85.0, 72.5, 60.0)):
            self.assertEqual(advisor.act(behind(gap), drafting, now=1.0 + index * 0.125), STAY)
        # Timed at the road's speed, the same rival 60 px ahead would already mean leaving.
        self.assertIn(StrategyAdvisor().act(behind(60.0), drafting, now=1.5), (MOVE_UP, MOVE_DOWN))

    def test_holds_the_lane_behind_a_rivals_trail_before_drafting_registers(self):
        behind_rival = lane(trail=1.0, obstacle=(0.0, 1.0, 0.0), gap=100)
        no_trail = lane(obstacle=(0.0, 1.0, 0.0), gap=100)

        self.assertEqual(StrategyAdvisor().act(view([CLEAR, behind_rival, CLEAR]), None, now=1.0), STAY)
        self.assertIn(StrategyAdvisor().act(view([CLEAR, no_trail, CLEAR]), None, now=1.0), (MOVE_UP, MOVE_DOWN))

    def test_stays_lined_up_for_a_strip_that_arrives_before_the_obstacle(self):
        strip_first = lane(strip=(1.0, 0.0, 0.0), strip_gap=20, obstacle=(0.0, 1.0, 0.0), gap=100)
        obstacle_only = lane(obstacle=(0.0, 1.0, 0.0), gap=100)

        self.assertEqual(StrategyAdvisor().act(view([CLEAR, strip_first, CLEAR]), None, now=1.0), STAY)
        self.assertIn(StrategyAdvisor().act(view([CLEAR, obstacle_only, CLEAR]), None, now=1.0), (MOVE_UP, MOVE_DOWN))

    def test_heads_for_the_likely_next_strip_lane_once_a_strip_has_passed(self):
        advisor = StrategyAdvisor()
        on_bottom_strip = [CLEAR, CLEAR, lane(strip_here=1.0)]

        self.assertEqual(advisor.act(view(on_bottom_strip, player=2), None, now=1.0), STAY)
        self.assertEqual(advisor.predicted_strip_lane(), 1)
        self.assertEqual(advisor.act(view([CLEAR] * 3, player=2), None, now=1.5), MOVE_UP)
        self.assertEqual(StrategyAdvisor().act(view([CLEAR] * 3, player=2), None, now=1.5), STAY)

    def test_drafts_until_the_last_moment_then_switches_just_before_a_strip(self):
        drafting = HudState(drafting=True)
        trail = lane(trail_here=1.0, trail=1.0)
        early = [CLEAR, trail, lane(strip=(1.0, 0.0, 0.0), strip_gap=80)]
        just_in_time = [CLEAR, trail, lane(strip=(1.0, 0.0, 0.0), strip_gap=30)]
        too_far = [CLEAR, trail, lane(strip=(0.0, 0.0, 1.0), strip_gap=400)]

        self.assertEqual(StrategyAdvisor().act(view(early), drafting, now=1.0), STAY)
        self.assertEqual(StrategyAdvisor().act(view(just_in_time), drafting, now=1.0), MOVE_DOWN)
        self.assertEqual(StrategyAdvisor().act(view(too_far), drafting, now=1.0), STAY)

    def test_favours_a_strip_over_a_trail_beside_it(self):
        state = HudState(distance_km=100.0, route_km=1480.0)
        rival_trail = lane(obstacle=(0.0, 0.0, 1.0), trail=1.0, gap=250, length=28)
        later_strip = [rival_trail, CLEAR, lane(strip=(0.0, 0.0, 1.0), strip_gap=250)]
        sooner_strip = [rival_trail, CLEAR, lane(strip=(0.0, 1.0, 0.0), strip_gap=90)]

        for params in (AdvisorParams(), AdvisorParams(steady_lanes=True)):
            with self.subTest(params=params):
                self.assertEqual(StrategyAdvisor(params).act(view(later_strip), state, now=1.0), MOVE_DOWN)
                self.assertEqual(StrategyAdvisor(params).act(view(sooner_strip), state, now=1.0), MOVE_DOWN)

    def test_drafts_a_trail_beside_the_strip_lane_then_switches_back_just_before_the_strip(self):
        # Lined up in lane 0 for a strip reaching the car at 2.0 s, beside a rival in lane 1 level with it.
        advisor = StrategyAdvisor()
        params = advisor.params
        keys: list[tuple[int, float]] = []
        player = 0
        for tick in range(10):
            now = 1.0 + 0.1 * tick
            gap = 160 - GAME_SCROLL * (now - 1.0)
            rival = lane(obstacle=(1.0, 0.0, 0.0), trail=1.0, trail_here=float(gap <= 130), gap=gap, length=40)
            lanes = [lane(strip=(1.0, 0.0, 0.0), strip_gap=gap, strip_length=17), rival, CLEAR]
            state = HudState(distance_km=100.0, route_km=1480.0, drafting=player == 1 and gap <= 130)
            action = advisor.act(view(lanes, player=player, scroll=GAME_SCROLL), state, now)
            if action != STAY:
                keys.append((action, send_time(advisor, keys, now)))
                player += 1 if action == MOVE_DOWN else -1

        # Into the trail, then back late but lined up in time for the whole strip.
        self.assertEqual([action for action, _ in keys], [MOVE_DOWN, MOVE_UP])
        lined_up = keys[1][1] + params.input_latency_s + params.lane_change_s
        self.assertLessEqual(lined_up, 2.0 - 0.05)
        self.assertGreaterEqual(lined_up, 2.0 - 0.2)

    def test_leaves_a_rival_cars_trail_for_a_strip_with_time_to_spare(self):
        # Runs 012248Z and 012529Z drafted a rival car until a look before the deadline to leave its lane for a
        # strip, then found it too late when the next look read the rival nearer than it was. With the strip
        # beside it arriving after the rival would reach the car, it is out of the lane rival_exit_margin_s sooner.
        advisor = StrategyAdvisor()
        params = advisor.params
        keys: list[tuple[int, float]] = []
        player = 1
        for tick in range(8):
            now = 1.2 + 0.1 * tick
            gap = 0.8 * GAME_SCROLL * (2.0 - now)  # reaches the car at 2.0 s
            rival = lane(obstacle=(1.0, 0.0, 0.0), trail=1.0, trail_here=float(player == 1), gap=gap, length=40)
            strip = lane(strip=(1.0, 0.0, 0.0), strip_gap=GAME_SCROLL * (2.3 - now), strip_length=17)
            state = HudState(distance_km=100.0, route_km=1480.0, drafting=player == 1)
            action = advisor.act(view([strip, rival, CLEAR], player=player, scroll=GAME_SCROLL), state, now)
            if action != STAY:
                keys.append((action, send_time(advisor, keys, now)))
                player += 1 if action == MOVE_DOWN else -1

        self.assertEqual([action for action, _ in keys], [MOVE_UP])
        out = keys[0][1] + params.input_latency_s + params.leave_lane_s
        deadline = 2.0 - params.plan_margin_s - params.rival_exit_margin_s
        self.assertLessEqual(out, deadline + 1e-9)
        self.assertGreaterEqual(out, deadline - 0.1)  # still drafting until shortly before

    def test_leaves_a_rival_cars_trail_later_with_a_smaller_trail_rival_margin(self):
        # The strip beside a rival car typically reaches the car 0.16 s after the rival does. Then the margin kept
        # from the rival, not trail_late_switch_s, sets the key: about 0.27 s before the rival in 137 of 301 live
        # exits, against about 0.15 s for the owner's finishing runs.
        default = AdvisorParams()
        smaller = AdvisorParams(trail_rival_margin_s=0.05)

        action, early = leave_rival_trail(default, rival_at=2.0, strip_at=2.16)
        later_action, later = leave_rival_trail(smaller, rival_at=2.0, strip_at=2.16)

        self.assertEqual((action, later_action), (MOVE_UP, MOVE_UP))
        self.assertGreaterEqual(later - early, 0.08)
        out = later + smaller.input_latency_s + smaller.leave_lane_s
        self.assertLessEqual(out, 2.0 - smaller.plan_margin_s - 0.05 + 1e-9)
        # Alone, the late switch cannot move a key that the rival bounds.
        self.assertEqual(leave_rival_trail(AdvisorParams(trail_late_switch_s=-0.05), 2.0, 2.16), (MOVE_UP, early))

    def test_applies_the_trail_rival_margin_only_when_leaving_a_trail(self):
        # 0.16 s before a rival car reaches the car, the default margin leaves no time to plan a switch onto the
        # strip beside it; the smaller one does, but only for a car drafting it.
        def road_at(now):
            gap = 0.8 * GAME_SCROLL * (2.0 - now)
            rival = lane(obstacle=(1.0, 0.0, 0.0), trail=1.0, trail_here=1.0, gap=gap, length=40)
            strip = lane(strip=(1.0, 0.0, 0.0), strip_gap=GAME_SCROLL * (2.3 - now), strip_length=17)
            return view([strip, rival, CLEAR], player=1, scroll=GAME_SCROLL)

        for margin, drafting, planned in ((None, True, False), (0.05, True, True), (0.05, False, False)):
            advisor = StrategyAdvisor(AdvisorParams(trail_rival_margin_s=margin))
            for now in (1.60, 1.68, 1.76, 1.84):  # the rival's closing speed is measured over a few looks
                advisor.obstacles.update(road_at(now), now)
            plan = advisor._strip_plan(1, road_at(1.84).lanes, GAME_SCROLL, 1.84, 0.0, latest=drafting)
            self.assertEqual(plan is not None, planned, (margin, drafting))

    def test_lines_up_later_for_a_strip_with_trail_late_switch_when_the_rival_allows_it(self):
        # A rival car 1.5 s behind the strip does not bound the switch, so its preferred time decides.
        def lined_up(params):
            _action, key = leave_rival_trail(params, rival_at=3.5, strip_at=2.0, looks=20)
            return key + params.input_latency_s + params.lane_change_s - 2.0

        self.assertAlmostEqual(lined_up(AdvisorParams()), -AdvisorParams().strip_late_switch_s, delta=0.02)
        self.assertAlmostEqual(lined_up(AdvisorParams(trail_late_switch_s=-0.05)), 0.05, delta=0.02)
        self.assertAlmostEqual(lined_up(AdvisorParams(trail_rival_margin_s=0.0)), -0.08, delta=0.02)

    def test_keeps_the_trail_exit_timings_unset_by_default_and_within_bounds(self):
        defaults = bound_advisor_params(AdvisorParams())
        wild = bound_advisor_params(AdvisorParams(trail_late_switch_s=-1.0, trail_rival_margin_s=1.0))
        other = bound_advisor_params(AdvisorParams(trail_late_switch_s=1.0, trail_rival_margin_s=-1.0))

        self.assertEqual((defaults.trail_late_switch_s, defaults.trail_rival_margin_s), (None, None))
        self.assertEqual((wild.trail_late_switch_s, wild.trail_rival_margin_s), (-0.10, 0.15))
        self.assertEqual((other.trail_late_switch_s, other.trail_rival_margin_s), (0.15, 0.0))

    def test_keeps_the_ground_long_length_unset_by_default_and_within_bounds(self):
        defaults = bound_advisor_params(AdvisorParams())
        wild = bound_advisor_params(AdvisorParams(ground_long_px=500.0))
        other = bound_advisor_params(AdvisorParams(ground_long_px=5.0))

        self.assertEqual((defaults.ground_long_px, wild.ground_long_px, other.ground_long_px), (None, 60.0, 30.0))

    def test_keeps_the_vault_strip_margin_unset_by_default_and_within_bounds(self):
        defaults = bound_advisor_params(AdvisorParams())
        wild = bound_advisor_params(AdvisorParams(vault_strip_margin_s=5.0))
        other = bound_advisor_params(AdvisorParams(vault_strip_margin_s=-1.0))

        margins = (defaults.vault_strip_margin_s, wild.vault_strip_margin_s, other.vault_strip_margin_s)
        self.assertEqual(margins, (None, 0.5, 0.0))

    def test_keeps_the_side_vault_and_trail_join_hold_unset_by_default_and_within_bounds(self):
        defaults = bound_advisor_params(AdvisorParams())
        wild = bound_advisor_params(AdvisorParams(side_vault_s=5.0, trail_join_hold_s=5.0, opening_vault_s=99.0))
        other = bound_advisor_params(AdvisorParams(side_vault_s=-1.0, trail_join_hold_s=0.0, opening_vault_s=-1.0))

        self.assertEqual((defaults.side_vault_s, defaults.trail_join_hold_s, defaults.opening_vault_s), (None,) * 3)
        self.assertEqual(
            (wild.side_vault_s, wild.trail_join_hold_s, wild.opening_vault_s), (0.2, AdvisorParams.min_hold_s, 30.0)
        )
        self.assertEqual((other.side_vault_s, other.trail_join_hold_s, other.opening_vault_s), (-0.05, 0.3, 0.0))

    def test_stays_on_the_ground_through_an_obstacle_as_long_as_the_ferry_boat_when_asked_to(self):
        # Boxed in at Calais, a jump over the 37 px boat came down on the crate behind it (five of five times), while
        # the boat itself is harmless on the ground. A rival car (26-29 px) is still jumped at the last moment.
        def boxed(length):
            return view([lane(obstacle=(1.0, 0.0, 0.0), gap=30, length=length)] * 3, scroll=GAME_SCROLL)

        guarded = AdvisorParams(ground_long_px=34.0)
        for length, default, asked in ((28, JUMP, JUMP), (37, JUMP, STAY), (60, JUMP, STAY)):
            with self.subTest(length=length):
                self.assertEqual(StrategyAdvisor().act(boxed(length), None, now=1.0), default)
                self.assertEqual(StrategyAdvisor(guarded).act(boxed(length), None, now=1.0), asked)

    def test_times_a_move_onto_a_strip_the_same_with_the_trail_exit_timings_when_not_in_a_trail(self):
        lanes = [((), ()), ((), ()), ((), ((2.5, 17),))]

        def first_key(params):
            keys = drive(StrategyAdvisor(params), lanes, player=1, looks=12)
            return [key[:2] for key in keys[:1]]

        default = first_key(AdvisorParams())

        self.assertEqual([action for action, _ in default], [MOVE_DOWN])
        for params in (
            AdvisorParams(trail_late_switch_s=-0.05),
            AdvisorParams(trail_late_switch_s=0.1),
            AdvisorParams(trail_rival_margin_s=0.0),
        ):
            self.assertEqual(first_key(params), default)

    def test_stays_lined_up_for_a_strip_rather_than_drafting_a_trail_running_alongside_it(self):
        state = HudState(distance_km=100.0, route_km=1480.0)
        strip = lane(strip=(1.0, 0.0, 0.0), strip_gap=160, strip_length=17)
        # The rival reaches the car 0.6 s after the strip does, so its trail is mostly beside the strip.
        alongside = lane(obstacle=(0.0, 0.0, 1.0), trail=1.0, gap=256, length=40)

        self.assertEqual(StrategyAdvisor().act(view([strip, alongside, CLEAR], player=0, scroll=GAME_SCROLL), state, now=1.0), STAY)

    def test_presses_nothing_while_a_lane_change_is_under_way_or_in_the_air(self):
        advisor = StrategyAdvisor()
        blocked_ahead = [CLEAR, lane(obstacle=(1.0, 0.0, 0.0), gap=120), CLEAR]
        self.assertIn(advisor.act(view(blocked_ahead), None, now=10.0), (MOVE_UP, MOVE_DOWN))
        self.assertEqual(advisor.act(view(blocked_ahead), None, now=10.2), STAY)

        advisor = StrategyAdvisor()
        boxed = view([lane(obstacle=(1.0, 0.0, 0.0), gap=40, length=10)] * 3, scroll=GAME_SCROLL)
        self.assertEqual(advisor.act(boxed, None, now=20.0), JUMP)
        self.assertEqual(advisor.act(boxed, None, now=20.3), STAY)

    def test_chases_a_strip_in_a_clear_neighbour_lane(self):
        lanes = [lane(strip=(0.0, 1.0, 0.0), strip_gap=80), CLEAR, CLEAR]

        self.assertEqual(StrategyAdvisor().act(view(lanes), None, now=1.0), MOVE_UP)

    def test_does_not_change_lanes_for_a_trail_or_a_strip_out_of_reach(self):
        trail_only = [lane(trail=1.0, trail_here=1.0), CLEAR, CLEAR]
        distant_strip = [lane(strip=(0.0, 0.0, 1.0), strip_gap=400), CLEAR, CLEAR]

        self.assertEqual(StrategyAdvisor().act(view(trail_only), None, now=1.0), STAY)
        self.assertEqual(StrategyAdvisor().act(view(distant_strip), None, now=1.0), STAY)

    def test_joins_a_trail_behind_a_rival_car_throughout_the_route(self):
        trail = [lane(obstacle=(0.0, 0.0, 1.0), trail=1.0, gap=200, length=28), CLEAR, CLEAR]
        rival_close = [lane(obstacle=(0.0, 1.0, 0.0), trail=1.0, gap=80, length=28), CLEAR, CLEAR]
        early, late = HudState(distance_km=100.0, route_km=1480.0), HudState(distance_km=1000.0, route_km=1480.0)

        self.assertEqual(StrategyAdvisor().act(view(trail), early, now=1.0), MOVE_UP)
        self.assertEqual(StrategyAdvisor().act(view(trail), late, now=1.0), MOVE_UP)
        self.assertEqual(StrategyAdvisor().act(view(rival_close), early, now=1.0), STAY)

    def test_prefers_a_safe_trail_lane_to_a_clear_lane_after_the_first_half(self):
        state = HudState(distance_km=1000.0, route_km=1480.0)
        lanes = [CLEAR, lane(obstacle=(1.0, 0.0, 0.0), gap=100, length=7), lane(trail=1.0)]

        self.assertEqual(StrategyAdvisor().act(view(lanes), state, now=1.0), MOVE_DOWN)

    def test_leaves_a_rival_trail_at_the_first_free_lane_before_being_cornered(self):
        drafting = HudState(drafting=True, distance_km=100.0, route_km=1480.0)
        closing = [CLEAR, lane(obstacle=(0.0, 1.0, 0.0), trail=1.0, trail_here=1.0, gap=140, length=28), CLEAR]

        self.assertIn(StrategyAdvisor().act(view(closing, scroll=GAME_SCROLL), drafting, now=1.0), (MOVE_UP, MOVE_DOWN))

    def test_stays_put_when_nothing_is_gained(self):
        self.assertEqual(StrategyAdvisor().act(view([CLEAR] * 3), None, now=1.0), STAY)
        self.assertEqual(StrategyAdvisor().act(LaneView.empty(), None, now=1.0), STAY)

    def test_chases_a_reachable_strip_ahead_of_a_trail_even_in_busy_traffic(self):
        strip_and_trail = lane(strip=(0.0, 0.0, 0.7), strip_gap=150, trail=1.0)
        busy = [strip_and_trail, CLEAR, lane(obstacle=(0.0, 1.0, 1.0))]
        trail_beside_strip = [lane(trail=1.0, obstacle=(0.0, 0.0, 1.0), gap=200, length=28), CLEAR, lane(strip=(1.0, 0.0, 0.0), strip_gap=80)]

        self.assertEqual(StrategyAdvisor().act(view(busy), None, now=1.0), MOVE_UP)
        self.assertEqual(StrategyAdvisor().act(view(trail_beside_strip), None, now=1.0), MOVE_DOWN)

    def test_heads_across_two_lanes_for_a_strip_with_time_for_both_changes(self):
        # Lined up 0.42 s after the first key at the earliest: input latency, sequence_gap_s and a lane change.
        reachable = [lane(strip=(0.0, 1.0, 0.0), strip_gap=150), CLEAR, CLEAR]
        just_reachable = [lane(strip=(1.0, 0.0, 0.0), strip_gap=40), CLEAR, CLEAR]
        too_soon = [lane(strip=(1.0, 0.0, 0.0), strip_gap=25), CLEAR, CLEAR]

        self.assertEqual(StrategyAdvisor().act(view(reachable, player=2), None, now=1.0), MOVE_UP)
        self.assertEqual(StrategyAdvisor().act(view(just_reachable, player=2), None, now=1.0), MOVE_UP)
        self.assertEqual(StrategyAdvisor().act(view(too_soon, player=2), None, now=1.0), STAY)

    def test_crosses_the_middle_lane_through_a_gap_in_its_traffic_onto_a_strip(self):
        # From lane 0: a cone is beside the car in lane 1 from 1.25 s until 1.68 s, too soon to cross ahead of it,
        # and a strip reaches lane 2 at 3.5 s.
        advisor = StrategyAdvisor()
        params = advisor.params
        keys: list[tuple[int, float]] = []
        key_gaps: list[float | None] = []
        player = 0
        for tick in range(20):
            now = 1.0 + 0.1 * tick
            middle = lane(obstacle=(1.0, 0.0, 0.0), gap=25 - 10 * tick, length=7) if tick < 2 else CLEAR
            lanes = [CLEAR, middle, lane(strip=(0.0, 0.0, 1.0), strip_gap=250 - 10 * tick)]
            action = advisor.act(view(lanes, player=player), None, now)
            if action != STAY:
                keys.append((action, send_time(advisor, keys, now)))
                key_gaps.append(advisor.key_gap_s)
                player += 1

        self.assertEqual([action for action, _ in keys], [MOVE_DOWN, MOVE_DOWN])
        (_, first), (_, second) = keys
        # In the middle lane only once the cone has left it, and out again sequence_gap_s later.
        self.assertGreaterEqual(first + params.input_latency_s + params.enter_lane_s, 1.68)
        self.assertEqual(key_gaps, [None, params.sequence_gap_s])
        self.assertAlmostEqual(second - first, params.sequence_gap_s, places=6)

    def test_keeps_to_a_crossing_once_in_the_middle_lane_when_its_next_cone_reads_nearer(self):
        # Run 025324Z: from lane 2 onto the strip in lane 0 at 1.9 s, through the gap in lane 1 between a cone
        # clearing the car at 1.44 s and one reaching it at 1.63 s. Once the car is in lane 1, the second cone
        # reads 2.4 px nearer: dropping the crossing would hold the car in front of it for the whole key cooldown,
        # so the second key still follows sequence_gap_s after the first.
        advisor = StrategyAdvisor()
        params = advisor.params
        keys: list[tuple[int, float]] = []
        key_gaps: list[float | None] = []
        player = 2
        for tick in range(8):
            now = 1.0 + 0.1 * tick
            gaps = [GAME_SCROLL * (at - now) for at in (1.15, 1.6275)]
            if keys:
                gaps[1] -= 2.4
            seen = [(gap, 10.0) for gap in gaps if gap >= 20]
            cones = lane(obstacle=(1.0, 0.0, 0.0), gap=seen[0][0], length=10, behind=tuple(seen[1:])) if seen else CLEAR
            strip = lane(strip=(0.0, 1.0, 0.0), strip_gap=GAME_SCROLL * (1.9 - now), strip_length=48)
            action = advisor.act(view([strip, cones, CLEAR], player=player, scroll=GAME_SCROLL), None, now)
            if action != STAY:
                keys.append((action, send_time(advisor, keys, now)))
                key_gaps.append(advisor.key_gap_s)
                player += {MOVE_UP: -1, MOVE_DOWN: 1}.get(action, 0)

        self.assertEqual([action for action, _ in keys[:2]], [MOVE_UP, MOVE_UP])
        (_, first), (_, second) = keys[:2]
        self.assertEqual(key_gaps[1], params.sequence_gap_s)
        self.assertAlmostEqual(second - first, params.sequence_gap_s, places=6)

    def test_does_not_start_across_two_lanes_when_the_middle_lane_gives_no_way_through_in_time(self):
        # The cone in lane 1 is beside the car from 1.25 s until 1.68 s: too soon to cross ahead of it, and leaving
        # it too late for the car to be lined up in lane 2 for the strip at 1.8 s.
        cone = lane(obstacle=(1.0, 0.0, 0.0), gap=25, length=7)
        lanes = [CLEAR, cone, lane(strip=(0.0, 1.0, 0.0), strip_gap=80)]

        self.assertEqual(StrategyAdvisor().act(view(lanes, player=0), None, now=1.0), STAY)

    # Boxed in, the car jumps a cone at 1.30 s, landing at 1.645 s; aligned cones in the other lanes, a strip
    # behind one of them, and what comes after landing leave it no time to move onto the strip from the ground.
    def test_steers_onto_a_strip_in_the_air_when_landing_leaves_no_time_to_move_onto_it(self):
        # Lined up for the strip in lane 2 at 1.70 s only with a key sent by 1.56 s, and a second cone in lane 1
        # at 1.80 s would keep the car jumping there. The game takes lane keys in the air, and the jump clears the
        # cone in lane 2 as well, so the car moves over it before it lands.
        advisor = StrategyAdvisor()
        params = advisor.params
        lanes = [
            ([(1.30, 28.0)], []),
            ([(1.30, 8.0), (1.80, 8.0)], []),
            ([(1.30, 8.0)], [(1.70, 48.0)]),
        ]
        keys = drive(advisor, lanes, player=1, looks=12, start=1.05)

        self.assertEqual([action for action, *_ in keys[:2]], [JUMP, MOVE_DOWN])
        (_, jump, _), (_, move, gap) = keys[:2]
        self.assertEqual(gap, params.sequence_gap_s)
        self.assertGreaterEqual(move - jump, params.sequence_gap_s - 1e-9)
        self.assertLess(move, jump + params.airborne_s)
        # Then it rides the strip to its end at 2.0 s.
        self.assertTrue(all(sent + params.input_latency_s >= 2.0 + params.strip_clear_s for _, sent, _ in keys[2:]))

    def test_leaves_a_move_onto_a_strip_until_it_has_landed_while_that_is_still_in_time(self):
        lanes = [
            ([(1.30, 28.0)], []),
            ([(1.30, 8.0)], []),
            ([(1.30, 8.0)], [(2.05, 48.0)]),
        ]
        advisor = StrategyAdvisor()
        keys = drive(advisor, lanes, player=1, looks=8, start=1.05)

        self.assertEqual([action for action, *_ in keys[:2]], [JUMP, MOVE_DOWN])
        (_, jump, _), (_, move, _) = keys[:2]
        self.assertGreaterEqual(move, jump + advisor.params.airborne_s)

    def test_steers_onto_a_strip_in_the_air_when_a_move_after_landing_would_only_just_beat_the_next_cone(self):
        # The car lands at 1.685 s and the first look on the ground, at 1.72 s, could still move it out of lane 1
        # just before the cone there at 1.82 s, but with too little to spare for that look to read it nearer.
        advisor = StrategyAdvisor()
        lanes = [
            ([(1.30, 28.0)], []),
            ([(1.30, 8.0), (1.82, 8.0)], []),
            ([(1.30, 8.0)], [(2.05, 48.0)]),
        ]
        keys = drive(advisor, lanes, player=1, looks=12, start=1.02)

        self.assertEqual([action for action, *_ in keys[:2]], [JUMP, MOVE_DOWN])
        (_, jump, _), (_, move, _) = keys[:2]
        self.assertLess(move, jump + advisor._air_s())

    def test_crosses_two_lanes_in_the_air_onto_a_strip_before_a_rival_reaches_the_middle_one(self):
        # From lane 2 to the strip in lane 0 at 1.70 s, with a rival car reaching the middle lane at 1.85 s.
        advisor = StrategyAdvisor()
        params = advisor.params
        lanes = [
            ([(1.30, 8.0)], [(1.70, 48.0)]),
            ([(1.30, 8.0), (1.85, 28.0)], []),
            ([(1.30, 8.0), (1.80, 8.0)], []),
        ]
        keys = drive(advisor, lanes, player=2, looks=12, start=1.05)

        self.assertEqual([action for action, *_ in keys[:3]], [JUMP, MOVE_UP, MOVE_UP])
        (_, jump, _), (_, first, first_gap), (_, second, second_gap) = keys[:3]
        self.assertEqual((first_gap, second_gap), (params.sequence_gap_s, params.sequence_gap_s))
        self.assertAlmostEqual(second - first, params.sequence_gap_s, places=6)
        self.assertLess(second, jump + params.airborne_s)
        self.assertLessEqual(second + params.input_latency_s + params.leave_lane_s, 1.85)
        self.assertTrue(all(sent + params.input_latency_s >= 2.0 + params.strip_clear_s for _, sent, _ in keys[3:]))

    def test_ferry_two_lane_air_crossing_requires_extra_clearance_from_a_long_obstacle(self):
        advisor = StrategyAdvisor()
        advisor._kmh = 400.0
        advisor._last_jump_at = 1.0
        road = view([CLEAR, CLEAR, lane(strip_gap=128, strip_length=30)], player=0, scroll=GAME_SCROLL)
        advisor.obstacles.update(road, 1.0)
        with (
            mock.patch.object(advisor.obstacles, "windows", side_effect=lambda i: [(1.26, 1.45)] if i == 1 else []),
            mock.patch.object(advisor.obstacles, "long_windows", side_effect=lambda i: [(1.26, 1.45)] if i == 1 else []),
        ):
            advisor._state = HudState(distance_km=1198.0, route_km=1480)
            before_ferry = advisor._strip_plan(0, road.lanes, GAME_SCROLL, 1.0, 0.18, latest=False, air=True)
            advisor._state = HudState(distance_km=1210.0, route_km=1480)
            carrying_ferry = advisor._strip_plan(0, road.lanes, GAME_SCROLL, 1.0, 0.18, latest=False, air=True)
            advisor._state = HudState(distance_km=1239.0, route_km=1480)
            after_ferry = advisor._strip_plan(0, road.lanes, GAME_SCROLL, 1.0, 0.18, latest=False, air=True)
        self.assertIsNotNone(before_ferry)
        self.assertIsNone(carrying_ferry)
        self.assertIsNotNone(after_ferry)

    def test_ferry_air_crossing_accepts_a_long_obstacle_clear_of_the_extra_margin(self):
        advisor = StrategyAdvisor()
        advisor._state = HudState(distance_km=1210.0, route_km=1480)
        advisor._kmh, advisor._last_jump_at = 400.0, 1.0
        road = view([CLEAR, CLEAR, lane(strip_gap=128, strip_length=30)], player=0, scroll=GAME_SCROLL)
        advisor.obstacles.update(road, 1.0)
        for leave, must_wait in ((1.13, True), (1.11, False)):
            with self.subTest(leave=leave), \
                 mock.patch.object(advisor.obstacles, "windows", return_value=[]), \
                 mock.patch.object(
                     advisor.obstacles, "long_windows",
                     side_effect=lambda i: [(1.0, leave)] if i == 1 else [],
                 ):
                plan = advisor._strip_plan(0, road.lanes, GAME_SCROLL, 1.0, 0.18, latest=False, air=True)
            self.assertIsNotNone(plan)
            self.assertEqual(plan[0] > 0.18, must_wait)

    def test_ferry_air_crossing_rechecks_the_target_before_the_second_key(self):
        advisor = StrategyAdvisor()
        advisor._state = HudState(distance_km=1210.0, route_km=1480)
        advisor._kmh, advisor._last_jump_at = 400.0, 1.0
        advisor._crossing = (1, 2, 1.18)
        with (
            mock.patch.object(advisor.obstacles, "blocked", return_value=False),
            mock.patch.object(advisor.obstacles, "long_windows", return_value=[(1.3, 1.45)]),
        ):
            self.assertIsNone(advisor._cross(1, 1.18, 0.125))
        self.assertIsNone(advisor._crossing)

    def test_finishes_a_strip_it_can_no_longer_see_before_moving_to_the_next(self):
        # A strip passing beside the car is hard to see, so when its end passes is remembered from earlier looks.
        advisor = StrategyAdvisor()
        for now, gap in ((10.0, 20), (10.1, 10)):
            ahead = [lane(strip=(1.0, 0.0, 0.0), strip_gap=gap, strip_length=20), CLEAR, CLEAR]
            self.assertEqual(advisor.act(view(ahead, player=0), None, now=now), STAY)

        # Its end passes the car at 10.4 s and at 100 px/s takes strip_clear_px longer to clear it: no key may
        # reach the game before 10.56 s.
        def next_strip(gap):
            return view([CLEAR, lane(strip=(0.0, 1.0, 0.0), strip_gap=gap), CLEAR], player=0)

        self.assertEqual(advisor.act(next_strip(80), None, now=10.3), STAY)
        self.assertEqual(advisor.act(next_strip(60), None, now=10.5), MOVE_DOWN)
        clear = 10.4 + advisor.params.strip_clear_px / SCROLL
        self.assertGreaterEqual(10.5 + advisor.press_delay_s + advisor.params.input_latency_s, clear - 1e-9)

    def test_does_not_reverse_a_trail_move_straight_away(self):
        advisor = StrategyAdvisor()
        trail_up = [lane(trail=1.0, obstacle=(0.0, 0.0, 1.0), gap=200, length=28), CLEAR, CLEAR]
        trail_down = [CLEAR, lane(trail=1.0, obstacle=(0.0, 0.0, 1.0), gap=200, length=28), CLEAR]

        early = HudState(distance_km=100.0, route_km=1480.0)

        self.assertEqual(advisor.act(view(trail_up, player=1), early, now=10.0), MOVE_UP)
        self.assertEqual(advisor.act(view(trail_down, player=0), early, now=11.6), STAY)

    def test_joins_a_trail_back_the_way_it_came_sooner_given_a_trail_join_hold(self):
        trail_up = [lane(trail=1.0, obstacle=(0.0, 0.0, 1.0), gap=200, length=28), CLEAR, CLEAR]
        trail_down = [CLEAR, lane(trail=1.0, obstacle=(0.0, 0.0, 1.0), gap=200, length=28), CLEAR]
        early = HudState(distance_km=100.0, route_km=1480.0)
        cases = {"default": (None, STAY, STAY), "trail join hold 0.6 s": (0.6, STAY, MOVE_DOWN)}
        for name, (hold, at_once, later) in cases.items():
            with self.subTest(name):
                actions = []
                for now in (10.4, 10.7):
                    advisor = StrategyAdvisor(AdvisorParams(trail_join_hold_s=hold))
                    self.assertEqual(advisor.act(view(trail_up, player=1), early, now=10.0), MOVE_UP)
                    actions.append(advisor.act(view(trail_down, player=0), early, now=now))

                self.assertEqual(actions, [at_once, later])

    def test_dodges_into_the_lane_with_fewer_cones_down_the_line_given_an_ahead_cone_cost(self):
        two_cones = lane(obstacle=(0.0, 0.0, 1.0), gap=200, length=7, behind=((235, 7),))
        one_cone = lane(obstacle=(0.0, 0.0, 1.0), gap=200, length=7)
        lanes = [two_cones, lane(obstacle=(1.0, 0.0, 0.0), gap=120, length=7), one_cone]

        # The zone danger is the same either side, so only counting the cones tells the lanes apart.
        self.assertEqual(StrategyAdvisor().act(view(lanes), None, now=1.0), MOVE_UP)
        self.assertEqual(StrategyAdvisor(AdvisorParams(ahead_cone_cost=0.5)).act(view(lanes), None, now=1.0), MOVE_DOWN)

    def test_moves_to_a_free_lane_with_fewer_cones_ahead_with_nothing_else_to_do_given_an_ahead_cone_cost(self):
        three_cones = lane(obstacle=(0.0, 0.0, 1.0), gap=180, length=7, behind=((200, 7), (220, 7)))
        lanes = [CLEAR, three_cones, lane(obstacle=(0.0, 0.0, 1.0), gap=200, length=7)]

        self.assertEqual(StrategyAdvisor().act(view(lanes), None, now=1.0), STAY)
        self.assertEqual(StrategyAdvisor(AdvisorParams(ahead_cone_cost=0.5)).act(view(lanes), None, now=1.0), MOVE_UP)
        # Not while the cones it would leave behind are too few to make up switch_margin.
        lanes[1] = lane(obstacle=(0.0, 0.0, 1.0), gap=180, length=7)
        self.assertEqual(StrategyAdvisor(AdvisorParams(ahead_cone_cost=0.5)).act(view(lanes), None, now=1.0), STAY)

    def test_steady_lanes_jumps_a_clearable_cone_instead_of_dodging_or_crossing_two_lanes(self):
        params = AdvisorParams(steady_lanes=True)
        for player, road in (
            (1, [([], []), ([(1.9, 7)], []), ([], [])]),
            (0, [([(1.9, 7)], []), ([(1.9, 28)], []), ([], [])]),
        ):
            with self.subTest(player=player):
                old = drive(StrategyAdvisor(), road, player=player, looks=13)
                self.assertIn(old[0][0], (MOVE_UP, MOVE_DOWN))
                keys = drive(StrategyAdvisor(params), road, player=player, looks=13)
                self.assertEqual([action for action, *_ in keys], [JUMP])
                latest = params.airborne_s - params.input_latency_s - params.land_clear_s
                latest -= (7 + PLAYER_LENGTH_PX) / GAME_SCROLL
                lead = 1.9 - keys[0][1] - params.input_latency_s
                self.assertGreaterEqual(lead, params.jump_rise_s)
                self.assertLessEqual(lead, latest)

    def test_steady_lanes_ignores_a_clearer_neighbour_and_an_unseen_predicted_strip(self):
        cones = lane(obstacle=(0.0, 0.0, 1.0), gap=250, length=7, behind=((270, 7), (290, 7)))
        for predicted in (None, 0):
            advisor = StrategyAdvisor(AdvisorParams(ahead_cone_cost=0.5, steady_lanes=True))
            if predicted is not None:
                advisor._last_strip_lane = 1
                advisor.strip_transitions[1][predicted] = 100.0
            self.assertEqual(advisor.act(view([CLEAR, cones, CLEAR]), None, now=1.0), STAY)

    def test_steady_lanes_moves_one_safe_step_toward_the_middle_when_no_plan_takes_priority(self):
        for player, expected in ((0, MOVE_DOWN), (2, MOVE_UP), (1, STAY)):
            with self.subTest(player=player):
                advisor = StrategyAdvisor(AdvisorParams(steady_lanes=True))
                self.assertEqual(advisor.act(view([CLEAR, CLEAR, CLEAR], player=player), None, now=1.0), expected)

    def test_steady_lanes_does_not_move_toward_a_blocked_middle_lane(self):
        middle = lane(obstacle=(1.0, 0.0, 0.0), gap=30, length=28)
        advisor = StrategyAdvisor(AdvisorParams(steady_lanes=True))
        self.assertEqual(advisor.act(view([CLEAR, middle, CLEAR], player=0), None, now=1.0), STAY)

    def test_steady_lanes_joins_a_safe_trail_promptly_after_centering(self):
        early = HudState(distance_km=100.0, route_km=1480.0)
        rival = lane(trail=1.0, obstacle=(0.0, 0.0, 1.0), gap=200, length=28)
        for quick in (False, True):
            params = AdvisorParams(steady_lanes=True, quick_trail_crossing=quick, trail_join_hold_s=0.6)
            for start, center in ((0, MOVE_DOWN), (2, MOVE_UP)):
                for target, join in ((0, MOVE_UP), (2, MOVE_DOWN)):
                    for now in (10.25, 10.36):
                        with self.subTest(quick=quick, start=start, target=target, now=now):
                            advisor = StrategyAdvisor(params)
                            self.assertEqual(advisor.act(view([CLEAR, CLEAR, CLEAR], player=start), early, 10.0), center)
                            lanes = [CLEAR, CLEAR, CLEAR]
                            lanes[target] = rival
                            action = advisor.act(view(lanes, player=1), early, now)
                            self.assertEqual(action, join)
                            self.assertAlmostEqual(
                                send_time(advisor, [(center, 10.0)], now), max(now, 10.0 + params.key_cooldown_s)
                            )

    def test_early_trail_after_centering_does_not_skip_the_next_trail_join_hold(self):
        params = AdvisorParams(steady_lanes=True, quick_trail_crossing=True, trail_join_hold_s=0.6)
        early = HudState(distance_km=100.0, route_km=1480.0)
        trail = lane(trail=1.0, obstacle=(0.0, 0.0, 1.0), gap=200, length=28)
        advisor = StrategyAdvisor(params)
        self.assertEqual(advisor.act(view([CLEAR, CLEAR, CLEAR], player=0), early, 10.0), MOVE_DOWN)
        self.assertEqual(advisor.act(view([trail, CLEAR, CLEAR]), early, 10.36), MOVE_UP)
        self.assertEqual(advisor.act(view([CLEAR, trail, CLEAR], player=0), early, 10.75), STAY)

    def test_early_trail_after_centering_respects_obstacles_and_strips(self):
        params = AdvisorParams(steady_lanes=True, quick_trail_crossing=True, trail_join_hold_s=0.6)
        early = HudState(distance_km=100.0, route_km=1480.0)
        advisor = StrategyAdvisor(params)
        self.assertEqual(advisor.act(view([CLEAR, CLEAR, CLEAR], player=0), early, 10.0), MOVE_DOWN)
        blocked_trail = lane(trail=1.0, obstacle=(1.0, 0.0, 0.0), gap=30, length=28)
        self.assertEqual(advisor.act(view([blocked_trail, CLEAR, CLEAR]), early, 10.36), STAY)

        advisor = StrategyAdvisor(params)
        self.assertEqual(advisor.act(view([CLEAR, CLEAR, CLEAR], player=0), early, 10.0), MOVE_DOWN)
        trail = lane(trail=1.0, obstacle=(0.0, 0.0, 1.0), gap=200, length=28)
        strip = lane(strip=(0.0, 1.0, 0.0), strip_gap=80, strip_length=20)
        self.assertEqual(advisor.act(view([trail, CLEAR, strip]), early, 10.36), MOVE_DOWN)

        advisor = StrategyAdvisor(params)
        self.assertEqual(advisor.act(view([CLEAR, CLEAR, CLEAR], player=0), early, 10.0), MOVE_DOWN)
        self.assertEqual(advisor.act(view([trail, lane(strip_here=1.0), CLEAR]), early, 10.36), STAY)

    def test_early_trail_after_centering_does_not_outlast_manual_input_or_cancellation(self):
        params = AdvisorParams(steady_lanes=True, quick_trail_crossing=True, trail_join_hold_s=0.6)
        early = HudState(distance_km=100.0, route_km=1480.0)
        trail = lane(trail=1.0, obstacle=(0.0, 0.0, 1.0), gap=200, length=28)
        for interrupted in ("manual input", "cancellation"):
            with self.subTest(interrupted=interrupted):
                advisor = StrategyAdvisor(params)
                self.assertEqual(advisor.act(view([CLEAR, CLEAR, CLEAR], player=0), early, 10.0), MOVE_DOWN)
                if interrupted == "manual input":
                    self.assertEqual(
                        advisor.act(view([CLEAR, CLEAR, CLEAR]), early, 10.15, manual_actions=(JUMP,)), STAY
                    )
                else:
                    advisor.cancel_manual_overlap()
                self.assertEqual(advisor.act(view([trail, CLEAR, CLEAR]), early, 10.36), STAY)

    def test_steady_lanes_holds_between_optional_trail_joins_but_not_for_a_rival_escape(self):
        params = AdvisorParams(steady_lanes=True, trail_join_hold_s=0.6)
        early = HudState(distance_km=100.0, route_km=1480.0)
        rival = lane(trail=1.0, obstacle=(0.0, 0.0, 1.0), gap=250, length=28)
        for elapsed, expected in ((0.7, STAY), (2.1, MOVE_DOWN)):
            advisor = StrategyAdvisor(params)
            self.assertEqual(advisor.act(view([rival, CLEAR, CLEAR]), early, now=10.0), MOVE_UP)
            self.assertEqual(
                advisor.act(view([CLEAR, rival, CLEAR], player=0), early, now=10.0 + elapsed), expected
            )
        advisor = StrategyAdvisor(params)
        self.assertEqual(advisor.act(view([rival, CLEAR, CLEAR]), early, now=10.0), MOVE_UP)
        close = lane(obstacle=(1.0, 0.0, 0.0), gap=50, length=28)
        self.assertEqual(advisor.act(view([close, CLEAR, CLEAR], player=0), early, now=10.4), MOVE_DOWN)

    def test_strip_trail_only_never_starts_a_vault_or_post_strip_rival_jump(self):
        params = AdvisorParams(strip_trail_only=True, steady_lanes=True)
        keys, _, _ = VaultTests().drive(params=params)
        self.assertNotIn(JUMP, [action for action, _ in keys])

        # Cones in the car's lane and the far lane force a jump while a rival passes above: jump only, no lane keys.
        keys, _, _ = VaultTests().drive(extra=VaultTests.cones_ahead([1, 2], 2.2), params=params)
        self.assertEqual([action for action, _ in keys], [JUMP])

        advisor = StrategyAdvisor(replace(
            params, early_post_strip_jump=True, manual_vault=True, manual_trail_assist=True,
        ))
        here = lane(strip_here=1.0, strip_gap=1, strip_length=14)
        self.assertEqual(advisor.act(view([lane(gap=20, length=35), here, CLEAR], scroll=176), None, 1.0), STAY)
        self.assertIsNone(advisor._last_jump_at)

    def test_strip_trail_only_keeps_early_post_strip_jump_timing_for_own_lane_obstacle(self):
        advisor = StrategyAdvisor(AdvisorParams(
            strip_trail_only=True, steady_lanes=True, early_post_strip_jump=True, strip_jump_commit_s=0.3,
            manual_vault=True,
        ))
        here = lane(
            strip_here=1.0, strip_gap=1, strip_length=14,
            obstacle=(1.0, 0.0, 0.0), gap=55, length=7,
        )
        self.assertEqual(advisor.act(view([CLEAR, here, CLEAR], scroll=176.0), None, now=1.0), JUMP)
        clear = 15 / 176 + advisor._strip_clear_s(176)
        reach = advisor.press_delay_s + advisor.params.input_latency_s
        self.assertAlmostEqual(reach - clear, 0.005)

    def test_strip_trail_only_joins_a_trail_without_the_lane_hold(self):
        early = HudState(distance_km=100.0, route_km=1480.0)
        rival = lane(trail=1.0, obstacle=(0.0, 0.0, 1.0), gap=250, length=28)
        for only, expected in ((False, STAY), (True, MOVE_DOWN)):
            with self.subTest(strip_trail_only=only):
                advisor = StrategyAdvisor(AdvisorParams(steady_lanes=True, strip_trail_only=only))
                advisor._strip_seen = True  # past the opening, where trails wait for the first strip
                self.assertEqual(advisor.act(view([rival, CLEAR, CLEAR]), early, now=10.0), MOVE_UP)
                self.assertEqual(advisor.act(view([CLEAR, rival, CLEAR], player=0), early, now=10.4), expected)

    def test_strip_trail_only_skips_a_trail_that_would_need_a_two_lane_exit(self):
        # 10 of 80 runs on 8 Dec 2026 lost a strip after a last-moment two-lane move out of a trail.
        early = HudState(distance_km=100.0, route_km=1480.0)
        rival = lane(trail=1.0, obstacle=(0.0, 0.0, 1.0), gap=250, length=28)
        far_strip = lane(strip_gap=SCROLL * 4.0, strip_length=40)  # in sight, but too far off to plan for yet
        cases = (
            # (lanes, car's lane, lane the next strip most likely appears in, expected key)
            ([rival, CLEAR, CLEAR], 1, 2, STAY),
            ([rival, CLEAR, CLEAR], 1, 1, MOVE_UP),
            ([rival, CLEAR, far_strip], 1, 0, STAY),
            ([rival, CLEAR, CLEAR], 2, 2, STAY),
            ([rival, CLEAR, CLEAR], 2, 1, MOVE_UP),
        )
        for lanes, player, predicted, expected in cases:
            with self.subTest(player=player, predicted=predicted, strip_in_sight=lanes[2] is far_strip):
                advisor = StrategyAdvisor(AdvisorParams(strip_trail_only=True, steady_lanes=True))
                advisor._strip_seen = True
                advisor._last_strip_lane = 1
                advisor.strip_transitions[1] = [0.0, 0.0, 0.0]
                advisor.strip_transitions[1][predicted] = 100.0
                self.assertEqual(advisor.act(view(lanes, player=player), early, now=10.0), expected)

    def test_strip_trail_only_drafts_a_rival_until_the_last_safe_moment(self):
        rival_at = 2.5

        def lead(params):
            advisor = StrategyAdvisor(params)
            for tick in range(16):
                now = 1.0 + 0.1 * tick
                rival = lane(
                    obstacle=(1.0, 0.0, 0.0), trail=1.0, trail_here=1.0, gap=GAME_SCROLL * (rival_at - now), length=28
                )
                state = HudState(distance_km=100.0, route_km=1480.0, drafting=True)
                if advisor.act(view([CLEAR, rival, CLEAR], player=1, scroll=GAME_SCROLL), state, now) != STAY:
                    return rival_at - send_time(advisor, [], now) - params.input_latency_s
            return None

        params = AdvisorParams(strip_trail_only=True, steady_lanes=True)
        late = lead(params)
        self.assertIsNotNone(late)
        self.assertGreaterEqual(late, params.lane_change_s + params.late_dodge_margin_s)
        self.assertLessEqual(
            late, params.lane_change_s + params.late_dodge_margin_s + params.rival_exit_margin_s + 0.1 + 1e-9
        )
        self.assertGreater(lead(AdvisorParams(steady_lanes=True)), late + 0.3)

    def test_strip_trail_only_yields_to_the_players_keys_for_the_rest_of_a_jump(self):
        params = AdvisorParams(strip_trail_only=True, steady_lanes=True)
        advisor = StrategyAdvisor(params)
        self.assertEqual(advisor.act(view([CLEAR, CLEAR, CLEAR], player=1), None, 1.0, manual_actions=(JUMP,)), STAY)
        # The player's jump is still in the air, and then their lane is held; with no middle-lane preference, it
        # stays held after that too.
        self.assertEqual(advisor.act(view([CLEAR, CLEAR, CLEAR], player=0), None, 1.4, manual_actions=(MOVE_UP,)), STAY)
        self.assertEqual(advisor.act(view([CLEAR, CLEAR, CLEAR], player=0), None, 1.9), STAY)
        self.assertEqual(advisor.act(view([CLEAR, CLEAR, CLEAR], player=0), None, 3.5), STAY)

    def test_strip_trail_only_times_jumps_from_the_strip_lane_while_a_strip_is_in_sight(self):
        # Owner request (Dec 2026): with a strip in sight, jumps follow the obstacle after the strip in its lane,
        # even while the player holds the car in another lane.
        params = AdvisorParams(strip_trail_only=True, steady_lanes=True, early_post_strip_jump=True)
        advisor = StrategyAdvisor(params)
        strip_at, strip_px, cone_at, own_cone_at = 1.6, 32.0, 2.1, 1.7
        strip_end = strip_at + strip_px / GAME_SCROLL
        jumps = []
        for tick in range(16):
            now = 1.0 + 0.05 * tick
            own = CLEAR
            if GAME_SCROLL * (own_cone_at - now) >= 20:
                own = lane(obstacle=(1.0, 0.0, 0.0), gap=GAME_SCROLL * (own_cone_at - now), length=7)
            kwargs = {}
            if now < strip_at:
                kwargs.update(strip=(0.0, 1.0, 0.0), strip_gap=GAME_SCROLL * (strip_at - now), strip_length=strip_px)
            elif now < strip_end:
                kwargs["strip_here"] = 1.0
            if GAME_SCROLL * (cone_at - now) >= 20:
                kwargs.update(obstacle=(1.0, 0.0, 0.0), gap=GAME_SCROLL * (cone_at - now), length=7)
            action = advisor.act(
                view([own, lane(**kwargs), CLEAR], player=0, scroll=GAME_SCROLL), None, now, manual_actions=(MOVE_UP,)
            )
            if action == JUMP:
                jumps.append(now + advisor.press_delay_s)
        self.assertEqual(len(jumps), 1)
        self.assertGreaterEqual(jumps[0], strip_end)
        self.assertLess(jumps[0], cone_at - params.min_jump_lead_s)

    def test_strip_trail_only_heads_for_a_trail_two_lanes_away_instead_of_the_middle(self):
        early = HudState(distance_km=100.0, route_km=1480.0)
        rival = lane(trail=1.0, obstacle=(0.0, 0.0, 1.0), gap=400, length=28)
        params = AdvisorParams(strip_trail_only=True, steady_lanes=True)
        advisor = StrategyAdvisor(params)
        advisor._strip_seen = True
        self.assertEqual(advisor.act(view([CLEAR, CLEAR, rival], player=0), early, now=10.0), MOVE_DOWN)
        self.assertEqual(advisor.act(view([CLEAR, CLEAR, rival], player=1), early, now=10.4), MOVE_DOWN)
        # Without a trail in sight, an edge lane is held rather than left for the middle.
        advisor = StrategyAdvisor(params)
        self.assertEqual(advisor.act(view([CLEAR, CLEAR, CLEAR], player=2), early, now=10.0), STAY)

    def test_strip_trail_only_waits_for_the_first_strip_before_chasing_a_trail(self):
        # 20 of 80 runs on 8 Dec 2026 followed a trail up at 1.1 s, then could not cross back to a bottom-lane strip.
        early = HudState(distance_km=0.0, route_km=1480.0)
        rival = lane(trail=1.0, obstacle=(0.0, 0.0, 1.0), gap=250, length=28)
        advisor = StrategyAdvisor(AdvisorParams(strip_trail_only=True, steady_lanes=True))
        self.assertEqual(advisor.act(view([rival, CLEAR, CLEAR]), early, now=1.0), STAY)
        # Once a strip is in sight, a trail beside its lane may be joined.
        self.assertEqual(advisor.act(view([rival, lane(strip_gap=300, strip_length=40), CLEAR]), early, now=1.4), MOVE_UP)

    def test_strip_trail_only_stays_in_lane_over_a_cone_only_with_a_clear_landing(self):
        # 24 of 37 hits on 8 Dec 2026 came from a lane change and second jump straight after such a jump.
        params = AdvisorParams(strip_trail_only=True, steady_lanes=True)
        for second, first_key in ((2.4, MOVE_UP), (3.2, JUMP)):
            with self.subTest(second=second):
                road = [([], []), ([(1.8, 6), (second, 6)], []), ([], [])]
                keys = drive(StrategyAdvisor(params), road, player=1, looks=16)
                self.assertEqual(keys[0][0], first_key)

    def test_strip_trail_only_leaves_a_trail_early_for_a_strip(self):
        strip_at, rival_at = 1.5, 3.0
        for player, minimum in ((1, 0.4), (0, 0.6)):
            with self.subTest(player=player):
                params = AdvisorParams(strip_trail_only=True, steady_lanes=True)
                advisor = StrategyAdvisor(params)
                advisor._strip_seen = True
                sent = None
                for tick in range(15):
                    now = 0.1 * tick
                    lanes = [CLEAR, CLEAR, CLEAR]
                    lanes[player] = lane(
                        obstacle=(1.0, 0.0, 0.0), trail=1.0, trail_here=1.0, gap=GAME_SCROLL * (rival_at - now),
                        length=28,
                    )
                    lanes[2] = lane(strip_gap=GAME_SCROLL * (strip_at - now), strip_length=40)
                    state = HudState(distance_km=100.0, route_km=1480.0, drafting=True)
                    if advisor.act(view(lanes, player=player, scroll=GAME_SCROLL), state, now) == MOVE_DOWN:
                        sent = now + advisor.press_delay_s
                        break
                self.assertIsNotNone(sent)
                line_up = params.input_latency_s + (2 - player - 1) * params.sequence_gap_s + params.lane_change_s
                self.assertGreaterEqual(strip_at - (sent + line_up), minimum - 1e-9)

    def test_strip_trail_only_never_moves_into_a_lane_with_an_obstacle_due_during_the_lane_change(self):
        # Runs 084949Z and 085401Z: lane keys into a lane with a cone beside or about to reach the car.
        params = AdvisorParams(strip_trail_only=True, steady_lanes=True)
        cone_at, passed = 1.2, 1.2 + (6 + PLAYER_LENGTH_PX) / GAME_SCROLL
        for own in ([], [(1.3, 6)]):
            with self.subTest(own=own):
                road = [([(cone_at, 6)], [(cone_at, 60)]), (own, []), ([], [])]
                keys = drive(StrategyAdvisor(params), road, player=1, looks=12)
                early = [
                    sent for action, sent, _ in keys
                    if action == MOVE_UP and sent + params.input_latency_s + params.lane_change_s
                    + params.lane_land_clear_s > cone_at and sent < passed
                ]
                self.assertEqual(early, [])
                if own:
                    # The car's own cone is jumped, or dodged into the clear lane below, instead.
                    self.assertIn(keys[0][0], (JUMP, MOVE_DOWN))

    def test_strip_trail_only_leaves_a_lane_for_a_strip_well_before_the_cone_in_it(self):
        # Runs 234714Z and 234536Z (8 Dec 2026, ferry): strip-plan moves that left the lane about 0.05 s before a cone
        # in it were hit; the car now has to be out of the lane strip_exit_margin_s before the cone.
        params = AdvisorParams(strip_trail_only=True, steady_lanes=True)
        now = 1.0
        for cone_s, plan in ((0.15, False), (0.25, True)):
            with self.subTest(cone_s=cone_s):
                advisor = StrategyAdvisor(params)
                advisor._strip_seen = True
                road = view(
                    [
                        CLEAR,
                        lane(obstacle=(1.0, 0.0, 0.0), gap=GAME_SCROLL * cone_s, length=6),
                        lane(strip=(0.0, 1.0, 0.0), strip_gap=GAME_SCROLL * 0.83, strip_length=16),
                    ],
                    player=1,
                    scroll=GAME_SCROLL,
                )
                advisor.act(road, None, now)
                found = advisor._strip_plan(1, road.lanes, GAME_SCROLL, now, 0.0, latest=True)
                self.assertEqual(found is not None, plan)
                if found is not None:
                    out = now + found[0] + params.input_latency_s + params.leave_lane_s
                    self.assertLessEqual(out, now + cone_s - params.strip_exit_margin_s + 1e-9)

    def test_strip_trail_only_jumps_if_a_cone_will_hit_before_the_strip_can_be_cleared(self):
        advisor = StrategyAdvisor(AdvisorParams(strip_trail_only=True, steady_lanes=True))
        here = lane(strip_here=1.0, obstacle=(1.0, 0.0, 0.0), gap=41, length=7)
        blocked = lane(obstacle=(1.0, 0.0, 0.0), gap=20, length=28)

        self.assertEqual(advisor.act(view([blocked, here, blocked], scroll=176.0), None, now=1.0), JUMP)

    def test_strip_trail_only_leaves_a_strip_earlier_when_a_cone_is_not_jumpable(self):
        params = AdvisorParams(strip_trail_only=True, steady_lanes=True)
        advisor = StrategyAdvisor(params)
        road = [([], []), ([(1.8, 35)], [(0.5, 140)]), ([], [])]

        keys = drive(advisor, road, player=1, looks=15, start=1.0, step=0.1)
        move = next((sent for action, sent, _gap in keys if action in (MOVE_UP, MOVE_DOWN)), None)

        self.assertIsNotNone(move)
        self.assertGreaterEqual(1.8 - move, params.lane_change_s + 0.15 + 0.1 - 0.01)

    def test_strip_trail_only_jumps_a_cone_in_the_players_lane_once_their_jump_can_rejump(self):
        # Runs 085122Z and 085529Z: the player's vault landed in front of a cone while the advisor still held off.
        params = AdvisorParams(strip_trail_only=True, steady_lanes=True)
        advisor = StrategyAdvisor(params)
        cone_at = 1.9
        keys = []
        for tick in range(9):
            now = 1.0 + 0.1 * tick
            gap = GAME_SCROLL * (cone_at - now)
            own = lane(obstacle=(1.0, 0.0, 0.0), gap=gap, length=6) if gap >= 20 else CLEAR
            manual = (JUMP,) if tick == 0 else ()
            action = advisor.act(view([CLEAR, own, CLEAR], player=1, scroll=GAME_SCROLL), None, now, manual)
            if action != STAY:
                keys.append((action, send_time(advisor, keys, now)))

        self.assertEqual([action for action, _ in keys], [JUMP])
        reach = keys[0][1] + params.input_latency_s
        self.assertGreaterEqual(keys[0][1], 1.0 + advisor._rejump_s() - 1e-9)
        self.assertLessEqual(reach, cone_at - params.jump_rise_s)
        self.assertGreaterEqual(reach, cone_at - advisor._latest_lead(1) - 1e-9)

    def test_strip_trail_only_jumps_after_a_manual_vault_and_lane_change_finish(self):
        params = AdvisorParams(strip_trail_only=True, steady_lanes=True)
        advisor = StrategyAdvisor(params)
        cone_at = 1.9
        jumps = []
        for tick in range(10):
            now = 1.0 + 0.1 * tick
            gap = GAME_SCROLL * (cone_at - now)
            own = lane(obstacle=(1.0, 0.0, 0.0), gap=gap, length=6) if gap >= 20 else CLEAR
            manual = (JUMP, MOVE_UP) if tick == 0 else ()
            action = advisor.act(view([own, CLEAR, CLEAR], player=0, scroll=GAME_SCROLL), None, now, manual)
            if action == JUMP:
                jumps.append(now + advisor.press_delay_s)

        self.assertEqual(len(jumps), 1)
        self.assertGreaterEqual(jumps[0], 1.0 + advisor._rejump_s() - 1e-9)

    def test_steady_lanes_with_quick_trail_crossing_uses_the_short_trail_join_hold(self):
        params = AdvisorParams(steady_lanes=True, quick_trail_crossing=True, trail_join_hold_s=0.6)
        early = HudState(distance_km=100.0, route_km=1480.0)
        rival = lane(trail=1.0, obstacle=(0.0, 0.0, 1.0), gap=250, length=28)
        advisor = StrategyAdvisor(params)
        self.assertEqual(advisor.act(view([rival, CLEAR, CLEAR]), early, now=10.0), MOVE_UP)
        self.assertEqual(advisor.act(view([CLEAR, rival, CLEAR], player=0), early, now=10.4), STAY)
        self.assertEqual(advisor.act(view([CLEAR, rival, CLEAR], player=0), early, now=10.7), MOVE_DOWN)

        road = [([], []), ([(1.9, 7)], []), ([], [])]
        self.assertEqual([action for action, *_ in drive(StrategyAdvisor(params), road, player=1, looks=13)], [JUMP])

    def test_steady_lanes_with_quick_trail_crossing_considers_the_short_hold_for_far_trails(self):
        params = AdvisorParams(
            steady_lanes=True, quick_trail_crossing=True, trail_join_hold_s=0.6, trail_reach_lanes=2,
        )
        advisor = StrategyAdvisor(params)
        road = view([CLEAR, CLEAR, lane(trail=1.0, gap=220, length=28)], player=0)
        advisor.obstacles.update(road, 1.0)
        self.assertEqual(advisor._far_trail_step(0, road.lanes, [float("inf"), float("inf"), 2.2], 1.0), 1)

    def test_steady_lanes_keeps_visible_strip_plans_and_safe_trail_jumps(self):
        road = [([], [(1.8, 17)]), ([(1.9, 7)], []), ([], [])]
        self.assertEqual(
            drive(StrategyAdvisor(AdvisorParams(steady_lanes=True)), road, player=1, looks=12),
            drive(StrategyAdvisor(), road, player=1, looks=12),
        )
        params = AdvisorParams(trail_stay_jump=True)
        for rival_at in (3.2, 1.85):
            self.assertEqual(
                draft_over_cone(replace(params, steady_lanes=True), rival_at=rival_at),
                draft_over_cone(params, rival_at=rival_at),
            )

    def test_drafts_a_trail_two_lane_changes_from_a_strip_then_crosses_late_given_a_trail_reach_of_two(self):
        # In the middle lane, with a rival car in lane 0 reaching the car at 2.4 s and a strip in lane 2 at 2.2 s.
        def keys(params):
            advisor = StrategyAdvisor(params)
            sent: list[tuple[int, float]] = []
            player = 1
            for tick in range(10):
                now = 1.0 + 0.1 * tick
                gap = GAME_SCROLL * (2.4 - now)
                rival = lane(obstacle=(1.0, 0.0, 0.0), trail=1.0, trail_here=float(gap <= 130), gap=gap, length=28)
                strip = lane(strip=(1.0, 0.0, 0.0), strip_gap=GAME_SCROLL * (2.2 - now), strip_length=17)
                state = HudState(distance_km=100.0, route_km=1480.0, drafting=player == 0 and gap <= 130)
                action = advisor.act(view([rival, CLEAR, strip], player=player, scroll=GAME_SCROLL), state, now)
                if action != STAY:
                    sent.append((action, send_time(advisor, sent, now)))
                    player += 1 if action == MOVE_DOWN else -1
            return sent

        self.assertEqual([action for action, _ in keys(AdvisorParams())], [MOVE_DOWN])
        reach = AdvisorParams(trail_reach_lanes=2)
        detour = keys(reach)

        self.assertEqual([action for action, _ in detour], [MOVE_UP, MOVE_DOWN, MOVE_DOWN])
        self.assertAlmostEqual(detour[2][1] - detour[1][1], reach.sequence_gap_s, delta=1e-9)
        lined_up = detour[2][1] + reach.input_latency_s + reach.lane_change_s
        self.assertLessEqual(lined_up, 2.2 - 0.05)
        self.assertGreaterEqual(lined_up, 2.2 - 0.2)

    def test_steps_into_the_middle_lane_toward_a_trail_in_the_far_edge_lane_given_a_trail_reach_of_two(self):
        early = HudState(distance_km=100.0, route_km=1480.0)

        def keys(params, middle_cone=None):
            advisor = StrategyAdvisor(params)
            sent, player = [], 2
            for now in (1.0, 1.3, 1.6):
                rival = lane(obstacle=(0.0, 0.0, 1.0), trail=1.0, gap=250 - SCROLL * (now - 1.0), length=28)
                middle = CLEAR if middle_cone is None else lane(gap=middle_cone - SCROLL * (now - 1.0), length=7)
                action = advisor.act(view([rival, middle, CLEAR], player=player), early, now)
                if action != STAY:
                    sent.append(action)
                    player += 1 if action == MOVE_DOWN else -1
            return sent

        reach = AdvisorParams(trail_reach_lanes=2, trail_join_hold_s=0.6)
        self.assertEqual(keys(AdvisorParams(trail_join_hold_s=0.6)), [])
        # Into the middle lane, then into the trail once the trail-join hold has passed.
        self.assertEqual(keys(reach), [MOVE_UP, MOVE_UP])
        # Not into a middle lane with a cone coming before the car would be out of it again.
        self.assertEqual(keys(reach, middle_cone=90), [])

    def test_crosses_to_a_far_trail_then_returns_in_time_for_the_strip(self):
        params = AdvisorParams(
            steady_lanes=True, manual_vault=True, trail_reach_lanes=2,
            trail_late_switch_s=0.02, trail_rival_margin_s=0.05,
        )
        advisor = StrategyAdvisor(params)
        keys = []
        player = 0
        strip_at = 2.2
        for tick in range(13):
            now = 1.0 + tick * 0.1
            strip = lane(strip=(1.0, 0.0, 0.0), strip_gap=GAME_SCROLL * (strip_at - now), strip_length=17)
            rival = lane(
                obstacle=(1.0, 0.0, 0.0), trail=1.0, trail_here=1.0,
                gap=GAME_SCROLL * (2.4 - now), length=28,
            )
            state = HudState(distance_km=100.0, route_km=1480.0, velocity_kmh=360.0, drafting=player == 2)
            action = advisor.act(view([strip, CLEAR, rival], player=player, scroll=GAME_SCROLL), state, now)
            if action != STAY:
                keys.append((action, send_time(advisor, keys, now)))
                player += {MOVE_UP: -1, MOVE_DOWN: 1}.get(action, 0)

        self.assertEqual([key for key, _ in keys], [MOVE_DOWN, MOVE_DOWN, MOVE_UP, MOVE_UP])
        self.assertAlmostEqual(keys[1][1] - keys[0][1], params.sequence_gap_s)
        self.assertAlmostEqual(keys[3][1] - keys[2][1], params.sequence_gap_s)
        self.assertLessEqual(keys[3][1] + params.input_latency_s + params.lane_change_s, strip_at)
        self.assertGreaterEqual(keys[2][1] - keys[1][1], params.detour_draft_s)

    def test_detours_to_a_cone_blocked_trail_and_returns_for_the_full_strip(self):
        params = AdvisorParams(
            steady_lanes=True, manual_vault=True, trail_reach_lanes=2,
            trail_late_switch_s=0.02, trail_rival_margin_s=0.05, trail_cone_jump=True,
        )
        strip_at, cone_at, rival_at = 2.8, 1.8, 3.8
        for trail_lane in (1, 2):
            with self.subTest(trail_lane=trail_lane):
                advisor = StrategyAdvisor(params)
                keys, player = [], 0
                for tick in range(19):
                    now = 1.0 + tick * 0.1
                    strip = lane(strip=(1.0, 0.0, 0.0), strip_gap=GAME_SCROLL * (strip_at - now), strip_length=17)
                    ahead = [(0.8 * GAME_SCROLL * (rival_at - now), 28)]
                    if GAME_SCROLL * (cone_at - now) >= 20:
                        ahead.insert(0, (GAME_SCROLL * (cone_at - now), 7))
                    trail = lane(
                        trail=1.0, trail_here=1.0, gap=ahead[0][0], length=ahead[0][1],
                        behind=tuple(ahead[1:]),
                    )
                    lanes = [strip, CLEAR, CLEAR]
                    lanes[trail_lane] = trail
                    state = HudState(distance_km=100.0, route_km=1480.0, velocity_kmh=360.0, drafting=player == trail_lane)
                    action = advisor.act(view(lanes, player=player, scroll=GAME_SCROLL), state, now)
                    if action != STAY:
                        keys.append((action, send_time(advisor, keys, now), advisor.note))
                        player += {MOVE_UP: -1, MOVE_DOWN: 1}.get(action, 0)

                self.assertEqual(
                    [key for key, _, _ in keys],
                    [MOVE_DOWN] * trail_lane + [JUMP] + [MOVE_UP] * trail_lane,
                )
                self.assertAlmostEqual(keys[0][1], 1.0)
                jump = keys[trail_lane][1] + params.input_latency_s
                self.assertGreaterEqual(cone_at - jump, params.min_jump_lead_s)
                lined_up = keys[-1][1] + params.input_latency_s + params.lane_change_s
                self.assertLessEqual(lined_up, strip_at)
                self.assertGreaterEqual(lined_up, strip_at - 0.1)

    def test_cone_trail_detour_requires_a_safe_jump_and_full_strip_return(self):
        params = AdvisorParams(
            steady_lanes=True, manual_vault=True, trail_reach_lanes=2,
            trail_late_switch_s=0.02, trail_rival_margin_s=0.05, trail_cone_jump=True,
        )
        state = HudState(distance_km=100.0, route_km=1480.0, velocity_kmh=360.0)
        strip = lane(strip=(1.0, 0.0, 0.0), strip_gap=288, strip_length=17)
        trail = lane(trail=1.0, trail_here=1.0, gap=128, length=7, behind=((358.4, 28),))
        cases = (
            (replace(params, trail_cone_jump=False), [strip, CLEAR, trail]),
            (params, [strip, lane(gap=24, length=7), trail]),
            (params, [strip, CLEAR, lane(trail=1.0, trail_here=1.0, gap=64, length=7, behind=((358.4, 28),))]),
            (params, [lane(strip_gap=176, strip_length=17), CLEAR, trail]),
            (params, [strip, CLEAR, replace(trail, strip_here=1.0)]),
            (
                replace(params, trail_rival_margin_s=0.15),
                [strip, CLEAR, replace(trail, obstacles=((128, 7), (130, 28)))],
            ),
        )
        for case_params, lanes in cases:
            with self.subTest(lanes=lanes, enabled=case_params.trail_cone_jump):
                advisor = StrategyAdvisor(case_params)
                road = view(lanes, player=0, scroll=GAME_SCROLL)
                advisor.obstacles.update(road, 1.0)
                advisor._note_strip_times(road, 1.0)
                advisor._kmh = state.velocity_kmh
                press = 1.0 + case_params.input_latency_s
                until = [advisor.obstacles.until(index, press) for index in range(3)]
                self.assertIsNone(advisor._trail_detour(0, road.lanes, road.scroll_px_s, 1.0, 0.0, press, until))

    def test_joins_a_cone_blocked_trail_before_any_strip_is_visible(self):
        params = AdvisorParams(
            steady_lanes=True, manual_vault=True, trail_reach_lanes=2,
            trail_rival_margin_s=0.05, trail_cone_jump=True, trail_stay_jump=True,
        )
        for trail_lane in (1, 2):
            with self.subTest(trail_lane=trail_lane):
                advisor = StrategyAdvisor(params)
                keys, player = [], 0
                for tick in range(10):
                    now = 1.0 + tick * 0.1
                    ahead = [(0.8 * GAME_SCROLL * (3.4 - now), 28)]
                    if GAME_SCROLL * (1.8 - now) >= 20:
                        ahead.insert(0, (GAME_SCROLL * (1.8 - now), 7))
                    trail = lane(
                        trail=1.0, trail_here=1.0, gap=ahead[0][0], length=ahead[0][1],
                        behind=tuple(ahead[1:]),
                    )
                    lanes = [CLEAR, CLEAR, CLEAR]
                    lanes[trail_lane] = trail
                    state = HudState(distance_km=100.0, route_km=1480.0, velocity_kmh=360.0, drafting=player == trail_lane)
                    action = advisor.act(view(lanes, player=player, scroll=GAME_SCROLL), state, now)
                    if action != STAY:
                        keys.append((action, send_time(advisor, keys, now)))
                        player += {MOVE_UP: -1, MOVE_DOWN: 1}.get(action, 0)

                self.assertEqual([key for key, _ in keys], [MOVE_DOWN] * trail_lane + [JUMP])
                self.assertAlmostEqual(keys[0][1], 1.0)
                if trail_lane == 2:
                    self.assertAlmostEqual(keys[1][1] - keys[0][1], params.sequence_gap_s)

    def test_cone_trail_entry_requires_a_clear_crossing_and_safe_jump(self):
        params = AdvisorParams(steady_lanes=True, manual_vault=True, trail_reach_lanes=2, trail_stay_jump=True)
        state = HudState(distance_km=100.0, route_km=1480.0, velocity_kmh=360.0)
        trail = lane(trail=1.0, trail_here=1.0, gap=128, length=7, behind=((307, 28),))
        cases = (
            [CLEAR, lane(gap=24, length=7), trail],
            [CLEAR, CLEAR, replace(trail, obstacle_gap=48, obstacles=((48, 7), (307, 28)))],
            [CLEAR, CLEAR, replace(trail, strip_here=1.0)],
            [
                lane(gap=176, length=7),
                replace(trail, obstacles=((128, 7), (150, 28))),
                lane(gap=176, length=7),
            ],
        )
        for lanes in cases:
            with self.subTest(lanes=lanes):
                advisor = StrategyAdvisor(params)
                road = view(lanes, player=0, scroll=GAME_SCROLL)
                advisor.obstacles.update(road, 1.0)
                advisor._note_strip_times(road, 1.0)
                advisor._state = state
                advisor._kmh = state.velocity_kmh
                press = 1.0 + params.input_latency_s
                self.assertIsNone(
                    advisor._trail_cone_entry(0, road.lanes, road.scroll_px_s, 1.0, 0.0, press, 0.1, [0.0] * 3)
                )

    def test_far_trail_detour_rejects_blocked_crossings_and_insufficient_time(self):
        params = AdvisorParams(
            steady_lanes=True, manual_vault=True, trail_reach_lanes=2,
            trail_late_switch_s=0.02, trail_rival_margin_s=0.05,
        )
        state = HudState(distance_km=100.0, route_km=1480.0, velocity_kmh=360.0)
        rival = lane(obstacle=(1.0, 0.0, 0.0), trail=1.0, trail_here=1.0, gap=224, length=28)
        for middle_gap, strip_gap in ((24, 192), (128, 192), (None, 112)):
            with self.subTest(middle_gap=middle_gap, strip_gap=strip_gap):
                middle = CLEAR if middle_gap is None else lane(
                    obstacle=(1.0, 0.0, 0.0), gap=middle_gap, length=7
                )
                strip = lane(strip=(1.0, 0.0, 0.0), strip_gap=strip_gap, strip_length=17)
                advisor = StrategyAdvisor(params)
                action = advisor.act(view([strip, middle, rival], player=0, scroll=GAME_SCROLL), state, 1.0)
                self.assertNotEqual(action, MOVE_DOWN)
                self.assertIsNone(advisor._crossing)

    def test_jumps_a_cone_in_the_trail_and_switches_late_for_the_strip_after_it_given_a_trail_cone_jump(self):
        # Drafting a rival car in the middle lane, with a cone in its trail at 1.6 s and a strip in the lane above.
        def keys(params, strip_at):
            advisor = StrategyAdvisor(params)
            sent, player = [], 1
            for tick in range(20):
                now = 1.0 + 0.1 * tick
                ahead = [(0.8 * GAME_SCROLL * (3.2 - now), 28)]
                if GAME_SCROLL * (1.6 - now) >= 20:
                    ahead.insert(0, (GAME_SCROLL * (1.6 - now), 7))
                trail = lane(
                    obstacle=(1.0, 0.0, 0.0),
                    trail=1.0,
                    trail_here=1.0,
                    gap=ahead[0][0],
                    length=ahead[0][1],
                    behind=tuple(ahead[1:]),
                )
                strip = CLEAR
                if now <= strip_at:
                    strip = lane(strip=(1.0, 0.0, 0.0), strip_gap=GAME_SCROLL * (strip_at - now), strip_length=17)
                state = HudState(distance_km=100.0, route_km=1480.0, drafting=player == 1)
                action = advisor.act(view([strip, trail, CLEAR], player=player, scroll=GAME_SCROLL), state, now)
                if action != STAY:
                    sent.append((action, send_time(advisor, sent, now), advisor.note))
                    player += {MOVE_UP: -1, MOVE_DOWN: 1}.get(action, 0)
            return sent

        params = AdvisorParams(trail_cone_jump=True)
        early = keys(AdvisorParams(), strip_at=2.4)
        self.assertEqual([action for action, *_ in early], [MOVE_UP])
        self.assertLessEqual(early[0][1] + params.input_latency_s + params.leave_lane_s, 1.6)

        held = keys(params, strip_at=2.4)

        self.assertEqual([(action, note) for action, _, note in held], [(JUMP, "trail cone jump"), (MOVE_UP, None)])
        self.assertAlmostEqual(held[0][1] + params.input_latency_s, 1.6 - params.strip_jump_lead_s, delta=0.01)
        lined_up = held[1][1] + params.input_latency_s + params.lane_change_s
        self.assertGreaterEqual(lined_up, 2.4 - 0.2)
        self.assertLessEqual(lined_up, 2.4 - 0.05)
        # A strip too soon after the cone for a switch from the landing is still left for before the cone.
        self.assertEqual([action for action, *_ in keys(params, strip_at=2.0)], [MOVE_UP])
        # A strip to line up for still comes before staying in the trail over the cone.
        self.assertEqual(keys(AdvisorParams(trail_stay_jump=True), strip_at=2.4), early)

    def test_jumps_a_cone_then_leaves_the_trail_in_air_before_a_close_rival_and_strip(self):
        params = AdvisorParams(
            trail_cone_jump=True, trail_rival_margin_s=0.05, trail_late_switch_s=0.02,
            manual_vault=True, steady_lanes=True,
        )
        cone_at, rival_at, strip_at = 1.6, 2.08, 2.24
        advisor = StrategyAdvisor(params)
        keys, player = [], 1
        for tick in range(13):
            now = 1.0 + tick * 0.1
            ahead = [(0.8 * GAME_SCROLL * (rival_at - now), 28)]
            if GAME_SCROLL * (cone_at - now) >= 20:
                ahead.insert(0, (GAME_SCROLL * (cone_at - now), 7))
            trail = lane(
                trail=1.0, trail_here=1.0, gap=ahead[0][0], length=ahead[0][1],
                behind=tuple(ahead[1:]),
            )
            strip = lane(strip_gap=GAME_SCROLL * (strip_at - now), strip_length=17) if now <= strip_at else CLEAR
            state = HudState(distance_km=100.0, route_km=1480.0, velocity_kmh=400.0, drafting=player == 1)
            action = advisor.act(view([strip, trail, CLEAR], player=player, scroll=GAME_SCROLL), state, now)
            if action != STAY:
                keys.append((action, send_time(advisor, keys, now), advisor.note))
                player += {MOVE_UP: -1, MOVE_DOWN: 1}.get(action, 0)

        self.assertEqual([key for key, _, _ in keys], [JUMP, MOVE_UP])
        jump, move = keys
        self.assertGreaterEqual(move[1] - jump[1], params.sequence_gap_s - 1e-9)
        self.assertLess(move[1], jump[1] + air_time_s(params, 400.0))
        self.assertLessEqual(
            move[1] + params.input_latency_s + params.leave_lane_s + params.plan_margin_s + params.trail_rival_margin_s,
            rival_at + 1e-9,
        )
        self.assertLess(jump[1] + air_time_s(params, 400.0), strip_at)
        self.assertLessEqual(move[1] + params.input_latency_s + params.lane_change_s, strip_at)

    def test_air_strip_plan_accepts_one_or_two_frames_after_landing_but_not_at_landing(self):
        params = AdvisorParams()
        advisor = StrategyAdvisor(params)
        advisor._kmh = 400.0
        advisor._last_jump_at = 1.0
        land = 1.0 + air_time_s(params, 400.0)
        for gap, expected in ((-0.01, False), (0.0, False), (0.003, True), (1 / 60, True), (2 / 60, True)):
            with self.subTest(gap=gap):
                now = 1.0
                strip = lane(strip_gap=GAME_SCROLL * (land + gap - now), strip_length=17)
                road = view([strip, CLEAR, CLEAR], player=1, scroll=GAME_SCROLL)
                advisor.obstacles.update(road, now)
                plan = advisor._strip_plan(1, road.lanes, road.scroll_px_s, now, params.sequence_gap_s, latest=True, air=True)
                self.assertEqual(plan is not None, expected)

    def test_trail_jump_and_fast_return_land_just_before_the_strip(self):
        params = AdvisorParams(
            trail_cone_jump=True, trail_rival_margin_s=0.05, trail_late_switch_s=0.005,
            manual_vault=True, steady_lanes=True, trail_reach_lanes=2,
        )
        for trail_lane, kmh in ((1, 400.0), (2, 350.0)):
            for gap in (0.003, 0.02, -0.003):
                with self.subTest(trail_lane=trail_lane, gap=gap):
                    cone_at, rival_at = 1.6, 2.08
                    strip_at = 1.46 + air_time_s(params, kmh) + gap
                    advisor = StrategyAdvisor(params)
                    keys, player = [], trail_lane
                    for tick in range(13):
                        now = 1.0 + tick * 0.1
                        ahead = [(0.8 * GAME_SCROLL * (rival_at - now), 28)]
                        if GAME_SCROLL * (cone_at - now) >= 20:
                            ahead.insert(0, (GAME_SCROLL * (cone_at - now), 7))
                        trail = lane(
                            trail=1.0, trail_here=1.0, gap=ahead[0][0], length=ahead[0][1],
                            behind=tuple(ahead[1:]),
                        )
                        strip = lane(strip_gap=GAME_SCROLL * (strip_at - now), strip_length=17) if now <= strip_at else CLEAR
                        lanes = [strip, CLEAR, CLEAR]
                        lanes[trail_lane] = trail
                        state = HudState(distance_km=100.0, route_km=1480.0, velocity_kmh=kmh, drafting=player == trail_lane)
                        action = advisor.act(view(lanes, player=player, scroll=GAME_SCROLL), state, now)
                        if action != STAY:
                            keys.append((action, send_time(advisor, keys, now)))
                            player += {MOVE_UP: -1, MOVE_DOWN: 1}.get(action, 0)

                    if gap < 0:
                        self.assertNotIn(JUMP, [key for key, _ in keys])
                        continue
                    self.assertEqual([key for key, _ in keys], [JUMP] + [MOVE_UP] * trail_lane)
                    jump, first_move, final_move = keys[0][1], keys[1][1], keys[-1][1]
                    self.assertAlmostEqual(strip_at - (jump + air_time_s(params, kmh)), gap)
                    self.assertLessEqual(
                        first_move + params.input_latency_s + params.leave_lane_s
                        + params.plan_margin_s + params.trail_rival_margin_s,
                        rival_at + 1e-9,
                    )
                    self.assertAlmostEqual(
                        strip_at - (final_move + params.input_latency_s + params.lane_change_s),
                        params.trail_late_switch_s, delta=0.001,
                    )
                    if trail_lane == 2:
                        self.assertAlmostEqual(final_move - first_move, params.sequence_gap_s)

    def test_leaves_a_clear_trail_for_a_strip_just_before_it_arrives(self):
        params = AdvisorParams(trail_reach_lanes=2, trail_late_switch_s=0.005, manual_vault=True)
        strip_at, rival_at = 2.2, 4.0
        for trail_lane in (1, 2):
            with self.subTest(trail_lane=trail_lane):
                advisor = StrategyAdvisor(params)
                keys, player = [], trail_lane
                for tick in range(13):
                    now = 1.0 + tick * 0.1
                    strip = lane(strip_gap=GAME_SCROLL * (strip_at - now), strip_length=17)
                    trail = lane(trail=1.0, trail_here=1.0, gap=0.8 * GAME_SCROLL * (rival_at - now), length=28)
                    lanes = [strip, CLEAR, CLEAR]
                    lanes[trail_lane] = trail
                    state = HudState(distance_km=100.0, route_km=1480.0, drafting=player == trail_lane)
                    action = advisor.act(view(lanes, player=player, scroll=GAME_SCROLL), state, now)
                    if action != STAY:
                        keys.append((action, send_time(advisor, keys, now)))
                        player += {MOVE_UP: -1, MOVE_DOWN: 1}.get(action, 0)

                self.assertEqual([key for key, _ in keys], [MOVE_UP] * trail_lane)
                lined_up = keys[-1][1] + params.input_latency_s + params.lane_change_s
                self.assertAlmostEqual(strip_at - lined_up, params.trail_late_switch_s, delta=0.001)
                if trail_lane == 2:
                    self.assertAlmostEqual(keys[1][1] - keys[0][1], params.sequence_gap_s)

    def test_stays_in_a_trail_over_a_cone_in_it_and_lands_there_given_a_trail_stay_jump(self):
        params = AdvisorParams(trail_stay_jump=True)
        off = draft_over_cone(AdvisorParams(), rival_at=3.2)
        self.assertEqual(off[0][0], MOVE_UP)
        self.assertLess(off[0][1], 1.6 - 0.4)

        stayed = draft_over_cone(params, rival_at=3.2)

        jumped, jumped_at, note, _gap = stayed[0]
        self.assertEqual((jumped, note), (JUMP, "trail stay jump"))
        # The jump key reaches the game in the middle of the window of clean jumps over the cone.
        latest = params.airborne_s - params.input_latency_s - params.land_clear_s - (7 + PLAYER_LENGTH_PX) / GAME_SCROLL
        lead = 1.6 - (jumped_at + params.input_latency_s)
        self.assertAlmostEqual(lead, (params.jump_rise_s + latest) / 2, delta=0.01)
        # The car lands in the trail: it leaves only for the rival car, once landed.
        self.assertTrue(all(at >= jumped_at + params.airborne_s for _action, at, *_ in stayed[1:]))

    def test_leaves_a_trail_in_the_air_before_a_rival_car_close_behind_a_cone_given_a_trail_stay_jump(self):
        params = AdvisorParams(trail_stay_jump=True)
        self.assertEqual(draft_over_cone(AdvisorParams(), rival_at=1.85)[0][0], MOVE_UP)

        (jumped, jumped_at, note, _), (moved, moved_at, out_note, gap) = draft_over_cone(params, rival_at=1.85)

        self.assertEqual((jumped, note), (JUMP, "trail stay jump, out 0"))
        self.assertEqual((moved, out_note, gap), (MOVE_UP, "trail air exit 0", params.sequence_gap_s))
        self.assertGreaterEqual(moved_at - jumped_at, params.sequence_gap_s - 1e-9)
        self.assertLess(moved_at, jumped_at + params.airborne_s)
        out_of_lane = moved_at + params.input_latency_s + params.leave_lane_s
        self.assertLessEqual(out_of_lane + params.plan_margin_s + params.rival_exit_margin_s, 1.85 + 1e-9)
        # Into the other neighbour if a cone comes in the first before the car would be clear of it.
        (_, _, note, _), (moved, *_) = draft_over_cone(params, rival_at=1.85, side_cones=[(0, 1.9)])
        self.assertEqual((note, moved), ("trail stay jump, out 2", MOVE_DOWN))
        # With neither neighbour clear, it leaves the trail before the cone as before.
        blocked = [(0, 2.0), (2, 2.0)]
        self.assertEqual(draft_over_cone(params, 1.85, blocked), draft_over_cone(AdvisorParams(), 1.85, blocked))

    def test_hops_ahead_of_a_cone_given_a_cornered_exit_when_a_rival_car_leaves_no_time_to_get_in_behind_it(self):
        # Runs 055700Z and 060403Z at 903 km: a rival car coming in the car's lane, and a cone in the only neighbour
        # that passes too late for the car to get in behind it with rival_exit_margin_s to spare.
        def keys(params, rival_px=28):
            road = [([(1.5, 6)], []), ([(1.6, 6)], []), ([(1.9, rival_px)], [])]
            return drive(StrategyAdvisor(params), road, player=2, looks=8)

        params = AdvisorParams(cornered_exit=True)
        self.assertNotIn(MOVE_UP, [action for action, *_ in keys(AdvisorParams())])
        (moved, moved_at, _), (jumped, jumped_at, gap) = keys(params)

        self.assertEqual((moved, jumped, gap), (MOVE_UP, JUMP, params.sequence_gap_s))
        out_of_lane = moved_at + params.input_latency_s + params.leave_lane_s
        self.assertLessEqual(out_of_lane + params.plan_margin_s + params.rival_exit_margin_s, 1.9)
        self.assertGreaterEqual(jumped_at - moved_at, params.sequence_gap_s - 1e-9)
        # The jump key reaches the game in the middle of the window of clean jumps over the cone.
        latest = params.airborne_s - params.input_latency_s - params.land_clear_s - (6 + PLAYER_LENGTH_PX) / GAME_SCROLL
        lead = 1.6 - (jumped_at + params.input_latency_s)
        self.assertAlmostEqual(lead, (params.jump_rise_s + latest) / 2, delta=0.01)
        # Not for the ferry boat, which a car on the ground comes to no harm from.
        self.assertEqual(keys(replace(params, ground_long_px=34.0), rival_px=38), [])

    def test_squeezes_in_front_of_a_cone_to_jump_it_sequence_gap_s_after_the_lane_key_given_a_cornered_exit(self):
        # Run 062245Z at 12 km: a rival car 0.19 s off in the car's lane, too close to hop out with time to spare,
        # and a cone 0.33 s off in the neighbour, too soon to jump once the key cooldown has passed.
        def keys(params):
            road = [([], []), ([(1.37, 6)], []), ([(1.23, 28)], [])]
            return drive(StrategyAdvisor(params), road, player=2, looks=6)

        params = AdvisorParams(cornered_exit=True)
        self.assertNotIn(MOVE_UP, [action for action, *_ in keys(AdvisorParams())])
        (moved, moved_at, _), (jumped, jumped_at, gap) = keys(params)

        self.assertEqual((moved, jumped, gap), (MOVE_UP, JUMP, params.sequence_gap_s))
        self.assertGreaterEqual(jumped_at - moved_at, params.sequence_gap_s - 1e-9)
        latest = params.airborne_s - params.input_latency_s - params.land_clear_s - (6 + PLAYER_LENGTH_PX) / GAME_SCROLL
        lead = 1.37 - (jumped_at + params.input_latency_s)
        self.assertGreaterEqual(lead, params.jump_rise_s)
        self.assertLessEqual(lead, latest)

    def test_keeps_the_escape_options_off_by_default_and_within_bounds(self):
        defaults = bound_advisor_params(AdvisorParams())
        wild = bound_advisor_params(AdvisorParams(strip_jump_commit_s=9.0, cornered_exit=True, trail_stay_jump=True))
        other = bound_advisor_params(AdvisorParams(strip_jump_commit_s=-1.0))

        self.assertEqual(
            (defaults.strip_jump_commit_s, defaults.cornered_exit, defaults.trail_stay_jump), (None, False, False)
        )
        self.assertEqual((wild.strip_jump_commit_s, wild.cornered_exit, wild.trail_stay_jump), (0.5, True, True))
        self.assertEqual(other.strip_jump_commit_s, 0.0)

    def test_keeps_the_lane_options_off_by_default_and_within_bounds(self):
        defaults = bound_advisor_params(AdvisorParams())
        wild = bound_advisor_params(AdvisorParams(ahead_cone_cost=5.0, trail_reach_lanes=5))
        other = bound_advisor_params(AdvisorParams(ahead_cone_cost=-1.0, trail_reach_lanes=0))

        self.assertEqual((defaults.ahead_cone_cost, defaults.trail_reach_lanes), (None, 1))
        self.assertEqual((wild.ahead_cone_cost, wild.trail_reach_lanes), (1.5, 2))
        self.assertEqual((other.ahead_cone_cost, other.trail_reach_lanes), (0.0, 1))


class VaultTests(unittest.TestCase):
    RIVAL_PX_S = 0.7 * GAME_SCROLL  # a rival car closes on the car at about 0.7 of the road's speed

    @staticmethod
    def hud(**changes):
        return HudState(**{"velocity_kmh": 418.0, "distance_km": 100.0, "route_km": 1480.0, **changes})

    def drive(self, state=None, extra=None, rival_looks=None, params=None):
        """Drive in lane 1 while a rival car 28 px long, 120 px ahead in lane 0 at 1.0 s, passes the car.

        Returns the keys sent as (action, send time), the key gap the advisor asked for with each, and when the
        rival clears the rear of the car. `extra(now, lanes)` changes what is in sight; `rival_looks` limits the
        looks at which the rival is in sight; `params` are the advisor's.
        """
        advisor = StrategyAdvisor(params or AdvisorParams())
        keys: list[tuple[int, float]] = []
        gaps: list[float | None] = []
        player = 1
        for tick in range(16):
            now = 1.0 + 0.125 * tick
            gap = 120 - self.RIVAL_PX_S * (now - 1.0)
            # Out of sight behind the floating text once it is about level with the front of the car.
            seen = gap >= 25 and (rival_looks is None or tick in rival_looks)
            lanes = [lane(obstacle=(1.0, 0.0, 0.0), gap=gap, length=28) if seen else CLEAR, CLEAR, CLEAR]
            if extra is not None:
                lanes = extra(now, lanes)
            action = advisor.act(view(lanes, player=player, scroll=GAME_SCROLL), state or self.hud(), now)
            if action != STAY:
                keys.append((action, send_time(advisor, keys, now)))
                gaps.append(advisor.key_gap_s)
                player += {MOVE_UP: -1, MOVE_DOWN: 1}.get(action, 0)
        clears = 1.0 + (120 + 28 + PLAYER_LENGTH_PX) / self.RIVAL_PX_S
        return keys, gaps, clears

    @staticmethod
    def strip_ahead(index, front_at, seen_from=1.0, length=17.0):
        """An `extra` for `drive`: a strip in lane `index`, in sight from `seen_from` on, whose front reaches the car
        at `front_at` and which is beside the car until its end has passed."""

        def extra(now, lanes):
            gap = GAME_SCROLL * (front_at - now)
            if now >= seen_from and gap > 0:
                level = (1.0, 0.0, 0.0) if gap < 100 else (0.0, 1.0, 0.0) if gap < 300 else (0.0, 0.0, 1.0)
                lanes[index] = replace(lanes[index], strip=level, strip_gap=gap, strip_length=length)
            elif now >= seen_from and -gap < length:
                lanes[index] = replace(lanes[index], strip_here=1.0)
            return lanes

        return extra

    @staticmethod
    def cones_ahead(indexes, arrive):
        """An `extra` for `drive`: a cone in each lane in `indexes` whose front reaches the car at `arrive`."""

        def extra(now, lanes):
            gap = GAME_SCROLL * (arrive - now)
            if gap >= 20:
                cone = dict(obstacle=(1.0, 0.0, 0.0), obstacle_gap=gap, obstacle_length=7.0, obstacles=((gap, 7.0),))
                for index in indexes:
                    lanes[index] = replace(lanes[index], **cone)
            return lanes

        return extra

    @staticmethod
    def cone_chains(chains):
        """An `extra` for `drive`: cones added to whatever is in each lane of `chains`, which maps a lane to the
        times the cones' fronts reach the car."""

        def extra(now, lanes):
            for index, arrivals in chains.items():
                cones = tuple((gap, 7.0) for gap in (GAME_SCROLL * (arrive - now) for arrive in arrivals) if gap >= 20)
                if cones:
                    seen = tuple(sorted(lanes[index].obstacles + cones))
                    lanes[index] = replace(
                        lanes[index],
                        obstacle=(1.0, 0.0, 0.0),
                        obstacle_gap=seen[0][0],
                        obstacle_length=seen[0][1],
                        obstacles=seen,
                    )
            return lanes

        return extra

    def test_post_strip_vault_requires_pickup_and_a_safe_measured_adjacent_rival(self):
        def drive(enabled, pickup=True, blocked=False, strip=False, side=0, pickup_at=1.0):
            advisor = StrategyAdvisor(AdvisorParams(strip_vault=enabled, vault=False, ground_long_px=34))
            player, keys = 1, []
            for tick in range(16):
                now = tick * 0.125
                gap = self.RIVAL_PX_S * (1.22 - now)
                rival = lane(obstacle=(1, 0, 0), gap=gap, length=28) if gap >= 25 else CLEAR
                lanes = [CLEAR, CLEAR, CLEAR]
                lanes[side] = rival
                if blocked:
                    lanes[1] = lane(obstacle=(1, 0, 0), gap=80, length=28)
                if strip:
                    lanes[1] = replace(lanes[1], strip_here=1.0)
                state = self.hud(chain=int(pickup and now >= pickup_at))
                action = advisor.act(view(lanes, player=player, scroll=GAME_SCROLL), state, now)
                if action != STAY:
                    sent = send_time(advisor, [(key[0], key[1]) for key in keys], now)
                    keys.append((action, sent, advisor.note, advisor.key_gap_s, advisor.observation_delay_s))
                    player += {MOVE_UP: -1, MOVE_DOWN: 1}.get(action, 0)
            return keys

        for side, moves in ((0, [MOVE_UP, MOVE_DOWN]), (2, [MOVE_DOWN, MOVE_UP])):
            with self.subTest(side=side):
                keys = drive(True, side=side)
                self.assertEqual([key[0] for key in keys[:3]], [JUMP, *moves])
                self.assertEqual(keys[0][2], f"strip vault {side}")
                self.assertEqual(keys[2][3], config.MIN_KEY_GAP_MS / 1000.0)
                self.assertEqual(keys[1][4], 0.04)
                self.assertIsNone(keys[2][4])
                self.assertLessEqual(keys[2][1] - keys[1][1], 0.125 + 1e-9)
        for keys in (drive(False), drive(True, pickup=False), drive(True, blocked=True), drive(True, strip=True)):
            self.assertFalse(any(note and note.startswith("strip vault") for _, _, note, _, _ in keys))

        keys = drive(True, pickup_at=0.5)
        self.assertTrue(any(note and note.startswith("strip vault") for _, _, note, _, _ in keys))

        advisor = StrategyAdvisor(AdvisorParams(strip_vault=True, vault=False))
        advisor.act(view([CLEAR] * 3, player=1, scroll=GAME_SCROLL), self.hud(chain=0), 0.875)
        rival = lane(obstacle=(1, 0, 0), gap=25, length=28)
        advisor.act(view([rival, CLEAR, CLEAR], player=1, scroll=GAME_SCROLL), self.hud(chain=1), 1.0)
        self.assertIsNone(advisor._vault)

    def test_vaults_a_rival_car_passing_in_a_neighbouring_lane_and_lands_back_in_its_own(self):
        params = AdvisorParams()
        keys, gaps, clears = self.drive()

        self.assertEqual([action for action, _ in keys], [JUMP, MOVE_UP, MOVE_DOWN])
        (_, jump), (_, into), (_, back) = keys
        # Over the rival's lane from about 0.22 s until 0.43 s after the jump key reaches the game, as it clears.
        timing = clears - jump - params.input_latency_s
        self.assertLessEqual(abs(timing - params.vault_target_s), params.vault_window_s)
        self.assertAlmostEqual(into - jump, params.vault_lane_key_s, places=6)
        self.assertAlmostEqual(back - jump, params.vault_return_s, places=6)
        self.assertEqual(gaps, [None, params.vault_lane_key_s, params.sequence_gap_s])

    def test_does_not_vault_near_a_strip_downhill_slowly_or_a_rival_whose_speed_is_a_guess(self):
        def far_strip(now, lanes):
            return [lanes[0], lanes[1], lane(strip=(0.0, 0.0, 1.0), strip_gap=600)]

        cases = {
            "strip in sight": {"extra": far_strip},
            "downhill": {"state": self.hud(downhill=True)},
            "slow": {"state": self.hud(velocity_kmh=150.0)},
            "rival seen once": {"rival_looks": {6}},
        }
        for name, kwargs in cases.items():
            with self.subTest(name):
                keys, _, _ = self.drive(**kwargs)
                self.assertNotIn(JUMP, [action for action, _ in keys])

    def test_does_not_vault_where_a_lost_key_would_land_the_car_on_an_obstacle(self):
        # Were the key into lane 0 lost, the key back would take the car into lane 2 as a cone reaches it there.
        def cone_in_lane_2(now, lanes):
            cone = lane(obstacle=(1.0, 0.0, 0.0), gap=136 - GAME_SCROLL * (now - 2.0), length=7)
            return [lanes[0], lanes[1], cone if now >= 2.0 else CLEAR]

        keys, _, _ = self.drive(extra=cone_in_lane_2)

        self.assertNotIn(JUMP, [action for action, _ in keys])

    def test_vaults_early_on_while_slow_but_allows_for_the_later_landing(self):
        # A cone reaches lane 2 about 1.05 s after the jump key reaches the game: after a car that lost its key
        # into lane 0 would have landed there at 418 km/h, but just as it lands there at 220 km/h.
        def late_cone_in_lane_2(now, lanes):
            cone = lane(obstacle=(1.0, 0.0, 0.0), gap=GAME_SCROLL * (3.36 - now), length=7)
            return [lanes[0], lanes[1], cone if now >= 2.0 else CLEAR]

        slow = self.hud(velocity_kmh=220.0)
        cases = {
            "slow": ({"state": slow}, [JUMP, MOVE_UP, MOVE_DOWN]),
            "fast, late cone": ({"extra": late_cone_in_lane_2}, [JUMP, MOVE_UP, MOVE_DOWN]),
            "slow, late cone": ({"state": slow, "extra": late_cone_in_lane_2}, []),
        }
        for name, (kwargs, expected) in cases.items():
            with self.subTest(name):
                keys, _, _ = self.drive(**kwargs)
                self.assertEqual([action for action, _ in keys], expected)

    def test_vaults_with_a_strip_far_in_sight_only_given_a_strip_margin(self):
        # A strip far ahead in lane 2, which the car is not going for yet.
        def far_strip(now, lanes):
            return [lanes[0], lanes[1], lane(strip=(0.0, 0.0, 1.0), strip_gap=600)]

        strict, _, _ = self.drive(extra=far_strip)
        margin, _, _ = self.drive(extra=far_strip, params=AdvisorParams(vault_strip_margin_s=0.1))

        self.assertEqual([action for action, _ in strict], [])
        self.assertEqual([action for action, _ in margin], [JUMP, MOVE_UP, MOVE_DOWN])

    def test_does_not_vault_over_a_strip_in_the_rivals_lane_even_given_a_strip_margin(self):
        # The jump key would reach the game at about 2.31 s and the car land at about 2.87 s.
        for name, front_at in (("beside the car at the jump", 2.2), ("reaching it in the air", 2.6)):
            with self.subTest(name):
                keys, _, _ = self.drive(
                    extra=self.strip_ahead(0, front_at), params=AdvisorParams(vault_strip_margin_s=0.1)
                )

                self.assertNotIn(JUMP, [action for action, _ in keys])

    def test_a_jump_made_anyway_becomes_a_vault_given_a_strip_margin_unless_a_strip_is_in_the_way(self):
        # Without air_vault: cones reaching lanes 1 and 2 at 2.4 s force a jump at about 2.25 s, as the rival clears
        # the car 0.35 s after its key reaches the game; the car lands at about 2.85 s.
        cones = self.cones_ahead((1, 2), arrive=2.4)
        cases = {
            "no strip": (None, 0.1, True),
            "strip far ahead, strict": (self.strip_ahead(0, 9.0), None, False),
            "strip far ahead": (self.strip_ahead(0, 9.0), 0.1, True),
            "gone before the jump": (self.strip_ahead(1, 2.0), 0.1, True),
            "beside the car at the jump": (self.strip_ahead(1, 2.2), 0.1, False),
            "reaching the rival's lane in the air": (self.strip_ahead(0, 2.7, seen_from=2.0), 0.1, False),
            "reaching the third lane in the air": (self.strip_ahead(2, 2.7, seen_from=2.0), 0.1, False),
            "reaching the rival's lane within the margin": (self.strip_ahead(0, 2.9, seen_from=2.0), 0.1, False),
            "reaching the rival's lane after the margin": (self.strip_ahead(0, 2.9, seen_from=2.0), 0.0, True),
            "reaching the rival's lane well after": (self.strip_ahead(0, 3.3, seen_from=2.0), 0.1, True),
            "reaching the third lane well after": (self.strip_ahead(2, 3.3, seen_from=2.0), 0.1, True),
        }
        for name, (strip, margin, vaults) in cases.items():
            with self.subTest(name):

                def road(now, lanes, strip=strip):
                    return cones(now, lanes) if strip is None else strip(now, cones(now, lanes))

                keys, _, _ = self.drive(
                    extra=road, params=AdvisorParams(vault_strip_margin_s=margin, air_vault=False)
                )
                actions = [action for action, _ in keys]

                if name == "beside the car at the jump":
                    self.assertNotIn(JUMP, actions)
                else:
                    self.assertEqual(actions[:1], [JUMP])
                self.assertEqual(actions[:3] == [JUMP, MOVE_UP, MOVE_DOWN], vaults)

    def test_an_air_vault_crosses_over_the_rival_on_a_jump_made_anyway_and_comes_back_before_the_landing(self):
        params = AdvisorParams()
        air = air_time_s(params, 418.0)

        def mirrored(extra):
            def swap(now, lanes):
                lanes = extra(now, lanes)
                return [lanes[2], lanes[1], lanes[0]]

            return swap

        # Cones reaching the car's lane and the one on its other side force a jump while the rival passes beside it.
        for arrive in (2.1, 2.2, 2.3, 2.4):
            for name, rival_below, expected in (
                ("rival above", False, [JUMP, MOVE_UP, MOVE_DOWN]),
                ("rival below", True, [JUMP, MOVE_DOWN, MOVE_UP]),
            ):
                with self.subTest(name, arrive=arrive):
                    cones = self.cones_ahead([1, 2], arrive)
                    keys, gaps, clears = self.drive(extra=mirrored(cones) if rival_below else cones)

                    self.assertEqual([action for action, _ in keys], expected)
                    (_, jump), (_, into), (_, back) = keys
                    self.assertGreaterEqual(into - jump, params.vault_lane_key_s - 1e-9)
                    self.assertLess(into - jump, params.vault_lane_key_s + params.vault_window_s)
                    self.assertAlmostEqual(back - jump, air - params.vault_back_s, places=6)
                    self.assertEqual(gaps, [None, params.vault_lane_key_s, params.sequence_gap_s])
                    # Over the rival's lane while the rival is still beside the car.
                    over_from = into + params.input_latency_s + params.enter_lane_s
                    over_until = back + params.input_latency_s + params.leave_lane_s
                    self.assertGreaterEqual(min(clears, over_until) - over_from, params.vault_overlap_s)

    def test_an_air_vault_needs_the_rival_under_the_car_and_every_lane_it_could_land_in_clear(self):
        # The jump key goes out at 2.125 s for cones reaching lanes 1 and 2 at 2.3 s; the car lands at about 2.69 s.
        cones = {1: [2.3], 2: [2.3]}
        cases = {
            "set": (None, cones, True),
            "air vault unset": (AdvisorParams(air_vault=False), cones, False),
            "vault unset": (AdvisorParams(vault=False), cones, False),
            "rival gone before the car is over its lane": (None, {1: [2.6], 2: [2.6]}, False),
            "cone in its own lane before a key could dodge it": (None, {**cones, 1: [2.3, 3.0]}, False),
            "cone in its own lane after that": (None, {**cones, 1: [2.3, 3.3]}, True),
            "cone in the rival's lane on a lost key back": (None, {**cones, 0: [2.9]}, False),
            "cone in the rival's lane after that": (None, {**cones, 0: [3.0]}, True),
            "cone in the far lane on a lost key in": (None, {**cones, 2: [2.3, 2.9]}, False),
            "cone in the far lane after that": (None, {**cones, 2: [2.3, 3.0]}, True),
        }
        for name, (params, chains, vaults) in cases.items():
            with self.subTest(name):
                keys, _, _ = self.drive(extra=self.cone_chains(chains), params=params)
                actions = [action for action, _ in keys]

                self.assertEqual(actions[:1], [JUMP])
                self.assertEqual(actions[:3] == [JUMP, MOVE_UP, MOVE_DOWN], vaults)

    def test_an_air_vault_landing_far_lands_in_whichever_lane_has_its_next_obstacle_further_away(self):
        # As above: the jump key goes out at 2.125 s for cones at 2.3 s; the car lands at about 2.69 s, past the rival.
        cases = {
            "own lane's next cone sooner: stays over the rival": ({1: [2.3, 3.3], 2: [2.3]}, True, False),
            "own lane's next cone too soon to land in: stays": ({1: [2.3, 3.0], 2: [2.3]}, True, False),
            "rival's lane's next cone sooner: back": ({0: [3.2], 1: [2.3, 3.3], 2: [2.3]}, True, True),
            "unset: back": ({1: [2.3, 3.3], 2: [2.3]}, False, True),
        }
        for name, (chains, land_far, back) in cases.items():
            with self.subTest(name):
                keys, _, _ = self.drive(
                    extra=self.cone_chains(chains), params=AdvisorParams(vault_land_far=land_far)
                )
                actions = [action for action, _ in keys]

                self.assertEqual(actions[:2], [JUMP, MOVE_UP])
                self.assertEqual(actions[:3] == [JUMP, MOVE_UP, MOVE_DOWN], back)

    def test_an_air_vault_leaves_a_strip_it_would_cost_to_the_car_steering_onto_it_from_the_air(self):
        # The key back goes out at about 2.53 s, and the next key no sooner than a key cooldown later.
        cones = self.cones_ahead([1, 2], 2.3)
        cases = {
            "rival's lane, reaching the car just after the landing": (0, 2.9, [JUMP, MOVE_UP]),
            "rival's lane, still in reach after the key back": (0, 3.1, [JUMP, MOVE_UP, MOVE_DOWN, MOVE_UP]),
            "far lane, reaching the car just after the landing": (2, 2.9, [JUMP, MOVE_DOWN]),
            "far lane, still in reach after the key back": (2, 3.1, [JUMP, MOVE_UP, MOVE_DOWN, MOVE_DOWN]),
            "out of reach from the air": (0, 2.6, [JUMP, MOVE_UP, MOVE_DOWN]),
        }
        for name, (index, front_at, expected) in cases.items():
            with self.subTest(name):
                strip = self.strip_ahead(index, front_at, seen_from=2.0)
                keys, _, _ = self.drive(extra=lambda now, lanes, strip=strip: strip(now, cones(now, lanes)))

                self.assertEqual([action for action, _ in keys], expected)

    def test_a_strip_margin_rules_out_the_strips_beside_the_car_or_reaching_it_before_the_landing_and_margin(self):
        # The jump key sent at 2.0 s reaches the game at 2.04 s, and the car lands 0.58 s later, at 2.62 s.
        cases = {
            "gone before the key reaches the game": (1.0, 1.9, True),
            "just ended, still under the car": (1.8, 1.95, False),
            "beside the car at the jump": (1.5, 2.0, False),
            "reaching the car in the air": (2.3, 2.4, False),
            "reaching it just after the landing": (2.7, 2.8, False),
            "reaching it after the margin": (2.8, 2.9, True),
        }
        for name, (front, end, clear) in cases.items():
            for index in range(3):
                with self.subTest(f"{name}, lane {index}"):
                    advisor = StrategyAdvisor(AdvisorParams(vault_strip_margin_s=0.1))
                    advisor._strip_times = [[[front, end, 3.0]] if lane == index else [] for lane in range(3)]

                    self.assertEqual(advisor._vault_strips_clear(2.0), clear)

    def test_a_manual_vault_jumps_as_ever_but_leaves_a_vaults_keys_to_the_player_and_still_steers_onto_strips(self):
        cones = self.cones_ahead([1, 2], 2.3)
        strip = self.strip_ahead(2, 2.9, seen_from=2.0)
        cases = {
            "vault": (None, [JUMP, MOVE_UP, MOVE_DOWN], False),
            "air vault on a jump made anyway": (cones, [JUMP, MOVE_UP, MOVE_DOWN], False),
            "air steer onto a strip": (lambda now, lanes: strip(now, cones(now, lanes)), [JUMP, MOVE_DOWN], True),
        }
        for name, (extra, keyed, kept) in cases.items():
            with self.subTest(name):
                keys, _, _ = self.drive(extra=extra)
                self.assertEqual([action for action, _ in keys], keyed)

                params = AdvisorParams(manual_vault=True)
                manual, _, _ = self.drive(extra=extra, params=params)

                (first, jump), *rest = manual
                self.assertEqual(first, JUMP)
                in_air = [action for action, sent in rest if sent < jump + air_time_s(params, 418.0)]
                self.assertEqual(in_air, keyed[1:] if kept else [])

    def test_a_side_vault_jumps_with_no_lane_key_for_the_rival_to_clear_the_car_just_after_the_landing(self):
        for name, params in (
            ("side vault only", AdvisorParams(vault=False, side_vault_s=0.06)),
            ("vault on as well", AdvisorParams(side_vault_s=0.06)),
        ):
            with self.subTest(name):
                keys, _, clears = self.drive(params=params)

                self.assertEqual([action for action, _ in keys], [JUMP])
                cleared = clears - keys[0][1] - air_time_s(params, 418.0)
                self.assertGreaterEqual(cleared, params.side_vault_s - params.side_vault_window_s - 1e-9)
                self.assertLessEqual(cleared, params.side_vault_s + 1e-9)

    def test_a_side_vault_times_a_cone_jump_for_the_rival_to_clear_the_car_just_after_the_landing(self):
        side = AdvisorParams(side_vault_s=0.06)
        air = air_time_s(side, 418.0)
        latest = air - side.input_latency_s - side.land_clear_s - (7.0 + PLAYER_LENGTH_PX) / GAME_SCROLL
        # Cones in the car's lane and the free one below it leave a jump as the only clean way past.
        for arrive in (2.2, 2.25, 2.3):
            with self.subTest(arrive=arrive):
                default, _, clears = self.drive(
                    params=AdvisorParams(air_vault=False), extra=self.cones_ahead([1, 2], arrive)
                )
                timed, _, _ = self.drive(params=side, extra=self.cones_ahead([1, 2], arrive))

                self.assertEqual([action for action, _ in default], [JUMP])
                self.assertEqual([action for action, _ in timed], [JUMP])
                miss = abs(clears - default[0][1] - air - side.side_vault_s)
                self.assertLess(abs(clears - timed[0][1] - air - side.side_vault_s), miss)
                lead = arrive - timed[0][1] - side.input_latency_s
                self.assertGreaterEqual(lead, side.jump_rise_s + side.side_vault_margin_s - 1e-9)
                self.assertLessEqual(lead, latest - side.side_vault_margin_s + 1e-9)

    def test_an_opening_vault_jumps_a_cone_it_would_dodge_for_a_rival_to_clear_the_car_just_after_the_landing(self):
        side = AdvisorParams(vault=False, side_vault_s=0.06)
        opening = replace(side, opening_vault_s=14.0)
        air = air_time_s(side, 418.0)
        latest = air - side.input_latency_s - side.land_clear_s - (7.0 + PLAYER_LENGTH_PX) / GAME_SCROLL
        for arrive in (2.2, 2.25, 2.3):
            cone = self.cones_ahead([1], arrive)
            cases = {
                "unset": (side, self.hud(run_time_s=7.0), None),
                "after the opening": (opening, self.hud(run_time_s=20.0), None),
                "no rival beside it": (opening, self.hud(run_time_s=7.0), ()),
                "in the opening": (opening, self.hud(run_time_s=7.0), None),
            }
            for name, (params, state, looks) in cases.items():
                with self.subTest(name, arrive=arrive):
                    keys, _, clears = self.drive(params=params, state=state, extra=cone, rival_looks=looks)

                    if name != "in the opening":
                        self.assertIn(keys[0][0], (MOVE_UP, MOVE_DOWN))
                        continue
                    self.assertEqual([action for action, _ in keys], [JUMP])
                    cleared = clears - keys[0][1] - air
                    self.assertLessEqual(abs(cleared - side.side_vault_s), side.side_vault_window_s + 1e-9)
                    lead = arrive - keys[0][1] - side.input_latency_s
                    self.assertGreaterEqual(lead, side.jump_rise_s + side.side_vault_margin_s - 1e-9)
                    self.assertLessEqual(lead, latest - side.side_vault_margin_s + 1e-9)

    def test_an_opening_vault_jumps_the_cone_it_stayed_for_once_too_close_to_dodge_even_if_the_rival_is_lost(self):
        side = AdvisorParams(vault=False, side_vault_s=0.06)
        # Held as a rival car from the third look to the fifth, with the cone 0.44 s away at the sixth.
        for params, keyed in ((side, MOVE_DOWN), (replace(side, opening_vault_s=14.0), JUMP)):
            with self.subTest(opening_vault_s=params.opening_vault_s):
                keys, _, _ = self.drive(
                    params=params, state=self.hud(run_time_s=7.0), extra=self.cones_ahead([1], 2.1), rival_looks=range(5)
                )

                self.assertEqual([action for action, _ in keys], [keyed])

    def test_a_side_vault_needs_it_set_a_clear_lane_every_strip_in_full_and_speed_on_the_flat(self):
        def rival_in_own_lane(arrive):
            def extra(now, lanes):
                gap = self.RIVAL_PX_S * (arrive - now)
                if gap >= 25:
                    lanes[1] = lane(obstacle=(1.0, 0.0, 0.0), gap=gap, length=28)
                return lanes

            return extra

        side = AdvisorParams(vault=False, side_vault_s=0.06)
        # The jump key would go out at about 2.02 s and the car land at about 2.58 s.
        cases = {
            "unset": ({"params": AdvisorParams(vault=False)}, False),
            "downhill": ({"state": self.hud(downhill=True)}, False),
            "slow": ({"state": self.hud(velocity_kmh=150.0)}, False),
            "strip in its lane reaching it in the air": ({"extra": self.strip_ahead(1, 2.5)}, False),
            "strip in its lane reaching it after the landing": ({"extra": self.strip_ahead(1, 2.7)}, True),
            # Moves made after the landing line the car up at about 2.87 s, too late to be 0.08 s early for this one.
            "strip beside it to line up for in the air": ({"extra": self.strip_ahead(2, 2.9, seen_from=1.9)}, False),
            "strip beside it to line up for after the landing": ({"extra": self.strip_ahead(2, 3.0, seen_from=1.9)}, True),
            "rival in its lane too soon after the landing to dodge early": ({"extra": rival_in_own_lane(3.5)}, False),
            "rival in its lane later": ({"extra": rival_in_own_lane(4.1)}, True),
        }
        for name, (kwargs, vaults) in cases.items():
            with self.subTest(name):
                keys, _, _ = self.drive(**{"params": side, **kwargs})
                actions = [action for action, _ in keys]

                self.assertEqual(actions[:1] == [JUMP], vaults)
                self.assertEqual(JUMP in actions, vaults)
                if name == "strip beside it to line up for after the landing":
                    (_, jump), (action, move) = keys
                    self.assertEqual(action, MOVE_DOWN)
                    lined_up = move + side.input_latency_s + side.lane_change_s
                    self.assertLessEqual(lined_up, 3.0 - side.strip_late_switch_s)
                    self.assertGreater(move, jump + air_time_s(side, 418.0))

    def test_air_trail_drafts_the_second_rival_of_a_pair_and_hops_out_to_vault_it(self):
        # From the ferry on: a strip level with the first rival car of a pair took the car two lanes from their lane,
        # and a cone after the strip makes it jump. The trail of the second rival, which comes level with a cone in
        # both other lanes, lies empty beside it.
        def keys_for(params, middle_cone):
            advisor, keys, player = StrategyAdvisor(params), [], 1
            chains = self.cone_chains({1: [2.3, middle_cone], 2: [2.45, 3.12]})
            strip = self.strip_ahead(1, 1.4, seen_from=1.0, length=110.0)
            for tick in range(24):
                now = 1.5 + 0.125 * tick
                gap = self.RIVAL_PX_S * (3.1 - now)
                rival = lane(trail=1.0 if gap > -30 else 0.0)
                if 25 <= gap <= 216:
                    rival = replace(lane(obstacle=(1.0, 0.0, 0.0), gap=gap, length=28, trail=1.0), obstacles=((gap, 28.0),))
                if -40 < gap < 60:
                    rival = replace(rival, trail_here=1.0)
                lanes = strip(now, chains(now, [rival, CLEAR, CLEAR]))
                action = advisor.act(view(lanes, player=player, scroll=GAME_SCROLL), self.hud(), now)
                if action != STAY:
                    keys.append((action, player, advisor.note))
                    player += {MOVE_UP: -1, MOVE_DOWN: 1}.get(action, 0)
            return keys

        live = dict(
            trail_late_switch_s=0.005, trail_rival_margin_s=0.05, ahead_cone_cost=0.5, strip_jump_commit_s=0.3,
            ground_long_px=34, steady_lanes=True, side_vault_s=0.06, trail_join_hold_s=0.6, opening_vault_s=14,
            trail_reach_lanes=2, trail_cone_jump=True, cornered_exit=True, trail_stay_jump=True, vault_land_far=True,
        )
        cases = {
            "unset": (AdvisorParams(**live), 3.12, [JUMP, JUMP, MOVE_UP, MOVE_DOWN]),
            "set": (AdvisorParams(**live, air_trail=True), 3.12, [JUMP, MOVE_UP, MOVE_DOWN, JUMP]),
            # No way out of the trail lane before the rival: the cone beside it comes too soon to hop and jump from
            # the first look after the landing.
            "set, no hop out": (AdvisorParams(**live, air_trail=True), 2.95, [JUMP, JUMP]),
        }
        for name, (params, middle_cone, expected) in cases.items():
            with self.subTest(name):
                keys = keys_for(bound_advisor_params(params), middle_cone)
                actions = [action for action, _, _ in keys]

                self.assertFalse(any(action == JUMP and player == 0 for action, player, _ in keys))
                self.assertEqual(actions, expected)
                if name == "set":
                    self.assertTrue(keys[1][2].startswith("air trail 0"))
                    self.assertEqual([note for _, _, note in keys[2:]], ["hop exit", "hop jump"])

    def test_joined_trail_jump_exits_before_the_rival_only_with_a_clear_lane_and_no_strip(self):
        def drive(enabled, blocked=False, strip=False, after_strip=True):
            advisor = StrategyAdvisor(AdvisorParams(
                cornered_exit=True, trail_jump_exit=enabled, ground_long_px=34,
                trail_rival_margin_s=0.05, vault=False,
            ))
            advisor._air_trailed = (1, 2.5)
            advisor._air_trail_after_strip = after_strip
            player, keys = 1, []
            for tick in range(25):
                now = tick * 0.125
                gap = self.RIVAL_PX_S * (2.5 - now)
                rival = lane(obstacle=(1, 0, 0), trail=1, trail_here=1, gap=gap, length=28) if gap >= 25 else lane(trail_here=1)
                side = lane(obstacle=(1, 0, 0), obstacle_here=1, gap=0, length=28) if blocked else CLEAR
                if strip:
                    rival = replace(rival, strip_here=1)
                action = advisor.act(view([side, rival, side], player=player, scroll=GAME_SCROLL), self.hud(drafting=player == 1), now)
                if action != STAY:
                    sent = send_time(advisor, [(key[0], key[2]) for key in keys], now)
                    keys.append((action, player, sent, advisor.note))
                    player += {MOVE_UP: -1, MOVE_DOWN: 1}.get(action, 0)
            return keys

        enabled = drive(True)
        self.assertEqual([key[0] for key in enabled[:2]], [JUMP, MOVE_UP])
        self.assertTrue(enabled[0][3].startswith("trail rival jump"))
        self.assertEqual(enabled[1][3], "trail air exit 0")
        self.assertLess(enabled[1][2] + AdvisorParams.input_latency_s + AdvisorParams.leave_lane_s, 2.5)
        for name, keys in (
            ("disabled", drive(False)),
            ("blocked", drive(True, blocked=True)),
            ("strip", drive(True, strip=True)),
            ("no preceding strip", drive(True, after_strip=False)),
        ):
            with self.subTest(name):
                self.assertFalse(any(note and note.startswith("trail rival jump") for _, _, _, note in keys))

    def test_strip_jump_enters_adjacent_trail_then_jumps_out_before_the_rival(self):
        params = bound_advisor_params(AdvisorParams(
            trail_late_switch_s=0.005, trail_rival_margin_s=0.05, ahead_cone_cost=0.5,
            strip_jump_commit_s=0.3, ground_long_px=34, steady_lanes=True, side_vault_s=0.06,
            trail_join_hold_s=0.6, opening_vault_s=14, trail_reach_lanes=2, trail_cone_jump=True,
            cornered_exit=True, trail_stay_jump=True, air_trail=True, trail_jump_exit=True, vault=False,
        ))
        advisor, player, keys = StrategyAdvisor(params), 1, []
        cones = self.cone_chains({1: [2.3, 5.0], 2: [2.45, 5.0]})
        strip = self.strip_ahead(1, 1.4, seen_from=1.0, length=110.0)
        for tick in range(32):
            now = 1.5 + tick * 0.125
            gap = self.RIVAL_PX_S * (3.3 - now)
            rival = lane(trail=1.0 if gap > -30 else 0.0)
            if 25 <= gap <= 216:
                rival = lane(obstacle=(1, 0, 0), gap=gap, length=28, trail=1.0)
            if -40 < gap < 60:
                rival = replace(rival, trail_here=1.0)
            lanes = strip(now, cones(now, [rival, CLEAR, CLEAR]))
            action = advisor.act(
                view(lanes, player=player, scroll=GAME_SCROLL), self.hud(chain=int(now >= 2.0)), now,
            )
            if action != STAY:
                sent = send_time(advisor, [(key[0], key[2]) for key in keys], now)
                keys.append((action, player, sent, advisor.note))
                player += {MOVE_UP: -1, MOVE_DOWN: 1}.get(action, 0)
        self.assertEqual([key[0] for key in keys[:4]], [JUMP, MOVE_UP, JUMP, MOVE_DOWN])
        self.assertTrue(keys[1][3].startswith("air trail"))
        self.assertTrue(keys[2][3].startswith("trail rival jump"))
        self.assertEqual(keys[3][3], "trail air exit 1")
        self.assertLess(keys[3][2] + params.input_latency_s + params.leave_lane_s, 3.3)

    def test_manual_double_trail_leaves_maneuver_to_player_without_an_own_lane_obstacle(self):
        advisor = StrategyAdvisor(AdvisorParams(
            manual_trail_assist=True, manual_vault=True, vault=False, ground_long_px=34,
        ))
        player, keys = 1, []
        for tick in range(24):
            now = tick * 0.125
            visible = tuple(
                (gap, 28.0)
                for arrival in (0.9, 2.1)
                if 25 <= (gap := self.RIVAL_PX_S * (arrival - now)) <= 216
            )
            rival = lane(trail=1, trail_here=1)
            if visible:
                rival = lane(
                    obstacle=(1, 0, 0), gap=visible[0][0], length=visible[0][1],
                    behind=visible[1:], trail=1, trail_here=1,
                )
            manual = ()
            if tick == 9:
                player, manual = 0, (JUMP, MOVE_UP)
            if tick == 17:
                player, manual = 1, (JUMP, MOVE_DOWN)
            action = advisor.act(
                view([rival, CLEAR, CLEAR], player=player, scroll=GAME_SCROLL),
                self.hud(chain=int(now >= 1.0), drafting=player == 0), now, manual_actions=manual,
            )
            if action != STAY:
                keys.append((action, now + advisor.press_delay_s, advisor.note))
            self.assertEqual(advisor.fast_actions, ())
        self.assertEqual(keys, [])

    def test_manual_pair_prevents_the_automatic_post_strip_jump_before_the_hud_pickup(self):
        advisor = StrategyAdvisor(AdvisorParams(
            manual_trail_assist=True, manual_vault=True, early_post_strip_jump=True,
        ))
        pair = lane(gap=20, length=28, behind=((160, 28),), trail=1)
        strip = lane(strip_here=1, strip_gap=1, strip_length=14)
        road = view([pair, strip, CLEAR], scroll=176)
        self.assertEqual(advisor.act(road, self.hud(chain=0), 1.0), STAY)
        self.assertIsNone(advisor._last_jump_at)
        self.assertEqual(advisor.fast_actions, ())

    def test_manual_pair_waits_for_the_return_landing_then_focuses_the_next_strip(self):
        advisor = StrategyAdvisor(AdvisorParams(
            manual_trail_assist=True, manual_vault=True, steady_lanes=True, quick_trail_crossing=True,
            trail_join_hold_s=0.6,
        ))
        pair = lane(gap=100, length=28, behind=((200, 28),), trail=1)
        strip = lane(strip_here=1, strip_gap=1, strip_length=14)
        self.assertEqual(advisor.act(view([strip, pair, CLEAR], player=0), self.hud(), 1.0), STAY)
        self.assertEqual(advisor.act(
            view([CLEAR, pair, CLEAR], player=1), self.hud(chain=1), 1.2, (JUMP, MOVE_DOWN),
        ), STAY)
        next_strip = lane(strip=(0, 1, 0), strip_gap=180, strip_length=20)
        self.assertEqual(advisor.act(
            view([CLEAR, CLEAR, next_strip], player=1), self.hud(chain=1), 1.9,
        ), STAY)
        self.assertEqual(advisor.act(
            view([CLEAR, CLEAR, next_strip], player=0), self.hud(chain=1), 2.0, (JUMP, MOVE_UP),
        ), STAY)
        self.assertEqual(advisor.act(
            view([CLEAR, CLEAR, next_strip], player=0), self.hud(chain=1), 2.2,
        ), STAY)
        trail = lane(trail=1, gap=250, length=28)
        self.assertEqual(advisor.act(
            view([CLEAR, trail, CLEAR], player=0), self.hud(chain=1), 2.7,
        ), STAY)
        strip = lane(strip=(1, 0, 0), strip_gap=50, strip_length=20)
        self.assertEqual(advisor.act(
            view([strip, trail, CLEAR], player=0), self.hud(chain=1), 2.8,
        ), STAY)
        self.assertEqual(advisor.act(
            view([CLEAR, CLEAR, CLEAR], player=0), self.hud(chain=2), 3.5,
        ), MOVE_DOWN)

    def test_manual_pair_does_not_resume_when_the_front_car_measurement_disappears(self):
        advisor = StrategyAdvisor(AdvisorParams(manual_trail_assist=True, manual_vault=True))
        pair = lane(gap=100, length=28, behind=((200, 28),), trail=1)
        strip = lane(strip_here=1, strip_gap=1, strip_length=14)
        self.assertEqual(advisor.act(view([pair, strip, CLEAR]), self.hud(), 1.0), STAY)
        self.assertEqual(advisor.act(
            view([pair, CLEAR, CLEAR], player=0), self.hud(chain=1), 1.2, (JUMP, MOVE_UP),
        ), STAY)
        self.assertEqual(advisor.act(
            view([CLEAR, CLEAR, CLEAR], player=0), self.hud(chain=1), 5.0,
        ), STAY)
        self.assertEqual(advisor.fast_actions, ())

    def test_manual_pair_return_resumes_planning_for_the_next_strip_across_a_trail(self):
        advisor = StrategyAdvisor(AdvisorParams(
            manual_trail_assist=True, manual_vault=True, steady_lanes=True, quick_trail_crossing=True,
        ))
        pair = lane(gap=20, length=28, behind=((80, 28),), trail=1)
        strip = lane(strip_here=1, strip_gap=1, strip_length=14)
        self.assertEqual(advisor.act(
            view([strip, pair, CLEAR], player=0, scroll=GAME_SCROLL), self.hud(), 1.0,
        ), STAY)
        for now, player, manual in ((1.2, 1, (JUMP, MOVE_DOWN)), (2.0, 0, (JUMP, MOVE_UP))):
            self.assertEqual(advisor.act(
                view([CLEAR, CLEAR, CLEAR], player=player, scroll=GAME_SCROLL),
                self.hud(chain=1), now, manual,
            ), STAY)
        player, keys = 0, []
        for tick in range(22, 34):
            now = tick * 0.125
            strip = lane(strip_gap=(4.2 - now) * GAME_SCROLL, strip_length=20)
            action = advisor.act(
                view([CLEAR, lane(trail=1, trail_here=1), strip], player=player, scroll=GAME_SCROLL),
                self.hud(chain=1), now,
            )
            if action != STAY:
                keys.append(action)
                player += {MOVE_UP: -1, MOVE_DOWN: 1}.get(action, 0)
            self.assertEqual(advisor.fast_actions, ())
        self.assertEqual(keys, [MOVE_DOWN, MOVE_DOWN])

    def test_manual_pair_first_jump_follows_the_own_lane_obstacle_after_strip_clearance(self):
        pair = lane(gap=20, length=28, behind=((160, 28),), trail=1)
        for early in (False, True):
            with self.subTest(early=early):
                advisor = StrategyAdvisor(AdvisorParams(
                    manual_trail_assist=True, manual_vault=True, early_post_strip_jump=early,
                    strip_jump_commit_s=0.3, single_strip_vault=True,
                ))
                here = lane(strip_here=1, strip_gap=1, strip_length=14, gap=55, length=7)
                road = view([pair, here, CLEAR], player=1, scroll=176.0)
                self.assertEqual(advisor.act(road, self.hud(), 1.0), JUMP)
                reach = advisor.press_delay_s + advisor.params.input_latency_s
                self.assertGreaterEqual(reach, 15 / 176 + advisor._strip_clear_s(176) - 1e-9)
                self.assertLessEqual(reach, 55 / 176 - advisor.params.min_jump_lead_s)
                self.assertEqual(advisor.fast_actions, ())
                jump_at = advisor._last_jump_at
                self.assertEqual(advisor.act(road, self.hud(), 1.2), STAY)
                self.assertEqual(advisor._last_jump_at, jump_at)
                self.assertEqual(advisor.fast_actions, ())

    def test_manual_pair_does_not_jump_for_adjacent_cars_or_an_unfinished_strip(self):
        pair = lane(gap=20, length=28, behind=((160, 28),), trail=1)
        for here in (
            lane(strip_here=1, strip_gap=1, strip_length=14),
            lane(strip_here=1, strip_gap=1, strip_length=14, gap=130, length=7),
            lane(strip_here=1, strip_gap=1, strip_length=30, gap=41, length=7),
            lane(strip_here=1, gap=55, length=7),
            lane(strip_here=1, strip_gap=1, strip_length=14, gap=55, length=35),
        ):
            with self.subTest(here=here):
                advisor = StrategyAdvisor(AdvisorParams(
                    manual_trail_assist=True, manual_vault=True, early_post_strip_jump=True,
                ))
                self.assertEqual(advisor.act(view([pair, here, CLEAR], scroll=176), self.hud(), 1.0), STAY)
                self.assertIsNone(advisor._last_jump_at)
                self.assertEqual(advisor.fast_actions, ())

    def test_manual_pair_gives_player_control_after_the_obstacle_jump(self):
        advisor = StrategyAdvisor(AdvisorParams(
            manual_trail_assist=True, manual_vault=True, early_post_strip_jump=True, strip_jump_commit_s=0.3,
        ))
        pair = lane(gap=20, length=28, behind=((160, 28),), trail=1)
        first = lane(strip_here=1, strip_gap=1, strip_length=14, gap=55, length=7)
        self.assertEqual(advisor.act(view([pair, first, CLEAR], scroll=176), self.hud(), 1.0), JUMP)
        next_strip = lane(strip_gap=150, strip_length=20)
        for now, player, manual in (
            (1.2, 0, (MOVE_UP,)),
            (1.9, 0, ()),
            (2.0, 1, (JUMP, MOVE_DOWN)),
            (2.2, 1, ()),
        ):
            self.assertEqual(advisor.act(
                view([pair, CLEAR, next_strip], player=player, scroll=176),
                self.hud(chain=1), now, manual,
            ), STAY)
            self.assertEqual(advisor.fast_actions, ())
        self.assertEqual(advisor.act(
            view([CLEAR, CLEAR, CLEAR], player=1, scroll=176), self.hud(chain=1), 2.7,
        ), STAY)
        self.assertEqual(advisor.note, "manual trail: next strip")

    def test_manual_pair_first_jump_uses_the_sequence_key_gap(self):
        advisor = StrategyAdvisor(AdvisorParams(
            manual_trail_assist=True, manual_vault=True, early_post_strip_jump=True, strip_jump_commit_s=0.3,
        ))
        advisor._last_key_at = 0.95
        pair = lane(gap=20, length=28, behind=((160, 28),), trail=1)
        here = lane(strip_here=1, strip_gap=1, strip_length=14, gap=55, length=7)
        self.assertEqual(advisor.act(view([pair, here, CLEAR], scroll=176), self.hud(), 1.0), JUMP)
        sent = send_time(advisor, [(MOVE_DOWN, 0.95)], 1.0)
        self.assertAlmostEqual(sent, advisor._last_jump_at)
        self.assertLessEqual(sent + advisor.params.input_latency_s, 1.0 + 55 / 176 - advisor.params.min_jump_lead_s)

    def test_manual_pair_can_retry_a_cancelled_unsent_first_jump(self):
        advisor = StrategyAdvisor(AdvisorParams(
            manual_trail_assist=True, manual_vault=True, early_post_strip_jump=True, strip_jump_commit_s=0.3,
        ))
        pair = lane(gap=20, length=28, behind=((160, 28),), trail=1)
        here = lane(strip_here=1, strip_gap=1, strip_length=14, gap=55, length=7)
        road = view([pair, here, CLEAR], scroll=176)
        self.assertEqual(advisor.act(road, self.hud(), 1.0), JUMP)
        advisor.cancel_manual_overlap()
        self.assertIsNone(advisor._last_jump_at)
        self.assertEqual(advisor.act(road, self.hud(), 1.01), JUMP)
        self.assertEqual(advisor.fast_actions, ())

    def test_quick_trail_crossing_can_target_a_full_strip_before_the_downhill(self):
        for option in ("quick_strip_keys", "quick_trail_crossing"):
            with self.subTest(option=option):
                advisor = StrategyAdvisor(AdvisorParams(
                    manual_vault=True, quick_cross_gap_s=0.107, **{option: True},
                ))
                strip = lane(strip=(0, 1, 0), strip_gap=150, strip_length=80)
                road = view([lane(trail=1, trail_here=1), CLEAR, strip], player=0, scroll=GAME_SCROLL)
                state = self.hud(drafting=True, distance_km=10)
                advisor._state = state
                advisor.obstacles.update(road, 1.0)
                self.assertEqual(advisor._quick_trail_strip(road, state, 0, 1.0, 0.125), MOVE_DOWN)
                self.assertEqual(advisor.fast_actions, (MOVE_DOWN,))
                self.assertEqual(advisor.fast_gap_s, 0.107)

    def test_quick_opening_trail_detour_accepts_a_short_draft_when_the_full_strip_is_reachable(self):
        for option in ("quick_strip_keys", "quick_trail_crossing"):
            with self.subTest(option=option):
                params = AdvisorParams(quick_cross_gap_s=0.107, trail_reach_lanes=2, **{option: True})
                advisor = StrategyAdvisor(params)
                road = view(
                    [lane(trail=1, gap=288, length=28), CLEAR, lane(strip_gap=320, strip_length=17)],
                    player=1, scroll=GAME_SCROLL,
                )
                advisor._state = self.hud(distance_km=10)
                advisor.obstacles.update(road, 1.0)
                with (
                    mock.patch.object(advisor, "_strip_plan", return_value=(0.8, 1, 2)),
                    mock.patch.object(advisor.obstacles, "blocked", return_value=False),
                ):
                    result = advisor._trail_detour(1, road.lanes, road.scroll_px_s, 1.0, 0.0, 1.04, [1.8, 9.0, 9.0])
                self.assertEqual(result, 0)

    def test_quick_trail_crossing_does_not_enable_automatic_post_strip_vaulting(self):
        advisor = StrategyAdvisor(AdvisorParams(quick_trail_crossing=True, manual_vault=True))
        advisor._downhill_finished = True
        advisor._last_pickup = (1, 0.95)
        strip = lane(strip_here=1, strip_gap=1, strip_length=14, gap=55, length=7)
        road = view([CLEAR, strip, CLEAR], player=1, scroll=176.0)
        with mock.patch.object(advisor, "_quick_post_strip_vault") as vault:
            self.assertEqual(advisor.act(road, self.hud(distance_km=400), now=1.0), JUMP)
        vault.assert_not_called()
        self.assertEqual(advisor.fast_actions, ())

    def test_quick_trail_crossing_uses_two_keys_only_for_a_complete_reachable_strip(self):
        advisor = StrategyAdvisor(AdvisorParams(quick_strip_keys=True, manual_vault=True, quick_vault_gap_s=0.107))
        advisor._downhill_finished = True
        strip = lane(strip=(0, 1, 0), strip_gap=150, strip_length=80)
        road = view([lane(trail=1, trail_here=1), CLEAR, strip], player=0, scroll=GAME_SCROLL)
        state = self.hud(drafting=True, distance_km=400)
        advisor._state = state
        advisor.obstacles.update(road, 1.0)
        action = advisor._quick_trail_strip(road, state, 0, 1.0, 0.125)
        self.assertEqual(action, MOVE_DOWN)
        self.assertEqual(advisor.fast_actions, (MOVE_DOWN,))
        lined_up = (
            advisor.press_delay_s + advisor.params.input_latency_s + advisor.fast_gap_s
            + advisor.params.lane_change_s + advisor._quick_cross_extra(advisor.fast_gap_s)
        )
        self.assertLessEqual(lined_up, 150 / GAME_SCROLL)
        self.assertEqual(advisor.fast_gap_s, 0.1)

    def test_quick_trail_crossing_does_not_choose_a_partially_reachable_strip(self):
        advisor = StrategyAdvisor(AdvisorParams(quick_strip_keys=True, manual_vault=True))
        advisor._downhill_finished = True
        state = self.hud(drafting=True, distance_km=400)
        advisor._state = state
        too_close = lane(strip=(1, 0, 0), strip_gap=25, strip_length=80)
        road = view([lane(trail=1, trail_here=1), CLEAR, too_close], player=0, scroll=GAME_SCROLL)
        advisor.obstacles.update(road, 1.0)
        self.assertIsNone(advisor._quick_trail_strip(road, state, 0, 1.0, 0.125))
        self.assertEqual(advisor.fast_actions, ())

    def test_single_post_strip_vault_sends_only_one_arrow_50_ms_after_the_jump(self):
        for side, expected in ((0, MOVE_UP), (2, MOVE_DOWN)):
            with self.subTest(side=side):
                advisor = StrategyAdvisor(AdvisorParams(single_strip_vault=True, manual_vault=True))
                advisor._last_pickup = (1, 1.0)
                advisor._last_jump_at = 1.1
                advisor._kmh = 418.0
                road = view([CLEAR] * 3, player=1, scroll=GAME_SCROLL)
                state = self.hud(run_time_s=14.0, distance_km=400)
                with (
                    mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [(1.15, 1.4)] if i == side else []),
                    mock.patch.object(advisor.obstacles, "blocked", return_value=False),
                ):
                    advisor._single_post_strip_vault(road, state, 1, 1.1, clear_at=1.1)
                self.assertEqual(advisor.fast_actions, (expected,))
                self.assertEqual(advisor.fast_gap_s, 0.05)
                self.assertAlmostEqual(advisor._last_key_at, 1.15)
                self.assertEqual(advisor._pending[0], side)
                self.assertAlmostEqual(advisor._pending[1], 1.15)

    def test_single_post_strip_vault_can_use_measured_strip_clearance_before_hud_pickup_updates(self):
        advisor = StrategyAdvisor(AdvisorParams(single_strip_vault=True, manual_vault=True))
        advisor._last_pickup, advisor._last_jump_at, advisor._kmh = (0, 0.1), 1.1, 418.0
        road = view([CLEAR] * 3, player=1, scroll=GAME_SCROLL)
        with (
            mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [(1.15, 1.4)] if i == 0 else []),
            mock.patch.object(advisor.obstacles, "blocked", return_value=False),
        ):
            advisor._single_post_strip_vault(road, self.hud(run_time_s=14.0), 1, 1.0, clear_at=1.12)
        self.assertEqual(advisor.fast_actions, (MOVE_UP,))

    def test_single_post_strip_vault_requires_the_approximate_first_leg_and_a_clear_landing(self):
        road = view([CLEAR] * 3, player=1, scroll=GAME_SCROLL)
        for state, rival, blocked in (
            (self.hud(run_time_s=13.99), [(1.15, 1.4)], False),
            (self.hud(run_time_s=14.0, distance_km=1239), [(1.15, 1.4)], False),
            (self.hud(run_time_s=14.0), [(1.15, 1.8)], False),
            (self.hud(run_time_s=14.0), [], False),
            (self.hud(run_time_s=14.0), [(1.15, 1.4)], True),
        ):
            with self.subTest(state=state, rival=rival, blocked=blocked):
                advisor = StrategyAdvisor(AdvisorParams(single_strip_vault=True, manual_vault=True))
                advisor._last_pickup, advisor._last_jump_at, advisor._kmh = (1, 1.0), 1.1, 418.0
                with (
                    mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: rival if i == 0 else []),
                    mock.patch.object(advisor.obstacles, "blocked", return_value=blocked),
                ):
                    advisor._single_post_strip_vault(road, state, 1, 1.1, clear_at=1.1)
                self.assertEqual(advisor.fast_actions, ())

    def test_single_post_strip_vault_does_not_jump_over_a_strip_in_the_target_lane(self):
        advisor = StrategyAdvisor(AdvisorParams(single_strip_vault=True, manual_vault=True))
        advisor._last_pickup, advisor._last_jump_at, advisor._kmh = (1, 1.0), 1.1, 418.0
        strip = lane(strip=(1, 0, 0), strip_gap=20, strip_length=17)
        road = view([strip, CLEAR, CLEAR], player=1, scroll=GAME_SCROLL)
        with (
            mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [(1.15, 1.4)] if i == 0 else []),
            mock.patch.object(advisor.obstacles, "blocked", return_value=False),
        ):
            advisor._single_post_strip_vault(road, self.hud(run_time_s=14.0), 1, 1.1, clear_at=1.1)
        self.assertEqual(advisor.fast_actions, ())

    def test_single_post_strip_vault_requires_known_strip_clearance_before_the_jump(self):
        advisor = StrategyAdvisor(AdvisorParams(single_strip_vault=True, manual_vault=True))
        advisor._last_jump_at, advisor._kmh = 1.1, 418.0
        road = view([CLEAR] * 3, player=1, scroll=GAME_SCROLL)
        with (
            mock.patch.object(advisor.obstacles, "rivals", return_value=[(1.15, 1.4)]),
            mock.patch.object(advisor.obstacles, "blocked", return_value=False),
        ):
            for clear in (None, 1.2):
                advisor._single_post_strip_vault(road, self.hud(run_time_s=14.0), 1, 1.0, clear_at=clear)
                self.assertEqual(advisor.fast_actions, ())

    def test_single_vault_does_not_override_manual_double_trail_jump(self):
        advisor = StrategyAdvisor(AdvisorParams(
            single_strip_vault=True, manual_trail_assist=True, manual_vault=True,
        ))
        road = view([CLEAR] * 3, player=1, scroll=GAME_SCROLL)
        with (
            mock.patch.object(advisor, "_manual_trail_action", return_value=JUMP),
            mock.patch.object(advisor, "_single_post_strip_vault") as vault,
        ):
            self.assertEqual(advisor.act(road, self.hud(run_time_s=14.0), 1.0), JUMP)
        vault.assert_not_called()
        self.assertEqual(advisor.fast_actions, ())

    def test_single_vault_is_considered_on_the_existing_post_strip_jump(self):
        advisor = StrategyAdvisor(AdvisorParams(single_strip_vault=True, manual_vault=True))
        advisor._last_pickup = (1, 0.95)
        strip = lane(strip_here=1, strip_gap=1, strip_length=14, gap=55, length=7)
        road = view([CLEAR, strip, CLEAR], player=1, scroll=176.0)
        with mock.patch.object(advisor, "_single_post_strip_vault") as vault:
            self.assertEqual(advisor.act(road, self.hud(run_time_s=14.0), now=1.0), JUMP)
        vault.assert_called_once()

    def test_strip_trail_only_vaults_on_the_post_strip_jump_only_from_the_second_leg(self):
        strip = lane(strip_here=1, strip_gap=1, strip_length=14, gap=55, length=7)
        road = view([CLEAR, strip, CLEAR], player=1, scroll=176.0)
        for params, km, called in (
            (AdvisorParams(strip_trail_only=True, steady_lanes=True, strip_vault_from_km=1240.0), 1300, True),
            (AdvisorParams(strip_trail_only=True, steady_lanes=True, strip_vault_from_km=1240.0), 1000, True),
            (AdvisorParams(strip_trail_only=True, steady_lanes=True), 1300, False),
        ):
            with self.subTest(vault_from=params.strip_vault_from_km, km=km):
                advisor = StrategyAdvisor(params)
                advisor._last_pickup = (1, 0.95)
                with mock.patch.object(advisor, "_single_post_strip_vault") as vault:
                    self.assertEqual(advisor.act(road, self.hud(run_time_s=95.0, distance_km=km), now=1.0), JUMP)
                self.assertEqual(vault.called, called)

    def test_strip_vault_from_km_sends_the_arrow_only_from_that_distance(self):
        road = view([CLEAR] * 3, player=1, scroll=GAME_SCROLL)
        for km, expected in ((1239, ()), (1240, (MOVE_UP,)), (1450, (MOVE_UP,))):
            with self.subTest(km=km):
                advisor = StrategyAdvisor(AdvisorParams(
                    strip_trail_only=True, steady_lanes=True, strip_vault_from_km=1240.0,
                ))
                advisor._last_pickup, advisor._last_jump_at, advisor._kmh = (1, 1.0), 1.1, 418.0
                with (
                    mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [(1.15, 1.4)] if i == 0 else []),
                    mock.patch.object(advisor.obstacles, "blocked", return_value=False),
                ):
                    advisor._single_post_strip_vault(road, self.hud(run_time_s=95.0, distance_km=km), 1, 1.1, clear_at=1.1)
                self.assertEqual(advisor.fast_actions, expected)

    def test_strip_vault_opening_km_vaults_the_opening_post_strip_jumps_before_14_s(self):
        # The manual runs of 10 Dec 2026 vaulted the post-strip jumps at about 1, 3 and 25-27 km (6.7-17.3 s).
        road = view([CLEAR] * 3, player=1, scroll=GAME_SCROLL)
        for opening, km, run_time, expected in (
            (30.0, 1, 6.7, (MOVE_UP,)),
            (30.0, 26, 17.3, (MOVE_UP,)),
            (30.0, 45, 18.6, ()),
            (None, 3, 11.5, ()),
        ):
            with self.subTest(opening=opening, km=km):
                advisor = StrategyAdvisor(AdvisorParams(
                    strip_trail_only=True, steady_lanes=True, strip_vault_opening_km=opening,
                ))
                advisor._last_pickup, advisor._last_jump_at, advisor._kmh = (1, 1.0), 1.1, 418.0
                with (
                    mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [(1.15, 1.4)] if i == 0 else []),
                    mock.patch.object(advisor.obstacles, "blocked", return_value=False),
                ):
                    advisor._single_post_strip_vault(
                        road, self.hud(run_time_s=run_time, distance_km=km), 1, 1.1, clear_at=1.1
                    )
                self.assertEqual(advisor.fast_actions, expected)

    def test_strip_vault_opening_km_stops_after_the_first_three_opening_vaults(self):
        road = view([CLEAR] * 3, player=1, scroll=GAME_SCROLL)
        advisor = StrategyAdvisor(AdvisorParams(strip_trail_only=True, steady_lanes=True, strip_vault_opening_km=30.0))
        sent = []
        for _ in range(4):
            advisor.fast_actions = ()
            advisor._last_pickup, advisor._last_jump_at, advisor._kmh = (1, 1.0), 1.1, 418.0
            with (
                mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [(1.15, 1.4)] if i == 0 else []),
                mock.patch.object(advisor.obstacles, "blocked", return_value=False),
            ):
                advisor._single_post_strip_vault(road, self.hud(run_time_s=8.0, distance_km=3), 1, 1.1, clear_at=1.1)
            sent.append(advisor.fast_actions)
        self.assertEqual(sent, [(MOVE_UP,)] * 3 + [()])

    def test_strip_vault_pair_gap_vaults_into_a_rival_pair_lane_only_and_stays_there(self):
        # From the ferry on, the manual runs vaulted the rear car of a pair off a strip and drafted the front car.
        road = view([CLEAR] * 3, player=1, scroll=GAME_SCROLL)
        for rivals, expected in (([(1.15, 1.4), (2.4, 2.65)], (MOVE_UP,)), ([(1.15, 1.4)], ())):
            with self.subTest(rivals=len(rivals)):
                advisor = StrategyAdvisor(AdvisorParams(
                    strip_trail_only=True, steady_lanes=True, strip_vault_from_km=1240.0, strip_vault_pair_gap_s=1.6,
                ))
                advisor._last_pickup, advisor._last_jump_at, advisor._kmh = (1, 1.0), 1.1, 418.0
                with (
                    mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: rivals if i == 0 else []),
                    mock.patch.object(advisor.obstacles, "blocked", return_value=False),
                    mock.patch.object(advisor.obstacles, "next_arrival", side_effect=lambda i, t: 0.1 if i == 0 else 9.0),
                    mock.patch.object(advisor, "_vault_safe", return_value=True),
                ):
                    advisor._single_post_strip_vault(road, self.hud(run_time_s=95.0, distance_km=1300), 1, 1.1, clear_at=1.1)
                self.assertEqual(advisor.fast_actions, expected)

    def test_strip_trail_only_drafts_between_a_pair_and_jumps_out_over_the_front_car(self):
        params = AdvisorParams(
            strip_trail_only=True, steady_lanes=True, auto_double_trail=True, strip_vault_strip_clear_s=0.1,
        )
        rival = 1.0 + params.input_latency_s + params.jump_rise_s + params.auto_trail_jump_lead_s + 0.01
        clears = rival + params.jump_rise_s + PLAYER_LENGTH_PX / 200
        for strip_gap, expected in ((None, JUMP), (400, JUMP), (30, None)):
            with self.subTest(strip_gap=strip_gap):
                strip = CLEAR if strip_gap is None else lane(strip_gap=strip_gap, strip_length=14)
                road = view([CLEAR, lane(trail=1, trail_here=1), strip], player=1, scroll=GAME_SCROLL)
                advisor = StrategyAdvisor(params)
                advisor._kmh, advisor._current_lane = 418.0, 1
                with (
                    mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [(rival, clears)] if i == 1 else []),
                    mock.patch.object(advisor.obstacles, "windows", side_effect=lambda i: [(rival, clears)] if i == 1 else []),
                    mock.patch.object(advisor.obstacles, "closing_speed", return_value=200),
                    mock.patch.object(advisor.obstacles, "blocked", side_effect=lambda i, s, e: i == 2),
                ):
                    action = advisor._auto_trail_jump(road, self.hud(distance_km=1300, drafting=True), 1, 1.0, 0.125)
                self.assertEqual(action, expected)
                if expected == JUMP:
                    self.assertEqual(advisor.fast_actions, (MOVE_UP,))

    def test_strip_trail_only_runs_the_auto_trail_jump_with_auto_double_trail(self):
        road = view([CLEAR, lane(trail=1, trail_here=1), CLEAR], player=1, scroll=GAME_SCROLL)
        advisor = StrategyAdvisor(AdvisorParams(strip_trail_only=True, steady_lanes=True, auto_double_trail=True))
        with mock.patch.object(advisor, "_auto_trail_jump", return_value=JUMP) as auto:
            self.assertEqual(advisor.act(road, self.hud(run_time_s=95.0, distance_km=1300, drafting=True), 1.0), JUMP)
        auto.assert_called_once()

    def test_strip_trail_only_considers_an_opening_vault_without_second_leg_vaults(self):
        strip = lane(strip_here=1, strip_gap=1, strip_length=14, gap=55, length=7)
        road = view([CLEAR, strip, CLEAR], player=1, scroll=176.0)
        advisor = StrategyAdvisor(AdvisorParams(strip_trail_only=True, steady_lanes=True, strip_vault_opening_km=30.0))
        advisor._last_pickup = (1, 0.95)
        with mock.patch.object(advisor, "_single_post_strip_vault") as vault:
            self.assertEqual(advisor.act(road, self.hud(run_time_s=11.5, distance_km=3), now=1.0), JUMP)
        vault.assert_called_once()

    def test_strip_vault_from_km_never_vaults_with_another_strip_in_sight(self):
        strip = lane(strip=(0, 0, 1), strip_gap=200, strip_length=17)
        for lanes in ([CLEAR, CLEAR, strip], [strip, CLEAR, CLEAR]):
            with self.subTest(lanes=lanes):
                advisor = StrategyAdvisor(AdvisorParams(
                    strip_trail_only=True, steady_lanes=True, strip_vault_from_km=1240.0,
                ))
                advisor._last_pickup, advisor._last_jump_at, advisor._kmh = (1, 1.0), 1.1, 418.0
                road = view(lanes, player=1, scroll=GAME_SCROLL)
                with (
                    mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [(1.15, 1.4)] if i != 1 else []),
                    mock.patch.object(advisor.obstacles, "blocked", return_value=False),
                ):
                    advisor._single_post_strip_vault(road, self.hud(run_time_s=95.0, distance_km=1300), 1, 1.1, clear_at=1.1)
                self.assertEqual(advisor.fast_actions, ())

    def test_strip_vault_strip_clear_allows_a_strip_in_sight_only_beyond_the_clearance(self):
        strip = lane(strip=(0, 0, 1), strip_gap=200, strip_length=17)
        arrival = 1.1 + time_to(200, GAME_SCROLL)
        for clear_s, expected in ((0.0, (MOVE_UP,)), (5.0, ())):
            with self.subTest(clear_s=clear_s):
                advisor = StrategyAdvisor(AdvisorParams(
                    strip_trail_only=True, steady_lanes=True, strip_vault_from_km=1240.0,
                    strip_vault_strip_clear_s=clear_s,
                ))
                advisor._last_pickup, advisor._last_jump_at, advisor._kmh = (1, 1.0), 1.1, 418.0
                self.assertGreater(arrival, 1.1 + advisor._air_s())
                road = view([CLEAR, CLEAR, strip], player=1, scroll=GAME_SCROLL)
                with (
                    mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [(1.15, 1.4)] if i == 0 else []),
                    mock.patch.object(advisor.obstacles, "blocked", return_value=False),
                ):
                    advisor._single_post_strip_vault(road, self.hud(run_time_s=95.0, distance_km=1300), 1, 1.1, clear_at=1.1)
                self.assertEqual(advisor.fast_actions, expected)
                self.assertEqual(advisor.vault_checks.get("sent", 0), len(expected))

    def test_strip_vault_enter_slack_accepts_a_rival_arriving_after_the_arrow(self):
        for slack, expected in ((0.0, ()), (0.1, (MOVE_UP,))):
            with self.subTest(slack=slack):
                advisor = StrategyAdvisor(AdvisorParams(
                    strip_trail_only=True, steady_lanes=True, strip_vault_from_km=1240.0,
                    strip_vault_enter_slack_s=slack,
                ))
                advisor._last_pickup, advisor._last_jump_at, advisor._kmh = (1, 1.0), 1.1, 418.0
                reach = 1.1 + advisor.params.auto_vault_gap_s + advisor.params.input_latency_s
                road = view([CLEAR] * 3, player=1, scroll=GAME_SCROLL)
                with (
                    mock.patch.object(
                        advisor.obstacles, "rivals", side_effect=lambda i: [(reach + 0.05, 1.4)] if i == 0 else []
                    ),
                    mock.patch.object(advisor.obstacles, "blocked", return_value=False),
                ):
                    advisor._single_post_strip_vault(road, self.hud(run_time_s=95.0, distance_km=1300), 1, 1.1, clear_at=1.1)
                self.assertEqual(advisor.fast_actions, expected)
                if not expected:
                    self.assertEqual(advisor.vault_checks.get("no rival beside"), 1)

    def test_strip_vault_min_lead_vaults_only_a_rival_still_ahead_at_the_jump(self):
        for enter, expected in ((1.05, ()), (1.12, (MOVE_UP,))):
            with self.subTest(enter=enter):
                advisor = StrategyAdvisor(AdvisorParams(
                    strip_trail_only=True, steady_lanes=True, strip_vault_from_km=1240.0,
                    strip_vault_enter_slack_s=0.2, strip_vault_min_lead_s=0.01,
                ))
                advisor._last_pickup, advisor._last_jump_at, advisor._kmh = (1, 1.0), 1.1, 418.0
                road = view([CLEAR] * 3, player=1, scroll=GAME_SCROLL)
                with (
                    mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [(enter, 1.4)] if i == 0 else []),
                    mock.patch.object(advisor.obstacles, "blocked", return_value=False),
                ):
                    advisor._single_post_strip_vault(road, self.hud(run_time_s=95.0, distance_km=1300), 1, 1.1, clear_at=1.1)
                self.assertEqual(advisor.fast_actions, expected)

    def test_opening_vault_can_switch_beyond_a_rival_that_remains_beside_until_landing(self):
        advisor = StrategyAdvisor(AdvisorParams(
            strip_trail_only=True,
            steady_lanes=True,
            strip_vault_opening_km=30.0,
            auto_vault_gap_s=0.21,
            strip_vault_min_lead_s=-0.05,
        ))
        advisor._last_pickup, advisor._last_jump_at, advisor._kmh = (2, 1.0), 1.1, 208.0
        road = view([CLEAR] * 3, player=2, scroll=GAME_SCROLL)
        rival_window = (1.07, 2.18)  # enters 30 ms before the jump, clears 1.08 s after it

        with (
            mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [rival_window] if i == 1 else []),
            mock.patch.object(advisor.obstacles, "blocked", return_value=False),
        ):
            advisor._single_post_strip_vault(
                road, self.hud(run_time_s=6.83, distance_km=1.0), 2, 1.1, clear_at=1.1
            )

        self.assertEqual(advisor.fast_actions, (MOVE_UP, MOVE_UP))
        self.assertAlmostEqual(advisor.fast_gap_s, 0.21)
        self.assertAlmostEqual(advisor.fast_jump_gap_s, 0.21)
        self.assertEqual(advisor.note, "post-strip vault beyond rival lane 0")

    def test_opening_vault_does_not_switch_beyond_a_blocked_landing_lane(self):
        advisor = StrategyAdvisor(AdvisorParams(
            strip_trail_only=True,
            steady_lanes=True,
            strip_vault_opening_km=30.0,
            auto_vault_gap_s=0.21,
            strip_vault_min_lead_s=-0.05,
        ))
        advisor._last_pickup, advisor._last_jump_at, advisor._kmh = (2, 1.0), 1.1, 208.0
        road = view([CLEAR] * 3, player=2, scroll=GAME_SCROLL)
        rival_window = (1.07, 2.18)

        with (
            mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [rival_window] if i == 1 else []),
            mock.patch.object(advisor.obstacles, "blocked", side_effect=lambda i, *_: i == 0),
        ):
            advisor._single_post_strip_vault(
                road, self.hud(run_time_s=6.83, distance_km=1.0), 2, 1.1, clear_at=1.1
            )

        self.assertEqual(advisor.fast_actions, ())
        self.assertEqual(advisor.vault_checks.get("exit lane blocked at landing"), 1)

    def test_single_post_strip_vault_uses_configured_gap_for_rival_overlap_and_key(self):
        for gap, expected in ((0.005, (MOVE_UP,)), (0.1, ())):
            with self.subTest(gap=gap):
                advisor = StrategyAdvisor(AdvisorParams(
                    single_strip_vault=True, manual_vault=True, auto_vault_gap_s=gap,
                ))
                advisor._last_jump_at, advisor._kmh = 1.1, 418.0
                road = view([CLEAR] * 3, player=1, scroll=GAME_SCROLL)
                with (
                    mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [(1.14, 1.2)] if i == 0 else []),
                    mock.patch.object(advisor.obstacles, "blocked", return_value=False),
                ):
                    advisor._single_post_strip_vault(road, self.hud(run_time_s=14.0), 1, 1.1, clear_at=1.1)
                self.assertEqual(advisor.fast_actions, expected)
                if expected:
                    self.assertEqual(advisor.fast_gap_s, gap)
                    self.assertAlmostEqual(advisor._pending[1], 1.1 + gap)

    def test_post_strip_vault_returns_when_original_lane_has_a_later_obstacle(self):
        for side, outward, back in ((0, MOVE_UP, MOVE_DOWN), (2, MOVE_DOWN, MOVE_UP)):
            with self.subTest(side=side):
                advisor = StrategyAdvisor(AdvisorParams(single_strip_vault=True, manual_vault=True, auto_vault_gap_s=0.1))
                advisor._last_jump_at, advisor._kmh = 1.1, 418.0
                road = view([CLEAR] * 3, player=1, scroll=GAME_SCROLL)
                windows = {1: [(3.0, 3.1)], side: [(1.15, 1.5), (2.3, 2.4)]}
                with (
                    mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [(1.15, 1.5)] if i == side else []),
                    mock.patch.object(advisor.obstacles, "windows", side_effect=lambda i: windows.get(i, [])),
                ):
                    advisor._single_post_strip_vault(road, self.hud(run_time_s=14.0), 1, 1.1, clear_at=1.1)
                self.assertEqual(advisor.fast_actions, (outward, back))
                self.assertEqual(advisor.fast_gap_s, 0.1)
                self.assertEqual(advisor.fast_jump_gap_s, 0.1)
                self.assertAlmostEqual(advisor._last_key_at, 1.3)
                self.assertEqual(advisor._pending[0], 1)
                self.assertAlmostEqual(advisor._pending[1], 1.3)
                self.assertEqual(advisor._last_direction, 1 - side)

    def test_post_strip_vault_keeps_one_arrow_without_a_safe_later_original_lane(self):
        for original, target, gap in (
            (2.3, 3.0, 0.1),
            (math.inf, math.inf, 0.1),
            (2.0, 1.9, 0.1),
            (3.0, 2.3, 0.3),
        ):
            with self.subTest(original=original, target=target, gap=gap):
                advisor = StrategyAdvisor(AdvisorParams(single_strip_vault=True, manual_vault=True, auto_vault_gap_s=gap))
                advisor._last_jump_at, advisor._kmh = 1.1, 418.0
                road = view([CLEAR] * 3, player=1, scroll=GAME_SCROLL)
                windows = {
                    1: [] if math.isinf(original) else [(original, original + 0.1)],
                    0: [(1.15, 1.5)] + ([] if math.isinf(target) else [(target, target + 0.1)]),
                }
                with (
                    mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [(1.15, 1.5)] if i == 0 else []),
                    mock.patch.object(advisor.obstacles, "windows", side_effect=lambda i: windows.get(i, [])),
                ):
                    advisor._single_post_strip_vault(road, self.hud(run_time_s=14.0), 1, 1.1, clear_at=1.1)
                self.assertEqual(advisor.fast_actions, (MOVE_UP,))
                self.assertEqual(advisor._pending[0], 0)

    def test_post_strip_vault_does_not_return_over_an_upcoming_original_lane_strip(self):
        advisor = StrategyAdvisor(AdvisorParams(single_strip_vault=True, manual_vault=True, auto_vault_gap_s=0.1))
        advisor._last_jump_at, advisor._kmh = 1.1, 418.0
        road = view([CLEAR, lane(strip_gap=40, strip_length=20), CLEAR], player=1, scroll=GAME_SCROLL)
        windows = {0: [(1.15, 1.5), (2.3, 2.4)], 1: [(3.0, 3.1)]}
        with (
            mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [(1.15, 1.5)] if i == 0 else []),
            mock.patch.object(advisor.obstacles, "windows", side_effect=lambda i: windows.get(i, [])),
        ):
            advisor._single_post_strip_vault(road, self.hud(run_time_s=14.0), 1, 1.1, clear_at=1.1)
        self.assertEqual(advisor.fast_actions, (MOVE_UP,))
        self.assertEqual(advisor._pending[0], 0)

    def test_auto_trail_jumps_close_behind_the_rival_and_steers_out_50_ms_later(self):
        params = AdvisorParams(auto_double_trail=True, manual_vault=True, vault=False)
        road = view([CLEAR, lane(trail=1, trail_here=1), CLEAR], player=1, scroll=GAME_SCROLL)
        for km, expected in ((1300, True), (1000, False)):
            with self.subTest(km=km):
                advisor = StrategyAdvisor(params)
                advisor._kmh, advisor._current_lane = 418.0, 1
                rival = 1.0 + params.input_latency_s + params.jump_rise_s + params.auto_trail_jump_lead_s + 0.01
                clears = rival + params.jump_rise_s + PLAYER_LENGTH_PX / 200
                with (
                    mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [(rival, clears)] if i == 1 else []),
                    mock.patch.object(advisor.obstacles, "windows", side_effect=lambda i: [(rival, clears)] if i == 1 else []),
                    mock.patch.object(advisor.obstacles, "closing_speed", return_value=200),
                    mock.patch.object(advisor.obstacles, "blocked", side_effect=lambda i, s, e: i == 0),
                ):
                    action = advisor._auto_trail_jump(road, self.hud(distance_km=km, drafting=True), 1, 1.0, 0.125)
                if expected:
                    self.assertEqual(action, JUMP)
                    self.assertEqual(advisor.fast_actions, (MOVE_DOWN,))
                    self.assertEqual(advisor.fast_gap_s, 0.05)
                    self.assertEqual(advisor._pending[0], 2)
                    self.assertTrue(advisor.note.startswith("auto trail vault out 2"))
                else:
                    self.assertIsNone(action)

    def test_auto_trail_waits_past_full_rise_but_keeps_half_rise_at_the_rival(self):
        params = AdvisorParams(auto_double_trail=True, manual_vault=True, vault=False)
        self.assertLess(params.auto_trail_jump_lead_s, 0)
        road = view([CLEAR, lane(trail=1, trail_here=1), CLEAR], player=1, scroll=GAME_SCROLL)
        full_rise = 1.0 + params.input_latency_s + params.jump_rise_s
        for rival, delay in ((full_rise, -params.auto_trail_jump_lead_s), (full_rise - params.jump_rise_s / 2 - 0.01, None)):
            with self.subTest(rival=rival):
                advisor = StrategyAdvisor(params)
                advisor._kmh, advisor._current_lane = 418.0, 1
                clears = rival + params.jump_rise_s + PLAYER_LENGTH_PX / 200
                with (
                    mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [(rival, clears)] if i == 1 else []),
                    mock.patch.object(advisor.obstacles, "windows", side_effect=lambda i: [(rival, clears)] if i == 1 else []),
                    mock.patch.object(advisor.obstacles, "closing_speed", return_value=200),
                    mock.patch.object(advisor.obstacles, "blocked", side_effect=lambda i, s, e: i == 0),
                ):
                    action = advisor._auto_trail_jump(road, self.hud(distance_km=1300, drafting=True), 1, 1.0, 0.125)
                if delay is None:
                    self.assertIsNone(action)
                else:
                    self.assertEqual(action, JUMP)
                    self.assertAlmostEqual(advisor.press_delay_s, delay)

    def test_auto_trail_leaves_the_trail_to_the_planner_without_a_clear_landing(self):
        params = AdvisorParams(auto_double_trail=True, manual_vault=True, vault=False)
        advisor = StrategyAdvisor(params)
        advisor._kmh, advisor._current_lane = 418.0, 1
        road = view([CLEAR, lane(trail=1, trail_here=1), CLEAR], player=1, scroll=GAME_SCROLL)
        rival = 1.2
        with (
            mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [(rival, rival + 0.4)] if i == 1 else []),
            mock.patch.object(advisor.obstacles, "windows", side_effect=lambda i: [(rival, rival + 0.4)] if i == 1 else []),
            mock.patch.object(advisor.obstacles, "blocked", return_value=True),
        ):
            self.assertIsNone(advisor._auto_trail_jump(road, self.hud(distance_km=1300, drafting=True), 1, 1.0, 0.125))
        self.assertEqual(advisor.fast_actions, ())

    def test_auto_trail_holds_after_rear_car_entry_and_until_front_car_is_close(self):
        params = AdvisorParams(auto_double_trail=True, manual_vault=True, vault=False)
        road = view([CLEAR, lane(trail=1, trail_here=1, gap=200, length=40), CLEAR], player=1, scroll=200)
        for jumped, closed in ((None, False), (9.9, False), (None, True)):
            with self.subTest(jumped=jumped, closed=closed):
                advisor = StrategyAdvisor(params)
                advisor._kmh, advisor._current_lane, advisor._last_jump_at = 418.0, 1, jumped
                windows = [(9.8, 10.3), (11.0, 11.0 + (40 + PLAYER_LENGTH_PX) / 200)]
                with (
                    mock.patch.object(advisor.obstacles, "update"),
                    mock.patch.object(advisor.obstacles, "rivals", return_value=windows),
                    mock.patch.object(advisor.obstacles, "windows", side_effect=lambda i: windows if i == 1 else []),
                    mock.patch.object(advisor.obstacles, "closing_speed", return_value=200),
                    mock.patch.object(advisor.obstacles, "blocked", side_effect=lambda i, s, e: i == 0 or closed),
                    mock.patch.object(advisor, "_air_steer") as steer,
                ):
                    self.assertEqual(advisor.act(road, self.hud(distance_km=1300, drafting=True), 10.0), STAY)
                steer.assert_not_called()
                self.assertEqual(advisor.note, "auto trail: entry landing" if jumped else "auto trail: drafting")
                self.assertEqual(advisor.fast_actions, ())

    def test_auto_trail_jump_targets_one_front_car_length_and_uses_fast_exit(self):
        params = AdvisorParams(auto_double_trail=True, manual_vault=True, vault=False, auto_vault_gap_s=0.005)
        road = view([CLEAR, lane(trail=1, trail_here=1, length=40), CLEAR], player=1, scroll=200)
        advisor = StrategyAdvisor(params)
        advisor._kmh, advisor._current_lane = 418.0, 1
        rival = 10.0 + params.input_latency_s + 40 / 200 + params.auto_trail_jump_lead_s + 0.01
        windows = [(rival, rival + (40 + PLAYER_LENGTH_PX) / 200)]
        with (
            mock.patch.object(advisor.obstacles, "rivals", return_value=windows),
            mock.patch.object(advisor.obstacles, "windows", side_effect=lambda i: windows if i == 1 else []),
            mock.patch.object(advisor.obstacles, "closing_speed", return_value=200),
            mock.patch.object(advisor.obstacles, "blocked", side_effect=lambda i, s, e: i == 0),
        ):
            self.assertEqual(
                advisor._auto_trail_jump(road, self.hud(distance_km=1300, drafting=True), 1, 10.0, 0.125), JUMP
            )
        self.assertAlmostEqual(advisor.press_delay_s, 0.01)
        self.assertEqual(advisor.fast_actions, (MOVE_DOWN,))
        self.assertEqual(advisor.fast_gap_s, 0.005)

    def test_auto_trail_does_not_hold_when_a_cone_precedes_the_front_car(self):
        params = AdvisorParams(auto_double_trail=True, manual_vault=True, vault=False)
        advisor = StrategyAdvisor(params)
        road = view([CLEAR, lane(trail=1, trail_here=1), CLEAR], player=1, scroll=200)
        with (
            mock.patch.object(advisor.obstacles, "rivals", return_value=[(11.0, 11.5)]),
            mock.patch.object(advisor.obstacles, "windows", return_value=[(10.1, 10.2), (11.0, 11.5)]),
        ):
            self.assertIsNone(
                advisor._auto_trail_jump(road, self.hud(distance_km=1300, drafting=True), 1, 10.0, 0.125)
            )

    def test_single_post_strip_vault_runs_again_from_calais_with_auto_double_trail(self):
        road = view([CLEAR] * 3, player=1, scroll=GAME_SCROLL)
        for auto, expected in ((False, ()), (True, (MOVE_UP,))):
            with self.subTest(auto=auto):
                advisor = StrategyAdvisor(AdvisorParams(single_strip_vault=True, manual_vault=True, auto_double_trail=auto))
                advisor._last_pickup, advisor._last_jump_at, advisor._kmh = (1, 1.0), 1.1, 418.0
                with (
                    mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [(1.15, 1.4)] if i == 0 else []),
                    mock.patch.object(advisor.obstacles, "blocked", return_value=False),
                ):
                    advisor._single_post_strip_vault(road, self.hud(run_time_s=90.0, distance_km=1300), 1, 1.1, clear_at=1.1)
                self.assertEqual(advisor.fast_actions, expected)

    def test_quick_post_strip_vault_follows_existing_jump_only_after_downhill_and_pickup(self):
        for side, expected in ((0, (MOVE_UP, MOVE_DOWN)), (2, (MOVE_DOWN, MOVE_UP))):
            advisor = StrategyAdvisor(AdvisorParams(quick_strip_keys=True, manual_vault=True))
            advisor._last_pickup = (1, 1.0)
            advisor._last_jump_at = 1.1
            road = view([CLEAR] * 3, player=1, scroll=GAME_SCROLL)
            state = self.hud(distance_km=400)
            with mock.patch.object(advisor.obstacles, "rivals", side_effect=lambda i: [(1.1, 1.5)] if i == side else []):
                advisor._quick_post_strip_vault(road, state, 1, 1.1)
                self.assertEqual(advisor.fast_actions, ())
                advisor._downhill_finished = True
                advisor._quick_post_strip_vault(road, state, 1, 1.1)
                self.assertEqual(advisor.fast_actions, expected)
                self.assertEqual(advisor.fast_gap_s, 0.107)
                self.assertAlmostEqual(advisor._last_key_at, 1.1 + 0.005 + 0.107)

    def test_trail_jump_does_not_send_an_exit_into_a_newly_blocked_lane(self):
        advisor = StrategyAdvisor(AdvisorParams())
        advisor._last_jump_at = advisor._last_key_at = 1.0
        advisor._kmh = 418.0
        advisor._trail_exit = (1, 0, 1.18, 1.0)
        advisor._trail_exit_strict = True
        blocked = lane(obstacle_here=1.0)
        road = view([blocked, CLEAR, blocked], player=1, scroll=GAME_SCROLL)
        advisor.obstacles.update(road, 1.2)
        self.assertEqual(advisor._trail_air_exit(road, 1, 1.2, 0.125), STAY)
        self.assertEqual(advisor.note, "trail air exit blocked")


class ShaperTests(unittest.TestCase):
    weights = config.STRATEGY_WEIGHTS

    def reward(self, shaper, action, before, after=None, state_before=None, state_after=None, now=0.0):
        return shaper.reward(
            before,
            after or before,
            action,
            state_before or HudState(),
            state_after or HudState(),
            now,
        )

    def test_unneeded_jump_costs_more_than_a_jump_over_an_obstacle(self):
        open_road = view([CLEAR] * 3)
        obstacle_ahead = view([CLEAR, lane(obstacle=(1.0, 0.0, 0.0)), CLEAR])

        plain = self.reward(StrategyShaper(), JUMP, open_road)
        needed = self.reward(StrategyShaper(), JUMP, obstacle_ahead)

        self.assertAlmostEqual(plain, self.weights["jump"] + self.weights["jump_unneeded"])
        self.assertAlmostEqual(
            needed, self.weights["jump"] + self.weights["obstacle_ahead"]
        )
        self.assertLess(plain, needed)

    def test_rewards_chain_growth(self):
        reward = self.reward(
            StrategyShaper(), STAY, view([CLEAR] * 3), state_before=HudState(chain=2), state_after=HudState(chain=3)
        )

        self.assertAlmostEqual(reward, self.weights["chain_gain"])

    def test_penalises_reversing_a_lane_change_quickly(self):
        shaper = StrategyShaper()
        road = view([CLEAR] * 3)

        self.assertEqual(self.reward(shaper, MOVE_UP, road, now=0.0), 0.0)
        self.assertAlmostEqual(self.reward(shaper, MOVE_DOWN, road, now=1.0), self.weights["reversal"])
        self.assertEqual(self.reward(shaper, MOVE_UP, road, now=10.0), 0.0)

    def test_penalises_steering_into_a_blocked_lane_and_rewards_evasion(self):
        shaper = StrategyShaper()
        blocked_ahead = view([lane(obstacle=(1.0, 0.0, 0.0)), CLEAR, CLEAR], player=1)
        self.assertAlmostEqual(
            self.reward(shaper, MOVE_UP, blocked_ahead), self.weights["blocked_lane_change"]
        )

        before = view([CLEAR, lane(obstacle=(1.0, 0.0, 0.0)), CLEAR], player=1)
        after = view([CLEAR] * 3, player=0)
        self.assertAlmostEqual(self.reward(StrategyShaper(), MOVE_UP, before, after), self.weights["evasion"])

    def test_penalises_cutting_a_strip_short(self):
        riding = view([CLEAR, lane(strip_here=1.0), CLEAR])

        self.assertAlmostEqual(self.reward(StrategyShaper(), MOVE_UP, riding), self.weights["strip_exit"])
        self.assertAlmostEqual(
            self.reward(StrategyShaper(), JUMP, riding), self.weights["strip_exit"] + self.weights["jump"]
            + self.weights["jump_unneeded"]
        )
        self.assertEqual(self.reward(StrategyShaper(), STAY, riding), 0.0)

    def test_penalises_leaving_a_trail_early_unless_heading_for_a_strip(self):
        drafting = HudState(drafting=True)
        early = view([CLEAR, lane(trail_here=1.0, obstacle=(0.0, 1.0, 0.0)), CLEAR])
        for_strip = view([lane(strip=(1.0, 0.0, 0.0)), lane(trail_here=1.0, obstacle=(0.0, 1.0, 0.0)), CLEAR])

        self.assertAlmostEqual(
            self.reward(StrategyShaper(), MOVE_UP, early, state_before=drafting), self.weights["trail_exit_early"]
        )
        self.assertEqual(self.reward(StrategyShaper(), MOVE_UP, for_strip, state_before=drafting), 0.0)


class MetricsTests(unittest.TestCase):
    def test_counts_strip_exits_and_attributes_hits_to_the_last_input(self):
        metrics = DrivingMetrics()
        riding = view([CLEAR, lane(strip_here=1.0), CLEAR])
        road = view([CLEAR] * 3)

        metrics.update(riding, MOVE_UP, HudState(spare_hits=4, chain=1), HudState(spare_hits=4, chain=1), now=1.0)
        metrics.update(road, JUMP, HudState(spare_hits=4), HudState(spare_hits=4), now=2.0)
        metrics.update(
            road,
            STAY,
            HudState(spare_hits=4, charge_pct=50.0, chain=1),
            HudState(spare_hits=3, charge_pct=53.0, chain=2),
            now=2.5,
        )
        metrics.update(road, STAY, HudState(spare_hits=3), HudState(spare_hits=2), now=5.0)

        summary = metrics.summary()
        self.assertEqual(
            (summary["lane_changes"], summary["strip_exits"], summary["jumps"]),
            (1, 1, 1),
        )
        self.assertEqual((summary["hits"], summary["hits_after_jump"], summary["hits_without_reaction"]), (2, 1, 1))
        self.assertEqual((summary["strip_pickups"], summary["max_chain"], summary["charge_gained_pct"]), (1, 2, 3.0))
        self.assertEqual(summary["duration_s"], 4.0)

    def test_counts_lane_keys_in_the_air_apart_from_lane_changes(self):
        metrics = DrivingMetrics()
        road, state = view([CLEAR] * 3), HudState(spare_hits=3)
        for action, now in ((JUMP, 1.0), (MOVE_UP, 1.15), (MOVE_DOWN, 1.4), (MOVE_DOWN, 2.0)):
            metrics.update(road, action, state, state, now)

        summary = metrics.summary()
        self.assertEqual((summary["air_moves"], summary["vault_attempts"], summary["lane_changes"]), (2, 1, 1))

    def test_counts_the_vaults_the_advisor_started_from_its_notes(self):
        metrics = DrivingMetrics()
        for note in (None, "vault 0 +0.33", "air steer 2", "vault 2 +0.35 on jump", "side vault 0 +0.06"):
            metrics.note_advice(note)

        self.assertEqual((metrics.summary()["vaults"], metrics.summary()["side_vaults"]), (2, 1))

    def test_measures_strip_capture_and_mission_score(self):
        metrics = DrivingMetrics()
        empty = view([CLEAR] * 3)
        two_strips = view([lane(strip_here=1.0), lane(strip_here=1.0), CLEAR])
        metrics.update(empty, STAY, HudState(chain=0, spare_hits=3), HudState(chain=0, spare_hits=3), 0.0)
        metrics.update(two_strips, STAY, HudState(chain=0, spare_hits=3), HudState(chain=1, spare_hits=3), 0.1)
        metrics.update(two_strips, STAY, HudState(chain=1, spare_hits=3), HudState(chain=1, spare_hits=2), 0.2)

        summary = metrics.summary()
        self.assertEqual((summary["strips_passed"], summary["strip_capture_pct"]), (2, 50.0))
        self.assertEqual(summary["mission_score"], 10.0 * 1 - 10.0 * 1)


class ScrollTests(unittest.TestCase):
    def profile(self):
        values = np.zeros(100, dtype=np.float32)
        values[[40, 41, 60, 75]] = 10.0
        return values

    def test_finds_how_far_the_road_moved_left(self):
        self.assertEqual(best_shift(self.profile(), np.roll(self.profile(), -6), max_shift=20), 6)
        self.assertIsNone(best_shift(self.profile(), np.zeros(100, dtype=np.float32), max_shift=20))

    def test_estimates_speed_from_successive_profiles_and_defaults_without_signal(self):
        estimator = ScrollEstimator()

        self.assertEqual(estimator.update(self.profile(), now=0.0), config.DEFAULT_SCROLL_PX_S)
        self.assertAlmostEqual(estimator.update(np.roll(self.profile(), -6), now=0.1), 60.0)
        estimator.reset()
        self.assertEqual(estimator.update(np.zeros(100, dtype=np.float32), now=1.0), config.DEFAULT_SCROLL_PX_S)

    def test_believes_a_much_faster_scroll_only_once_it_repeats(self):
        estimator = ScrollEstimator()
        profile, now = self.profile(), 0.0
        estimator.update(profile, now)
        for shift in (6, 6, 6, 20):
            profile, now = np.roll(profile, -shift), now + 0.1
            speed = estimator.update(profile, now)
        self.assertAlmostEqual(speed, 60.0)

        for _ in range(4):
            profile, now = np.roll(profile, -20), now + 0.1
            speed = estimator.update(profile, now)
        self.assertGreater(speed, 60.0)


if __name__ == "__main__":
    unittest.main()
