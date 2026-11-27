import cv2
import numpy as np
import pytest

from formula_e_agent.capture.frame_source import FrameUnavailableError
from formula_e_agent.perception.game_state import (
    DetectionFrame,
    MotionEstimate,
    TrackDetection,
    associate_detections,
)
from formula_e_agent.perception.recognizer import (
    _merge_tyre_candidates,
    find_possible_barriers,
    find_possible_cones,
    find_possible_player_appearances,
    find_possible_player_lane,
    find_possible_surge_strips,
    find_possible_tyres,
)


def frame(timestamp, detections, *, width=1000, height=500):
    return DetectionFrame(timestamp, width, height, tuple(detections))


def detection(kind, lane, left, right):
    return TrackDetection(kind, lane, left, right)


@pytest.mark.parametrize("scale", [1.0, 0.625])
def test_possible_tyre_recognition_requires_dark_shape_and_highlights(scale):
    image = np.full((490, 1199, 3), 75, dtype=np.uint8)
    cv2.ellipse(image, (510, 410), (13, 10), 0, 0, 360, (35, 40, 45), -1)
    cv2.line(image, (505, 405), (515, 408), (160, 165, 170), 2)
    cv2.line(image, (506, 411), (516, 414), (160, 165, 170), 2)
    cv2.ellipse(image, (700, 410), (13, 10), 0, 0, 360, (35, 40, 45), -1)
    if scale != 1:
        image = cv2.resize(image, None, fx=scale, fy=scale)
    edges = tuple(round(y * scale) for y in (257, 320, 386, 455))
    candidates = find_possible_tyres(image, lane_edges=edges)
    assert len(candidates) == 1
    assert candidates[0].kind == "possible_tyre_stack"
    assert candidates[0].lane == 3
    assert candidates[0].left_x <= 510 * scale <= candidates[0].right_x


@pytest.mark.parametrize("y", [257, 261, 320, 386, 451, 455])
def test_tyre_candidate_cannot_be_assigned_across_lane_boundaries(y):
    image = np.full((490, 1199, 3), 75, dtype=np.uint8)
    cv2.ellipse(image, (510, y), (13, 10), 0, 0, 360, (35, 40, 45), -1)
    cv2.line(image, (505, y - 5), (515, y - 2), (100, 105, 110), 1)
    cv2.line(image, (506, y + 1), (516, y + 4), (100, 105, 110), 1)
    assert find_possible_tyres(image, lane_edges=(257, 320, 386, 455)) == ()


def test_tyre_highlights_must_not_come_from_bright_background():
    image = np.full((490, 1199, 3), 120, dtype=np.uint8)
    cv2.ellipse(image, (510, 410), (13, 10), 0, 0, 360, (35, 40, 45), -1)

    assert find_possible_tyres(image, lane_edges=(257, 320, 386, 455)) == ()


@pytest.mark.parametrize("scale", [1.0, 0.625])
def test_finds_lighter_resampled_tyre_candidate_without_duplicating_dark_candidate(scale):
    image = np.full((490, 1199, 3), 90, dtype=np.uint8)
    for center, value in ((400, 40), (700, 70)):
        cv2.ellipse(image, (center, 410), (13, 10), 0, 0, 360, (value, value, value), -1)
        cv2.line(image, (center - 5, 405), (center + 5, 408), (160, 165, 170), 2)
        cv2.line(image, (center - 4, 411), (center + 6, 414), (160, 165, 170), 2)
    cv2.ellipse(image, (900, 410), (13, 10), 0, 0, 360, (70, 70, 70), -1)
    if scale != 1:
        image = cv2.resize(image, None, fx=scale, fy=scale)
    edges = tuple(round(y * scale) for y in (257, 320, 386, 455))

    candidates = find_possible_tyres(image, lane_edges=edges)

    assert len(candidates) == 2
    assert candidates[0].left_x <= 400 * scale <= candidates[0].right_x
    assert candidates[1].left_x <= 700 * scale <= candidates[1].right_x


def test_tyre_candidate_merge_preserves_ambiguous_overlaps():
    dark = [detection("possible_tyre_stack", 1, 10, 30), detection("possible_tyre_stack", 1, 25, 45)]
    lighter = [detection("possible_tyre_stack", 1, 12, 42)]
    assert len(_merge_tyre_candidates(dark, lighter)) == 3


def test_tyre_candidate_allows_25_pixel_silhouette_but_not_taller_shape():
    image = np.full((490, 1199, 3), 90, dtype=np.uint8)
    for center, radius in ((400, 12), (700, 13)):
        cv2.ellipse(image, (center, 410), (13, radius), 0, 0, 360, (40, 40, 40), -1)
        cv2.line(image, (center - 5, 405), (center + 5, 408), (160, 165, 170), 2)
        cv2.line(image, (center - 4, 411), (center + 6, 414), (160, 165, 170), 2)

    candidates = find_possible_tyres(image, lane_edges=(257, 320, 386, 455))

    assert len(candidates) == 1
    assert candidates[0].left_x <= 400 <= candidates[0].right_x


def test_tyre_candidate_rejects_tall_dark_shape_with_only_sparse_bright_pixels():
    image = np.full((490, 1199, 3), 90, dtype=np.uint8)
    cv2.ellipse(image, (400, 410), (13, 12), 0, 0, 360, (70, 70, 70), -1)
    image[407, 396] = (160, 160, 160)
    image[413, 404] = (160, 160, 160)

    assert find_possible_tyres(image, lane_edges=(257, 320, 386, 455)) == ()


def player_template():
    template = np.full((18, 30, 3), 30, dtype=np.uint8)
    cv2.rectangle(template, (4, 8), (25, 13), (220, 80, 40), -1)
    cv2.rectangle(template, (12, 4), (17, 7), (240, 240, 240), -1)
    cv2.circle(template, (8, 14), 3, (20, 20, 20), -1)
    cv2.circle(template, (23, 14), 3, (20, 20, 20), -1)
    return template


def test_offline_player_appearance_returns_all_separate_matches_without_inferring_lane():
    image = np.full((100, 200, 3), 50, dtype=np.uint8)
    template = player_template()
    image[12:30, 20:50] = template
    image[65:83, 140:170] = template

    result = find_possible_player_appearances(image, template, threshold=0.99)

    assert {(item.left_x, item.top_y) for item in result.matches} == {(20, 12), (140, 65)}
    assert all(item.similarity == pytest.approx(1) for item in result.matches)
    assert result.truncated is False


def test_player_appearance_reports_when_candidate_limit_is_reached():
    template = player_template()
    image = np.full((120, 450, 3), 50, dtype=np.uint8)
    for x in range(10, 375, 33):
        image[20:38, x:x + 30] = template
    result = find_possible_player_appearances(image, template, threshold=0.99)
    assert len(result.matches) == 10
    assert result.truncated is True


def test_player_appearance_reports_no_match_when_frame_is_unrelated():
    image = np.full((100, 200, 3), 50, dtype=np.uint8)
    result = find_possible_player_appearances(image, player_template(), threshold=0.99)
    assert result.matches == ()
    assert result.truncated is False


@pytest.mark.parametrize("threshold", [0, -0.5, 1.01, float("nan"), True])
def test_player_appearance_rejects_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        find_possible_player_appearances(
            np.zeros((50, 50, 3), dtype=np.uint8), player_template(), threshold=threshold
        )


def test_player_appearance_rejects_constant_or_oversized_templates():
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        find_possible_player_appearances(image, np.full((5, 5, 3), (0, 0, 255), dtype=np.uint8), threshold=0.8)
    with pytest.raises(ValueError):
        find_possible_player_appearances(image, np.zeros((41, 5, 3), dtype=np.uint8), threshold=0.8)


@pytest.mark.parametrize(
    ("top", "expected"), [(10, 1), (12, 1), (30, 2), (40, 2), (70, 3), (82, 3), (25, None)]
)
def test_possible_player_lane_requires_a_unique_match_wholly_inside_one_lane(top, expected):
    template = player_template()
    image = np.full((100, 200, 3), 50, dtype=np.uint8)
    image[top:top + 18, 20:50] = template

    result = find_possible_player_lane(
        image, template, threshold=0.99, lane_edges=(0, 30, 60, 100)
    )

    assert result.candidate_lane == expected
    assert len(result.appearance.matches) == 1


@pytest.mark.parametrize("count", [0, 2, 11])
def test_possible_player_lane_is_unknown_without_a_unique_nontruncated_match(count):
    template = player_template()
    image = np.full((100, 450, 3), 50, dtype=np.uint8)
    for index in range(count):
        x = 10 + index * 33
        image[10:28, x:x + 30] = template

    result = find_possible_player_lane(
        image, template, threshold=0.99, lane_edges=(0, 30, 60, 100)
    )

    assert result.candidate_lane is None
    assert result.appearance.truncated is (count > 10)


def test_possible_player_lane_rejects_invalid_lane_boundaries():
    with pytest.raises(ValueError, match="lane boundaries"):
        find_possible_player_lane(
            np.full((100, 200, 3), 50, dtype=np.uint8),
            player_template(), threshold=0.99, lane_edges=(0, 60, 30, 100),
        )


def associate(previous, current, *, now_ns=1_060_000_000, front=100, limit=30):
    return associate_detections(
        previous,
        current,
        now_ns=now_ns,
        player_front_x=front,
        max_displacement_px=limit,
    )


def test_existing_motion_estimate_construction_does_not_infer_association():
    estimate = MotionEstimate(detection("cone", 1, 200, 220), None, None, None)
    assert estimate.association_status == "unknown"


def test_associates_only_matching_kind_and_lane_and_estimates_alignment():
    previous = frame(1_000_000_000, [
        detection("cone", 1, 200, 220),
        detection("car", 2, 200, 240),
    ])
    current = frame(1_050_000_000, [
        detection("car", 2, 195, 235),
        detection("cone", 1, 190, 210),
        detection("cone", 3, 195, 215),
    ])

    car, cone, new = associate(previous, current)

    assert car.horizontal_speed_px_s == pytest.approx(-100)
    assert car.association_status == "matched"
    assert car.seconds_until_front_alignment == pytest.approx(0.95)
    assert cone.horizontal_speed_px_s == pytest.approx(-200)
    assert cone.seconds_until_front_alignment == pytest.approx(0.45)
    assert new.previous is None
    assert new.association_status == "unmatched"
    assert new.horizontal_speed_px_s is None
    assert new.seconds_until_front_alignment is None


def test_ambiguous_nearby_objects_are_not_associated():
    previous = frame(1_000_000_000, [
        detection("car", 1, 200, 220),
        detection("car", 1, 210, 230),
    ])
    current = frame(1_050_000_000, [detection("car", 1, 195, 215)])

    (result,) = associate(previous, current)

    assert result.previous is None
    assert result.association_status == "ambiguous"
    assert result.horizontal_speed_px_s is None
    assert result.seconds_until_front_alignment is None


def test_one_previous_object_cannot_match_multiple_current_objects():
    previous = frame(1_000_000_000, [detection("car", 1, 200, 220)])
    current = frame(1_050_000_000, [
        detection("car", 1, 190, 210),
        detection("car", 1, 195, 215),
    ])

    results = associate(previous, current)
    assert all(item.previous is None for item in results)
    assert all(item.association_status == "ambiguous" for item in results)


def test_different_kind_or_excessive_displacement_is_not_associated():
    previous = frame(1_000_000_000, [detection("cone", 1, 200, 220)])
    current = frame(1_050_000_000, [
        detection("car", 1, 190, 210),
        detection("cone", 1, 160, 180),
    ])

    results = associate(previous, current)
    assert all(item.previous is None for item in results)
    assert all(item.association_status == "unmatched" for item in results)


@pytest.mark.parametrize(
    ("previous_left", "current_left"),
    [(200, 200), (190, 200), (110, 100), (105, 95)],
)
def test_stationary_receding_or_overlapping_objects_have_no_alignment_time(
    previous_left, current_left
):
    previous = frame(1_000_000_000, [detection("cone", 1, previous_left, previous_left + 20)])
    current = frame(1_050_000_000, [detection("cone", 1, current_left, current_left + 20)])

    (result,) = associate(previous, current)

    assert result.previous is not None
    assert result.seconds_until_front_alignment is None


@pytest.mark.parametrize(
    ("previous_time", "current_time", "now_ns"),
    [
        (1_000_000_000, 1_050_000_000, 1_100_000_000),
        (1_050_000_000, 1_050_000_000, 1_060_000_000),
        (1_060_000_000, 1_050_000_000, 1_070_000_000),
        (1_000_000_000, 1_050_000_000, 1_040_000_000),
    ],
)
def test_stale_reordered_or_future_frames_are_rejected(previous_time, current_time, now_ns):
    with pytest.raises(FrameUnavailableError):
        associate(frame(previous_time, []), frame(current_time, []), now_ns=now_ns)


def test_changed_frame_geometry_cannot_be_associated():
    with pytest.raises(FrameUnavailableError, match="geometry"):
        associate(frame(1_000_000_000, []), frame(1_050_000_000, [], width=800))


@pytest.mark.parametrize(
    ("front", "limit"),
    [(float("nan"), 30), (-1, 30), (100, 0), (100, float("inf"))],
)
def test_invalid_tracking_parameters_are_rejected(front, limit):
    with pytest.raises(ValueError):
        associate(
            frame(1_000_000_000, []),
            frame(1_050_000_000, []),
            front=front,
            limit=limit,
        )


@pytest.mark.parametrize(
    "item",
    [
        detection("", 1, 10, 20),
        detection("car", 0, 10, 20),
        detection("car", 1, 20, 10),
        detection("car", 1, 10, 1001),
        detection("car", 1, float("nan"), 20),
    ],
)
def test_invalid_detection_geometry_is_rejected(item):
    with pytest.raises(ValueError):
        associate(frame(1_000_000_000, []), frame(1_050_000_000, [item]))


def synthetic_track(offset=0):
    image = np.full((490, 1199, 3), 70, dtype=np.uint8)
    for x, y in ((200, 266), (700, 397), (400, 100)):
        x += offset
        cv2.fillConvexPoly(
            image,
            np.array([[x + 10, y], [x, y + 20], [x + 20, y + 20]], dtype=np.int32),
            (0, 130, 255),
        )
        cv2.line(image, (x + 5, y + 12), (x + 15, y + 12), (255, 255, 255), 2)
    cv2.rectangle(image, (500, 330), (520, 350), (0, 130, 255), -1)
    return image


@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_finds_possible_cones_in_calibrated_lanes_at_different_scales(scale):
    image = synthetic_track()
    if scale != 1:
        image = cv2.resize(image, None, fx=scale, fy=scale)
    edges = tuple(round(y * scale) for y in (257, 320, 386, 455))

    candidates = find_possible_cones(image, lane_edges=edges)

    assert [(candidate.kind, candidate.lane) for candidate in candidates] == [
        ("possible_cone", 1),
        ("possible_cone", 3),
    ]
    assert candidates[0].left_x == pytest.approx(200 * scale, abs=4)
    assert candidates[1].left_x == pytest.approx(700 * scale, abs=4)


def test_possible_cones_can_be_associated_between_synthetic_frames():
    edges = (257, 320, 386, 455)
    previous = frame(
        1_000_000_000, find_possible_cones(synthetic_track(), lane_edges=edges),
        width=1199, height=490,
    )
    current = frame(
        1_050_000_000, find_possible_cones(synthetic_track(offset=-10), lane_edges=edges),
        width=1199, height=490,
    )

    estimates = associate(previous, current)

    assert len(estimates) == 2
    assert all(item.horizontal_speed_px_s == pytest.approx(-200) for item in estimates)


def test_does_not_assign_a_cone_crossing_a_lane_boundary():
    image = np.full((490, 1199, 3), 70, dtype=np.uint8)
    cv2.fillConvexPoly(
        image,
        np.array([[210, 310], [200, 330], [220, 330]], dtype=np.int32),
        (0, 130, 255),
    )

    assert find_possible_cones(image, lane_edges=(257, 320, 386, 455)) == ()


def test_finds_sparse_cone_coloring_after_resampling():
    image = np.full((490, 1199, 3), 70, dtype=np.uint8)
    cv2.rectangle(image, (209, 266), (211, 282), (0, 130, 255), -1)
    cv2.rectangle(image, (201, 282), (219, 285), (0, 130, 255), -1)

    candidates = find_possible_cones(image, lane_edges=(257, 320, 386, 455))

    assert len(candidates) == 1
    assert candidates[0].lane == 1


@pytest.mark.parametrize("saturation", [75, 95])
def test_finds_desaturated_cone_without_treating_rectangular_patch_as_cone(saturation):
    image = np.full((490, 1199, 3), 70, dtype=np.uint8)
    color = tuple(
        int(value)
        for value in cv2.cvtColor(
            np.array([[[16, saturation, 220]]], dtype=np.uint8), cv2.COLOR_HSV2BGR
        )[0, 0]
    )
    cv2.fillConvexPoly(image, np.array([[210, 265], [200, 285], [220, 285]]), color)
    cv2.rectangle(image, (400, 265), (420, 285), color, -1)

    candidates = find_possible_cones(image, lane_edges=(257, 320, 386, 455))

    assert len(candidates) == 1
    assert candidates[0].left_x <= 210 <= candidates[0].right_x


@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_finds_filled_strip_segments_but_not_outlined_lane_hints(scale):
    image = np.full((490, 1199, 3), 70, dtype=np.uint8)
    green = (90, 160, 50)
    cv2.rectangle(image, (450, 280), (514, 290), green, -1)
    cv2.rectangle(image, (800, 412), (864, 422), green, -1)
    cv2.rectangle(image, (500, 346), (564, 356), green, 1)
    cv2.putText(image, "LANE 2", (500, 342), cv2.FONT_HERSHEY_SIMPLEX, 0.3, green, 1)
    cv2.rectangle(image, (450, 283), (454, 287), (255, 255, 255), -1)
    if scale != 1:
        image = cv2.resize(image, None, fx=scale, fy=scale)
    edges = tuple(round(y * scale) for y in (257, 320, 386, 455))

    strips = find_possible_surge_strips(image, lane_edges=edges)

    assert [(item.kind, item.lane) for item in strips] == [
        ("possible_surge_strip_segment", 1),
        ("possible_surge_strip_segment", 3),
    ]
    assert strips[0].left_x == pytest.approx(450 * scale, abs=4)
    assert strips[1].left_x == pytest.approx(800 * scale, abs=4)


def test_strip_crossing_lane_boundary_is_not_assigned():
    image = np.full((490, 1199, 3), 70, dtype=np.uint8)
    cv2.rectangle(image, (450, 315), (514, 325), (90, 160, 50), -1)

    assert find_possible_surge_strips(image, lane_edges=(257, 320, 386, 455)) == ()


@pytest.mark.parametrize(("font_scale", "thickness"), [(0.32, 2), (0.38, 1)])
def test_green_floating_text_is_not_a_strip(font_scale, thickness):
    image = np.full((490, 1199, 3), 70, dtype=np.uint8)
    cv2.putText(
        image, "+2% CHARGE", (300, 345), cv2.FONT_HERSHEY_SIMPLEX,
        font_scale, (90, 160, 50), thickness,
    )

    assert find_possible_surge_strips(image, lane_edges=(257, 320, 386, 455)) == ()


def test_occluded_strip_is_not_reported_as_a_complete_segment():
    image = np.full((490, 1199, 3), 70, dtype=np.uint8)
    cv2.rectangle(image, (450, 280), (514, 290), (90, 160, 50), -1)
    cv2.rectangle(image, (470, 280), (494, 290), (70, 70, 70), -1)

    assert find_possible_surge_strips(image, lane_edges=(257, 320, 386, 455)) == ()


def draw_striped_barrier(image, x, y):
    for dx, dy, end in [(0, 0, 15), (10, 4, 15), (20, 9, 10)]:
        cv2.fillConvexPoly(
            image,
            np.array([
                [x + dx, y + dy + 5], [x + dx + end - 4, y + dy],
                [x + dx + end, y + dy + 2], [x + dx + 4, y + dy + 7],
            ], dtype=np.int32),
            (50, 200, 230),
        )


@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_finds_possible_striped_barriers_at_different_scales(scale):
    image = np.full((490, 1199, 3), 70, dtype=np.uint8)
    draw_striped_barrier(image, 200, 270)
    draw_striped_barrier(image, 700, 402)
    cv2.rectangle(image, (400, 340), (430, 355), (50, 200, 230), -1)
    if scale != 1:
        image = cv2.resize(image, None, fx=scale, fy=scale)
    edges = tuple(round(y * scale) for y in (257, 320, 386, 455))

    candidates = find_possible_barriers(image, lane_edges=edges)

    assert [(item.kind, item.lane) for item in candidates] == [
        ("possible_barrier", 1),
        ("possible_barrier", 3),
    ]
    assert candidates[0].left_x == pytest.approx(200 * scale, abs=4)
    assert candidates[1].left_x == pytest.approx(700 * scale, abs=4)


def test_barrier_crossing_a_lane_boundary_is_not_assigned():
    image = np.full((490, 1199, 3), 70, dtype=np.uint8)
    draw_striped_barrier(image, 200, 313)

    assert find_possible_barriers(image, lane_edges=(257, 320, 386, 455)) == ()


def test_possible_barriers_can_be_associated_between_synthetic_frames():
    def barrier_image(x):
        image = np.full((490, 1199, 3), 70, dtype=np.uint8)
        draw_striped_barrier(image, x, 270)
        return image

    edges = (257, 320, 386, 455)
    previous = frame(
        1_000_000_000, find_possible_barriers(barrier_image(200), lane_edges=edges),
        width=1199, height=490,
    )
    current = frame(
        1_050_000_000, find_possible_barriers(barrier_image(190), lane_edges=edges),
        width=1199, height=490,
    )

    (estimate,) = associate(previous, current)

    assert estimate.horizontal_speed_px_s == pytest.approx(-200)


def test_strip_segments_can_be_associated_between_synthetic_frames():
    def strip_image(x):
        image = np.full((490, 1199, 3), 70, dtype=np.uint8)
        cv2.rectangle(image, (x, 280), (x + 64, 290), (90, 160, 50), -1)
        return image

    edges = (257, 320, 386, 455)
    previous = frame(
        1_000_000_000, find_possible_surge_strips(strip_image(450), lane_edges=edges),
        width=1199, height=490,
    )
    current = frame(
        1_050_000_000, find_possible_surge_strips(strip_image(440), lane_edges=edges),
        width=1199, height=490,
    )

    (estimate,) = associate(previous, current)

    assert estimate.horizontal_speed_px_s == pytest.approx(-200)


@pytest.mark.parametrize(
    ("image", "edges"),
    [
        (np.zeros((20, 20), dtype=np.uint8), (0, 5, 10, 20)),
        (np.zeros((20, 20, 3), dtype=np.float32), (0, 5, 10, 20)),
        (np.zeros((20, 20, 3), dtype=np.uint8), (0, 10, 5, 20)),
        (np.zeros((20, 20, 3), dtype=np.uint8), (0, 5, 10, 21)),
    ],
)
def test_rejects_invalid_images_and_lane_calibration(image, edges):
    with pytest.raises(ValueError):
        find_possible_cones(image, lane_edges=edges)
    with pytest.raises(ValueError):
        find_possible_surge_strips(image, lane_edges=edges)
    with pytest.raises(ValueError):
        find_possible_barriers(image, lane_edges=edges)
    with pytest.raises(ValueError):
        find_possible_tyres(image, lane_edges=edges)
