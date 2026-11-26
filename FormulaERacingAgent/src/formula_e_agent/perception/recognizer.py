from __future__ import annotations

import math

import cv2
import numpy as np
from numpy.typing import NDArray

from formula_e_agent.perception.game_state import TrackDetection


_REFERENCE_WIDTH = 1199
_REFERENCE_HEIGHT = 490


def _track_hsv(
    image: NDArray[np.uint8],
    lane_edges: tuple[int, int, int, int],
) -> tuple[NDArray[np.uint8], tuple[float, ...]]:
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or image.shape[0] == 0
        or image.shape[1] == 0
    ):
        raise ValueError("Track image must be a non-empty BGR uint8 image.")
    height = image.shape[0]
    if (
        len(lane_edges) != 4
        or any(type(edge) is not int for edge in lane_edges)
        or not 0 <= lane_edges[0] < lane_edges[1] < lane_edges[2] < lane_edges[3] <= height
    ):
        raise ValueError("Four ordered lane boundaries must be within the track image.")

    normalized = cv2.resize(image, (_REFERENCE_WIDTH, _REFERENCE_HEIGHT))
    hsv = cv2.cvtColor(normalized, cv2.COLOR_BGR2HSV)
    return hsv, tuple(edge * _REFERENCE_HEIGHT / height for edge in lane_edges)


def _lane_for_bounds(y: int, height: int, edges: tuple[float, ...]) -> int | None:
    return next(
        (
            index + 1
            for index in range(3)
            if edges[index] <= y and y + height <= edges[index + 1]
        ),
        None,
    )


def find_possible_cones(
    image: NDArray[np.uint8],
    *,
    lane_edges: tuple[int, int, int, int],
) -> tuple[TrackDetection, ...]:
    """Find possible cones in a BGR track crop with caller-calibrated lane boundaries.

    An empty result does not establish that the track is clear.
    """
    hsv, normalized_edges = _track_hsv(image, lane_edges)
    width = image.shape[1]
    mask = cv2.inRange(hsv, (4, 120, 110), (25, 255, 255))
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))
    )
    mask[:math.floor(normalized_edges[0]), :] = 0
    mask[math.ceil(normalized_edges[3]):, :] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[TrackDetection] = []
    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if (
            not 12 <= box_width <= 32
            or not 14 <= box_height <= 28
            or area < 50
            or area < 0.22 * box_width * box_height
        ):
            continue
        lane = _lane_for_bounds(y, box_height, normalized_edges)
        if lane is None:
            continue
        silhouette = mask[y:y + box_height, x:x + box_width]
        third = box_height // 3
        upper_width = max(np.count_nonzero(row) for row in silhouette[:third])
        lower_width = max(np.count_nonzero(row) for row in silhouette[-third:])
        if lower_width - upper_width < 3:
            continue
        candidates.append(
            TrackDetection(
                kind="possible_cone",
                lane=lane,
                left_x=math.floor(x * width / _REFERENCE_WIDTH),
                right_x=math.ceil((x + box_width) * width / _REFERENCE_WIDTH),
            )
        )
    return tuple(sorted(candidates, key=lambda item: (item.left_x, item.lane)))


def find_possible_surge_strips(
    image: NDArray[np.uint8],
    *,
    lane_edges: tuple[int, int, int, int],
) -> tuple[TrackDetection, ...]:
    """Find visible portions of possible strips, not full extents or safe lanes."""
    hsv, normalized_edges = _track_hsv(image, lane_edges)
    width = image.shape[1]
    raw_mask = cv2.inRange(hsv, (40, 130, 100), (85, 255, 255))
    mask = cv2.morphologyEx(
        raw_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
    )
    mask[:math.floor(normalized_edges[0]), :] = 0
    mask[math.ceil(normalized_edges[3]):, :] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[TrackDetection] = []
    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        if (
            not 40 <= box_width <= 110
            or not 5 <= box_height <= 18
            or box_width < 2.5 * box_height
            or cv2.countNonZero(raw_mask[y:y + box_height, x:x + box_width])
            < 0.75 * box_width * box_height
        ):
            continue
        lane = _lane_for_bounds(y, box_height, normalized_edges)
        if lane is None:
            continue
        candidates.append(
            TrackDetection(
                kind="possible_surge_strip_segment",
                lane=lane,
                left_x=math.floor(x * width / _REFERENCE_WIDTH),
                right_x=math.ceil((x + box_width) * width / _REFERENCE_WIDTH),
            )
        )
    return tuple(sorted(candidates, key=lambda item: (item.left_x, item.lane)))


def find_possible_barriers(
    image: NDArray[np.uint8],
    *,
    lane_edges: tuple[int, int, int, int],
) -> tuple[TrackDetection, ...]:
    """Find possible striped barriers without establishing lane safety."""
    hsv, normalized_edges = _track_hsv(image, lane_edges)
    width = image.shape[1]
    raw_mask = cv2.inRange(hsv, (20, 65, 95), (40, 255, 255))
    mask = cv2.morphologyEx(
        raw_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    )
    mask[:math.floor(normalized_edges[0]), :] = 0
    mask[math.ceil(normalized_edges[3]):, :] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[TrackDetection] = []
    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        if (
            not 25 <= box_width <= 35
            or not 11 <= box_height <= 21
            or cv2.contourArea(contour) < 100
        ):
            continue
        lane = _lane_for_bounds(y, box_height, normalized_edges)
        if lane is None:
            continue
        count, _, stats, centers = cv2.connectedComponentsWithStats(
            raw_mask[y:y + box_height, x:x + box_width]
        )
        stripes = sorted(
            (float(centers[index, 0]), float(centers[index, 1]))
            for index in range(1, count)
            if stats[index, cv2.CC_STAT_AREA] >= 6
        )
        if not any(
            right_x - left_x >= 4 and right_y - left_y >= 2
            for index, (left_x, left_y) in enumerate(stripes)
            for right_x, right_y in stripes[index + 1:]
        ):
            continue
        candidates.append(
            TrackDetection(
                kind="possible_barrier",
                lane=lane,
                left_x=math.floor(x * width / _REFERENCE_WIDTH),
                right_x=math.ceil((x + box_width) * width / _REFERENCE_WIDTH),
            )
        )
    return tuple(sorted(candidates, key=lambda item: (item.left_x, item.lane)))


def find_possible_tyres(
    image: NDArray[np.uint8],
    *,
    lane_edges: tuple[int, int, int, int],
) -> tuple[TrackDetection, ...]:
    """Find possible tyre stacks, not a complete or safety-validated detection."""
    hsv, normalized_edges = _track_hsv(image, lane_edges)
    width = image.shape[1]
    mask = cv2.inRange(hsv, (0, 0, 0), (180, 160, 65))
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[TrackDetection] = []
    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        if (
            not 19 <= box_width <= 30
            or not 15 <= box_height <= 24
            or not 110 <= cv2.contourArea(contour) <= 500
        ):
            continue
        lane = _lane_for_bounds(y, box_height, normalized_edges)
        if lane is None:
            continue
        highlights = cv2.inRange(
            hsv[y:y + box_height, x:x + box_width], (0, 0, 90), (180, 180, 255)
        )
        silhouette = np.zeros((box_height, box_width), dtype=np.uint8)
        cv2.drawContours(silhouette, [contour], -1, 255, cv2.FILLED, offset=(-x, -y))
        if cv2.countNonZero(cv2.bitwise_and(highlights, silhouette)) < 6:
            continue
        candidates.append(
            TrackDetection(
                kind="possible_tyre_stack",
                lane=lane,
                left_x=math.floor(x * width / _REFERENCE_WIDTH),
                right_x=math.ceil((x + box_width) * width / _REFERENCE_WIDTH),
            )
        )
    return tuple(sorted(candidates, key=lambda item: (item.left_x, item.lane)))
