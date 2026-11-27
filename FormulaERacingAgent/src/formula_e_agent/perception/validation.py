from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Literal, TypeGuard

import cv2
import numpy as np

from formula_e_agent.perception.game_state import TrackDetection
from formula_e_agent.perception.recognizer import (
    PlayerAppearanceMatches,
    find_possible_barriers,
    find_possible_cones,
    find_possible_player_appearances,
    find_possible_player_lane,
    find_possible_surge_strips,
    find_possible_tyres,
)


@dataclass(frozen=True)
class MomentObservation:
    player_lane: int | None
    obstacle_lanes: tuple[int, ...] | None
    indicators: tuple[str, ...] | None


@dataclass(frozen=True)
class AnnotatedMoment:
    moment_id: str
    expected_player_lane: int
    expected_obstacle_lanes: tuple[int, ...]
    expected_indicators: tuple[str, ...]
    observed: MomentObservation


@dataclass(frozen=True)
class MomentAccuracy:
    sample_size: int
    correct_moments: int
    incorrect_moments: int
    unknown_moments: int
    accuracy: float
    sample_meets_95_percent: bool
    incorrect_ids: tuple[str, ...]
    unknown_ids: tuple[str, ...]
    obstacle_lane_known_moments: int
    obstacle_lane_misses: int
    obstacle_lane_false_positives: int
    indicator_known_moments: int
    indicator_misses: int
    indicator_false_positives: int


@dataclass(frozen=True)
class DetectionComparison:
    matches: tuple[tuple[int, int], ...]
    missed_annotations: tuple[int, ...]
    false_positive_detections: tuple[int, ...]
    ambiguous_annotations: tuple[int, ...]
    ambiguous_detections: tuple[int, ...]


@dataclass(frozen=True)
class MeasuredFrame:
    id: str
    annotations: tuple[TrackDetection, ...]
    detections: tuple[TrackDetection, ...]
    comparison: DetectionComparison


@dataclass(frozen=True)
class PlayerLaneEvaluation:
    lane_edges: tuple[int, int, int, int]
    expected_lane: int | None
    candidate_lane: int | None
    status: Literal["correct", "incorrect", "unknown", "not_applicable"]


@dataclass(frozen=True)
class MeasuredPlayerFrame:
    id: str
    player: tuple[int, int, int, int] | None
    appearance: PlayerAppearanceMatches
    status: Literal["matched", "missed", "ambiguous", "absent", "unknown_truncated"]
    overlapping_candidates: tuple[int, ...]
    false_positive_candidates: tuple[int, ...]
    lane_evaluation: PlayerLaneEvaluation | None


def _read_sample_image(base_path: Path, image_name: str, label: str) -> np.ndarray:
    encoded = (base_path / image_name).read_bytes()
    try:
        image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise ValueError(f"Cannot decode image for {label}.") from error
    if image is None:
        raise ValueError(f"Cannot decode image for {label}.")
    return image


def _valid_interval(item: TrackDetection, width: int) -> bool:
    return (
        isinstance(item, TrackDetection)
        and isinstance(item.kind, str)
        and bool(item.kind.strip())
        and _lane(item.lane)
        and all(
            not isinstance(value, bool) and isinstance(value, (int, float))
            and 0 <= value <= width
            and (not isinstance(value, float) or math.isfinite(value))
            for value in (item.left_x, item.right_x)
        )
        and item.left_x < item.right_x
    )


def compare_detections(
    annotations: Sequence[TrackDetection],
    detections: Sequence[TrackDetection],
    *,
    width: int,
    minimum_overlap: float,
) -> DetectionComparison:
    """Compare same-kind, same-lane horizontal intervals by caller-selected IoU."""
    if type(width) is not int or width <= 0:
        raise ValueError("Image width must be a positive integer.")
    if (
        isinstance(minimum_overlap, bool)
        or not isinstance(minimum_overlap, (int, float))
        or not 0 < minimum_overlap <= 1
        or (isinstance(minimum_overlap, float) and not math.isfinite(minimum_overlap))
    ):
        raise ValueError("Minimum overlap must be greater than zero and at most one.")
    if any(not _valid_interval(item, width) for item in (*annotations, *detections)):
        raise ValueError("Detection intervals must have valid kind, lane and image coordinates.")
    annotation_edges: list[list[int]] = [[] for _ in annotations]
    detection_edges: list[list[int]] = [[] for _ in detections]
    for ai, annotation in enumerate(annotations):
        for di, detection in enumerate(detections):
            if annotation.kind != detection.kind or annotation.lane != detection.lane:
                continue
            intersection = max(0, min(annotation.right_x, detection.right_x) - max(annotation.left_x, detection.left_x))
            union = max(annotation.right_x, detection.right_x) - min(annotation.left_x, detection.left_x)
            if intersection / union >= minimum_overlap:
                annotation_edges[ai].append(di)
                detection_edges[di].append(ai)
    matches = tuple(
        (ai, edges[0]) for ai, edges in enumerate(annotation_edges)
        if len(edges) == 1 and len(detection_edges[edges[0]]) == 1
    )
    matched_annotations = {ai for ai, _ in matches}
    matched_detections = {di for _, di in matches}
    return DetectionComparison(
        matches=matches,
        missed_annotations=tuple(ai for ai, edges in enumerate(annotation_edges) if not edges),
        false_positive_detections=tuple(di for di, edges in enumerate(detection_edges) if not edges),
        ambiguous_annotations=tuple(
            ai for ai, edges in enumerate(annotation_edges) if edges and ai not in matched_annotations
        ),
        ambiguous_detections=tuple(
            di for di, edges in enumerate(detection_edges) if edges and di not in matched_detections
        ),
    )


def measure_detector(data: object, *, base_path: Path, minimum_overlap: float) -> tuple[MeasuredFrame, ...]:
    """Run one experimental detector on explicitly annotated local track crops."""
    detectors = {
        "possible_cone": find_possible_cones,
        "possible_barrier": find_possible_barriers,
        "possible_surge_strip_segment": find_possible_surge_strips,
        "possible_tyre_stack": find_possible_tyres,
    }
    if not isinstance(data, dict) or set(data) != {"kind", "frames"}:
        raise ValueError("A detector sample requires kind and frames.")
    kind, frames = data["kind"], data["frames"]
    if not isinstance(kind, str) or kind not in detectors:
        raise ValueError("The detector kind is not supported.")
    if not isinstance(frames, list) or not frames:
        raise ValueError("A nonempty array of frames is required.")
    results: list[MeasuredFrame] = []
    seen: set[str] = set()
    for frame in frames:
        if not isinstance(frame, dict) or set(frame) != {"id", "image", "lane_edges", "annotations"}:
            raise ValueError("Each frame requires id, image, lane_edges and annotations.")
        frame_id, image_name, edges, annotations = (
            frame["id"], frame["image"], frame["lane_edges"], frame["annotations"]
        )
        if (
            not isinstance(frame_id, str) or not frame_id or frame_id != frame_id.strip()
            or frame_id in seen
            or not isinstance(image_name, str) or not image_name or image_name != image_name.strip()
            or not isinstance(edges, list) or len(edges) != 4 or any(type(edge) is not int for edge in edges)
            or not isinstance(annotations, list)
        ):
            raise ValueError("Frame identifier, image, lane edges or annotations are invalid.")
        seen.add(frame_id)
        image = _read_sample_image(base_path, image_name, f"frame {frame_id}")
        expected: list[TrackDetection] = []
        for annotation in annotations:
            if not isinstance(annotation, dict) or set(annotation) != {"lane", "left_x", "right_x"}:
                raise ValueError("Each annotation requires lane, left_x and right_x.")
            expected.append(TrackDetection(
                kind=kind, lane=annotation["lane"],
                left_x=annotation["left_x"], right_x=annotation["right_x"],
            ))
        candidates = detectors[kind](image, lane_edges=(edges[0], edges[1], edges[2], edges[3]))
        comparison = compare_detections(
            expected, candidates, width=image.shape[1], minimum_overlap=minimum_overlap
        )
        results.append(MeasuredFrame(frame_id, tuple(expected), candidates, comparison))
    return tuple(results)


def measure_player_appearance(
    data: object, *, base_path: Path, threshold: float, minimum_overlap: float
) -> tuple[MeasuredPlayerFrame, ...]:
    """Compare appearance candidates with supplied player boxes, not identity or lane safety."""
    if (
        isinstance(minimum_overlap, bool)
        or not isinstance(minimum_overlap, (int, float))
        or not math.isfinite(minimum_overlap)
        or not 0 < minimum_overlap <= 1
    ):
        raise ValueError("Minimum overlap must be greater than zero and at most one.")
    if not isinstance(data, dict) or set(data) != {"template", "frames"}:
        raise ValueError("A player sample requires template and frames.")
    template_name, frames = data["template"], data["frames"]
    if not isinstance(template_name, str) or not template_name or template_name != template_name.strip():
        raise ValueError("A valid template image path is required.")
    if not isinstance(frames, list) or not frames:
        raise ValueError("A nonempty array of frames is required.")
    template = _read_sample_image(base_path, template_name, "template")
    results: list[MeasuredPlayerFrame] = []
    seen: set[str] = set()
    for frame in frames:
        if not isinstance(frame, dict) or set(frame) not in (
            {"id", "image", "player"},
            {"id", "image", "player", "lane_edges", "expected_lane"},
        ):
            raise ValueError("Each frame requires id, image and player, with optional lane edges and expected lane.")
        frame_id, image_name, player = frame["id"], frame["image"], frame["player"]
        if (
            not isinstance(frame_id, str) or not frame_id or frame_id != frame_id.strip()
            or frame_id in seen
            or not isinstance(image_name, str) or not image_name or image_name != image_name.strip()
        ):
            raise ValueError("Frame identifier or image path is invalid.")
        seen.add(frame_id)
        image = _read_sample_image(base_path, image_name, f"frame {frame_id}")
        box: tuple[int, int, int, int] | None = None
        if player is not None:
            if (
                not isinstance(player, list) or len(player) != 4
                or any(type(value) is not int for value in player)
                or not 0 <= player[0] < player[2] <= image.shape[1]
                or not 0 <= player[1] < player[3] <= image.shape[0]
            ):
                raise ValueError("Player annotation must be a valid image bounding box or null.")
            box = (player[0], player[1], player[2], player[3])
        lane_edges: tuple[int, int, int, int] | None = None
        expected_lane: int | None = None
        candidate_lane: int | None = None
        if "lane_edges" in frame:
            edges, expected = frame["lane_edges"], frame["expected_lane"]
            if (
                not isinstance(edges, list) or len(edges) != 4
                or any(type(edge) is not int for edge in edges)
                or (box is None and expected is not None)
                or (box is not None and not _lane(expected))
            ):
                raise ValueError("Lane edges and expected lane are invalid for the player annotation.")
            lane_edges = (edges[0], edges[1], edges[2], edges[3])
            expected_lane = expected
            lane_candidate = find_possible_player_lane(image, template, threshold=threshold, lane_edges=lane_edges)
            appearance = lane_candidate.appearance
            candidate_lane = lane_candidate.candidate_lane
        else:
            appearance = find_possible_player_appearances(image, template, threshold=threshold)
        overlapping: list[int] = []
        false_positives: list[int] = []
        for index, match in enumerate(appearance.matches):
            overlap = 0.0
            if box is not None:
                left, top, right, bottom = box
                intersection = (
                    max(0, min(right, match.right_x) - max(left, match.left_x))
                    * max(0, min(bottom, match.bottom_y) - max(top, match.top_y))
                )
                union = ((right - left) * (bottom - top)
                         + (match.right_x - match.left_x) * (match.bottom_y - match.top_y)
                         - intersection)
                overlap = intersection / union
            if overlap >= minimum_overlap:
                overlapping.append(index)
            else:
                false_positives.append(index)
        status: Literal["matched", "missed", "ambiguous", "absent", "unknown_truncated"]
        if box is None:
            status = "absent"
        elif appearance.truncated:
            status = "unknown_truncated"
        elif len(overlapping) == 1:
            status = "matched"
        elif not overlapping:
            status = "missed"
        else:
            status = "ambiguous"
        lane_evaluation = None
        if lane_edges is not None:
            lane_status: Literal["correct", "incorrect", "unknown", "not_applicable"]
            if box is None:
                lane_status = "not_applicable"
            elif candidate_lane is None:
                lane_status = "unknown"
            elif status == "matched" and candidate_lane == expected_lane:
                lane_status = "correct"
            else:
                lane_status = "incorrect"
            lane_evaluation = PlayerLaneEvaluation(lane_edges, expected_lane, candidate_lane, lane_status)
        results.append(MeasuredPlayerFrame(
            frame_id, box, appearance, status, tuple(overlapping), tuple(false_positives), lane_evaluation
        ))
    return tuple(results)


def _lane(value: object) -> TypeGuard[int]:
    return type(value) is int and value in (1, 2, 3)


def _lane_set(value: object) -> TypeGuard[tuple[int, ...]]:
    return (
        isinstance(value, tuple)
        and all(_lane(lane) for lane in value)
        and len(set(value)) == len(value)
    )


def _indicator_set(value: object) -> TypeGuard[tuple[str, ...]]:
    return (
        isinstance(value, tuple)
        and all(isinstance(item, str) and item and item == item.strip() for item in value)
        and len(set(value)) == len(value)
    )


def parse_annotated_moments(data: object) -> tuple[AnnotatedMoment, ...]:
    """Parse the offline JSON format; all expected values must be known."""
    if not isinstance(data, list):
        raise ValueError("The sample must be a JSON array.")
    moments: list[AnnotatedMoment] = []
    fields = {"player_lane", "obstacle_lanes", "indicators"}
    for entry in data:
        if not isinstance(entry, dict) or set(entry) != {"id", "expected", "observed"}:
            raise ValueError("Each moment requires id, expected and observed fields.")
        if not isinstance(entry["id"], str):
            raise ValueError("Moment IDs must be strings.")
        expected, observed = entry["expected"], entry["observed"]
        if (
            not isinstance(expected, dict) or set(expected) != fields
            or not isinstance(observed, dict) or set(observed) != fields
        ):
            raise ValueError("Expected and observed states require player_lane, obstacle_lanes and indicators.")

        def lanes(value: object, *, optional: bool) -> tuple[int, ...] | None:
            if value is None and optional:
                return None
            if not isinstance(value, list):
                raise ValueError("Obstacle lanes must be an array or, for observations, null.")
            result = tuple(value)
            if not _lane_set(result):
                raise ValueError("Obstacle lanes must be unique lane numbers from 1 to 3.")
            return result

        def indicators(value: object, *, optional: bool) -> tuple[str, ...] | None:
            if value is None and optional:
                return None
            if not isinstance(value, list):
                raise ValueError("Indicators must be an array or, for observations, null.")
            result = tuple(value)
            if not _indicator_set(result):
                raise ValueError("Indicators must be unique, nonempty, trimmed strings.")
            return result

        expected_lane = expected["player_lane"]
        observed_lane = observed["player_lane"]
        expected_obstacles = lanes(expected["obstacle_lanes"], optional=False)
        expected_indicators = indicators(expected["indicators"], optional=False)
        if not _lane(expected_lane) or (observed_lane is not None and not _lane(observed_lane)):
            raise ValueError("Player lanes must be 1, 2 or 3, or null for unknown observations.")
        if expected_obstacles is None or expected_indicators is None:
            raise ValueError("Expected obstacle lanes and indicators cannot be unknown.")
        moments.append(AnnotatedMoment(
            moment_id=entry["id"],
            expected_player_lane=expected_lane,
            expected_obstacle_lanes=expected_obstacles,
            expected_indicators=expected_indicators,
            observed=MomentObservation(
                player_lane=observed_lane,
                obstacle_lanes=lanes(observed["obstacle_lanes"], optional=True),
                indicators=indicators(observed["indicators"], optional=True),
            ),
        ))
    return tuple(moments)


def evaluate_moment_accuracy(moments: Sequence[AnnotatedMoment]) -> MomentAccuracy:
    """Score supplied annotations and observations; this does not validate their provenance."""
    if not isinstance(moments, Sequence) or isinstance(moments, (str, bytes)) or not moments:
        raise ValueError("A nonempty sequence of annotated moments is required.")
    seen: set[str] = set()
    correct = 0
    incorrect: list[str] = []
    unknown: list[str] = []
    obstacle_known = obstacle_misses = obstacle_false_positives = 0
    indicator_known = indicator_misses = indicator_false_positives = 0
    for item in moments:
        if (
            not isinstance(item, AnnotatedMoment)
            or not isinstance(item.moment_id, str)
            or not item.moment_id
            or item.moment_id != item.moment_id.strip()
            or item.moment_id in seen
            or not _lane(item.expected_player_lane)
            or not _lane_set(item.expected_obstacle_lanes)
            or not _indicator_set(item.expected_indicators)
            or not isinstance(item.observed, MomentObservation)
        ):
            raise ValueError("A moment annotation is invalid or duplicated.")
        observed = item.observed
        if (
            (observed.player_lane is not None and not _lane(observed.player_lane))
            or (observed.obstacle_lanes is not None and not _lane_set(observed.obstacle_lanes))
            or (observed.indicators is not None and not _indicator_set(observed.indicators))
        ):
            raise ValueError("A moment observation is invalid.")
        seen.add(item.moment_id)
        if observed.obstacle_lanes is not None:
            obstacle_known += 1
            obstacle_misses += len(set(item.expected_obstacle_lanes) - set(observed.obstacle_lanes))
            obstacle_false_positives += len(set(observed.obstacle_lanes) - set(item.expected_obstacle_lanes))
        if observed.indicators is not None:
            indicator_known += 1
            indicator_misses += len(set(item.expected_indicators) - set(observed.indicators))
            indicator_false_positives += len(set(observed.indicators) - set(item.expected_indicators))
        if observed.player_lane is None or observed.obstacle_lanes is None or observed.indicators is None:
            unknown.append(item.moment_id)
        elif (
            observed.player_lane == item.expected_player_lane
            and set(observed.obstacle_lanes) == set(item.expected_obstacle_lanes)
            and set(observed.indicators) == set(item.expected_indicators)
        ):
            correct += 1
        else:
            incorrect.append(item.moment_id)
    total = len(moments)
    return MomentAccuracy(
        sample_size=total,
        correct_moments=correct,
        incorrect_moments=len(incorrect),
        unknown_moments=len(unknown),
        accuracy=correct / total,
        sample_meets_95_percent=correct * 20 >= total * 19,
        incorrect_ids=tuple(incorrect),
        unknown_ids=tuple(unknown),
        obstacle_lane_known_moments=obstacle_known,
        obstacle_lane_misses=obstacle_misses,
        obstacle_lane_false_positives=obstacle_false_positives,
        indicator_known_moments=indicator_known,
        indicator_misses=indicator_misses,
        indicator_false_positives=indicator_false_positives,
    )
