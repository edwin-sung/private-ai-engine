import pytest

from formula_e_agent.perception.game_state import TrackDetection
from formula_e_agent.perception.validation import compare_detections


def detection(lane, left, right, kind="possible_cone"):
    return TrackDetection(kind, lane, left, right)


def test_reports_unique_matches_misses_and_false_positives():
    result = compare_detections(
        [detection(1, 10, 30), detection(2, 50, 70)],
        [detection(1, 12, 32), detection(3, 50, 70)],
        width=100, minimum_overlap=0.5,
    )
    assert result.matches == ((0, 0),)
    assert result.missed_annotations == (1,)
    assert result.false_positive_detections == (1,)
    assert result.ambiguous_annotations == ()
    assert result.ambiguous_detections == ()


def test_does_not_guess_matching_when_candidates_are_ambiguous():
    result = compare_detections(
        [detection(1, 10, 30)],
        [detection(1, 10, 30), detection(1, 12, 32)],
        width=100, minimum_overlap=0.5,
    )
    assert result.matches == ()
    assert result.missed_annotations == ()
    assert result.false_positive_detections == ()
    assert result.ambiguous_annotations == (0,)
    assert result.ambiguous_detections == (0, 1)


def test_different_kinds_cannot_match():
    result = compare_detections(
        [detection(1, 10, 30)],
        [detection(1, 10, 30, kind="possible_barrier")],
        width=100, minimum_overlap=1,
    )
    assert result.missed_annotations == (0,)
    assert result.false_positive_detections == (0,)


@pytest.mark.parametrize("threshold", [0, -0.1, 1.01, float("nan"), True, 10**400])
def test_rejects_invalid_overlap_thresholds(threshold):
    with pytest.raises(ValueError):
        compare_detections([], [], width=100, minimum_overlap=threshold)


@pytest.mark.parametrize("item", [
    detection(0, 10, 20),
    detection(1, 10, 101),
    detection(1, 10, 10),
    detection(1, float("nan"), 20),
    detection(1, True, 20),
    detection(1, 10**400, 10**400 + 1),
])
def test_rejects_invalid_detection_geometry(item):
    with pytest.raises(ValueError):
        compare_detections([item], [], width=100, minimum_overlap=0.5)
