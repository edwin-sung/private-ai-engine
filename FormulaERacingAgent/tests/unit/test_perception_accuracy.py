import pytest

from formula_e_agent.perception.validation import (
    AnnotatedMoment,
    MomentObservation,
    evaluate_moment_accuracy,
)


def moment(identifier, *, observed_lane=2, observed_obstacles=(1, 3), observed_indicators=("DRAFTING",)):
    return AnnotatedMoment(
        moment_id=identifier,
        expected_player_lane=2,
        expected_obstacle_lanes=(1, 3),
        expected_indicators=("DRAFTING",),
        observed=MomentObservation(observed_lane, observed_obstacles, observed_indicators),
    )


def test_scores_complete_moments_not_individual_components():
    report = evaluate_moment_accuracy([
        moment("correct"),
        moment("wrong-obstacle", observed_obstacles=(1,)),
        moment("missing-indicators", observed_indicators=None),
        moment("wrong-and-unknown", observed_lane=1, observed_indicators=None),
    ])
    assert report.sample_size == 4
    assert report.correct_moments == 1
    assert report.incorrect_moments == 1
    assert report.unknown_moments == 2
    assert report.accuracy == 0.25
    assert report.sample_meets_95_percent is False


def test_exact_sc003_sample_threshold_counts_unknown_in_denominator():
    nineteen = [moment(str(index)) for index in range(19)]
    assert evaluate_moment_accuracy(nineteen + [moment("unknown", observed_lane=None)]).sample_meets_95_percent
    assert not evaluate_moment_accuracy(nineteen + [
        moment("unknown", observed_lane=None), moment("wrong", observed_lane=1)
    ]).sample_meets_95_percent


def test_empty_known_lanes_and_indicators_are_distinct_from_unknown():
    item = AnnotatedMoment(
        moment_id="clear",
        expected_player_lane=1,
        expected_obstacle_lanes=(),
        expected_indicators=(),
        observed=MomentObservation(1, (), ()),
    )
    assert evaluate_moment_accuracy([item]).correct_moments == 1


def test_reports_lane_and_indicator_misses_and_false_positives_separately():
    report = evaluate_moment_accuracy([
        moment("wrong", observed_obstacles=(1, 2), observed_indicators=("SURGE",)),
        moment("unknown", observed_obstacles=None, observed_indicators=None),
        moment("different-order", observed_obstacles=(3, 1)),
    ])
    assert report.obstacle_lane_known_moments == 2
    assert report.obstacle_lane_misses == 1
    assert report.obstacle_lane_false_positives == 1
    assert report.indicator_known_moments == 2
    assert report.indicator_misses == 1
    assert report.indicator_false_positives == 1
    assert report.incorrect_ids == ("wrong",)
    assert report.unknown_ids == ("unknown",)


@pytest.mark.parametrize("item", [
    AnnotatedMoment("", 1, (), (), MomentObservation(1, (), ())),
    AnnotatedMoment("bad", True, (), (), MomentObservation(1, (), ())),
    AnnotatedMoment("bad", 1, (1, 1), (), MomentObservation(1, (), ())),
    AnnotatedMoment("bad", 1, (4,), (), MomentObservation(1, (), ())),
    AnnotatedMoment("bad", 1, (), ("",), MomentObservation(1, (), ())),
    AnnotatedMoment("bad", 1, (), (), MomentObservation(1, (), ("DRAFTING", "DRAFTING"))),
    AnnotatedMoment("bad", 1, (), (), MomentObservation(0, (), ())),
])
def test_invalid_annotations_and_observations_are_rejected(item):
    with pytest.raises(ValueError):
        evaluate_moment_accuracy([item])


def test_empty_or_duplicate_samples_are_rejected():
    with pytest.raises(ValueError):
        evaluate_moment_accuracy([])
    with pytest.raises(ValueError):
        evaluate_moment_accuracy([moment("same"), moment("same")])
