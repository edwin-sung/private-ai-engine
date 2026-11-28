from dataclasses import replace

import pytest

from formula_e_agent.experiments.setup_recommender import compare_setups
from formula_e_agent.persistence.repository import CarConfiguration, SetupEvaluation, SetupMeasurement


LEVELS = {"Pace": 4, "Range": 4, "Regen": 3, "Slipstream": 2, "Resilience": 1}


def configuration(config, levels=LEVELS):
    return CarConfiguration(
        config, "2026-11-26T00:00:00+00:00",
        {"development_levels": levels}, {}, "experiment",
    )


def evaluation():
    return SetupEvaluation(
        "evaluation-1", "2026-11-26T00:00:00+00:00", "original",
        "running", 27, 0, False,
    )


def compare(measurements):
    configurations = tuple(
        configuration(config_id) for config_id in sorted({item.configuration_id for item in measurements})
    )
    return compare_setups(
        measurements, evaluation=evaluation(), original_configuration=configuration("original"),
        configurations=configurations,
    )


def measurements(config, acceleration, speed, charge, *, evaluation="evaluation-1", preview=False):
    return tuple(
        SetupMeasurement(
            measurement_id=f"{config}-{label}",
            evaluation_id=evaluation,
            configuration_id=config,
            observed_at="2026-11-26T00:00:00+00:00",
            test_name=label,
            value=value,
            unit=unit,
            category=category,
            setup_role="candidate",
            development_preview=preview,
        )
        for label, value, unit, category in (
            ("0-180 km/h", acceleration, "s", "acceleration"),
            ("Steady top speed", speed, "km/h", "cruise"),
            ("Clear-air charge use", charge, "J/m", "cruise"),
        )
    )


def test_pareto_comparison_exposes_tradeoffs_without_inventing_a_winner():
    economy = measurements("economy", 4.5, 350, 900)
    faster = measurements("fast", 4.0, 360, 1000)
    worse = measurements("worse", 5.0, 340, 1100)

    comparison = compare((*economy, *faster, *worse))

    assert [candidate.configuration_id for candidate in comparison.frontier] == ["economy", "fast"]
    assert [candidate.configuration_id for candidate in comparison.dominated] == ["worse"]
    assert comparison.excluded == ()
    assert comparison.frontier[0].charge_j_per_m == 900
    assert comparison.frontier[1].top_speed_km_h == 360
    assert "provisional" in comparison.explanation.lower()
    assert "not" in comparison.explanation.lower()
    assert "tow" in comparison.explanation.lower()


def test_missing_values_are_excluded_not_treated_as_zero():
    complete = measurements("complete", 4.4, 353.6, 997)
    partial = measurements("partial", 4.0, 360, 900)[:2]

    comparison = compare((*complete, *partial))

    assert [item.configuration_id for item in comparison.frontier] == ["complete"]
    assert comparison.excluded[0].configuration_id == "partial"
    assert "Clear-air charge use" in comparison.excluded[0].reason


def test_preview_and_unknown_development_state_are_never_used_for_comparison():
    valid = measurements("valid", 4.4, 353.6, 997)
    preview = measurements("preview", 1, 999, 1, preview=True)
    unknown = measurements("unknown", 1, 999, 1, preview=None)

    comparison = compare((*valid, *preview, *unknown))

    assert [item.configuration_id for item in comparison.frontier] == ["valid"]
    assert {item.configuration_id for item in comparison.excluded} == {"preview", "unknown"}
    assert len(comparison.ignored) == 6
    assert {item.reason for item in comparison.ignored} == {
        "unfitted development preview", "development preview status unknown"
    }


def test_conflicting_measurements_and_wrong_units_cannot_be_compared():
    existing = measurements("ambiguous", 4.4, 353.6, 997)
    conflict = replace(existing[0], measurement_id="conflict", value=4.5)
    wrong_unit = replace(
        measurements("wrong-unit", 4.4, 353.6, 997)[2], unit="s"
    )
    comparison = compare((*existing, conflict, *measurements("wrong-unit", 4.4, 353.6, 997)[:2], wrong_unit))

    assert comparison.frontier == ()
    assert {item.configuration_id for item in comparison.excluded} == {"ambiguous", "wrong-unit"}
    assert any("conflicting" in item.reason for item in comparison.excluded)
    assert any(item.reason == "unit or category mismatch" for item in comparison.ignored)


def test_preview_cannot_replace_a_missing_fitted_development_measurement():
    observed = measurements("mixed", 4.4, 353.6, 997)[:2]
    preview_charge = measurements("mixed", 4.4, 353.6, 1, preview=True)[2]

    comparison = compare((*observed, preview_charge))

    assert comparison.frontier == ()
    assert "Clear-air charge use" in comparison.excluded[0].reason


def test_identical_repeated_values_do_not_create_false_conflicts():
    observed = measurements("same", 4.4, 353.6, 997)
    duplicate = replace(observed[0], measurement_id="repeat", setup_role="fitted")

    assert len(compare((*observed, duplicate)).frontier) == 1


@pytest.mark.parametrize("change", [
    {"configuration_id": "other"},
    {"value": 4.5},
    {"setup_role": "fitted"},
    {"development_preview": True},
])
def test_reused_measurement_id_with_different_evidence_is_rejected(change):
    observed = measurements("same", 4.4, 353.6, 997)
    conflicting = replace(observed[0], **change)

    with pytest.raises(ValueError, match="(?i)conflicting.*measurement"):
        compare((*observed, conflicting))


def test_identical_repeated_measurement_record_is_allowed():
    observed = measurements("same", 4.4, 353.6, 997)

    assert len(compare((*observed, observed[0])).frontier) == 1


def test_comparison_rejects_empty_or_cross_evaluation_inputs():
    with pytest.raises(ValueError, match="measurement"):
        compare(())
    with pytest.raises(ValueError, match="evaluation"):
        compare((*measurements("a", 4, 350, 900), *measurements("b", 4, 350, 900, evaluation="other")))


def test_different_or_unknown_development_levels_are_not_compared():
    observed = (
        *measurements("same", 4.4, 353.6, 997),
        *measurements("unknown", 1, 999, 1),
        *measurements("changed", 1, 999, 1),
    )
    comparison = compare_setups(
        observed,
        evaluation=evaluation(),
        original_configuration=configuration("original"),
        configurations=(
            configuration("same"),
            configuration("unknown", {"Pace": 4}),
            configuration("changed", {**LEVELS, "Pace": 5}),
        ),
    )
    assert [item.configuration_id for item in comparison.frontier] == ["same"]
    assert {item.configuration_id for item in comparison.excluded} == {"changed", "unknown"}
    assert all("development" in item.reason for item in comparison.excluded)


def test_unknown_original_development_blocks_comparison():
    comparison = compare_setups(
        measurements("same", 4.4, 353.6, 997),
        evaluation=evaluation(),
        original_configuration=configuration("original", {}),
        configurations=(configuration("same"),),
    )
    assert comparison.frontier == ()
    assert "original" in comparison.excluded[0].reason.lower()


def test_missing_configuration_evidence_is_reported():
    comparison = compare_setups(
        measurements("missing", 4.4, 353.6, 997),
        evaluation=evaluation(),
        original_configuration=configuration("original"),
        configurations=(),
    )
    assert comparison.frontier == ()
    assert "configuration" in comparison.excluded[0].reason.lower()


def test_comparison_rejects_wrong_original_configuration():
    with pytest.raises(ValueError, match="(?i)original"):
        compare_setups(
            measurements("same", 4.4, 353.6, 997),
            evaluation=evaluation(),
            original_configuration=configuration("different"),
            configurations=(configuration("same"),),
        )
