from decimal import Decimal

import pytest

from formula_e_agent.experiments.runner import (
    SetupCombination,
    SetupOptions,
    enumerate_setup_combinations,
    parse_controlled_measurement,
    read_visible_controlled_tests,
    record_controlled_tests,
    setup_combination_coverage,
)


def observed_options():
    return SetupOptions(
        power_delivery=("Balanced", "Endurance", "Attack"),
        aerodynamics=("Balanced", "Low drag", "Tow"),
        tyres_and_chassis=("Balanced", "Agile", "Durable"),
    )


def test_enumerates_only_the_27_observed_free_setup_combinations():
    combinations = enumerate_setup_combinations(observed_options())

    assert len(combinations) == len(set(combinations)) == 27
    assert combinations[0] == SetupCombination("Balanced", "Balanced", "Balanced")
    assert SetupCombination("Endurance", "Tow", "Agile") in combinations
    assert combinations[-1] == SetupCombination("Attack", "Tow", "Durable")


def test_matrix_uses_observed_choices_not_a_hard_coded_option_list():
    options = SetupOptions(("Economy",), ("Tow", "Low drag"), ("Agile",))

    assert enumerate_setup_combinations(options) == (
        SetupCombination("Economy", "Tow", "Agile"),
        SetupCombination("Economy", "Low drag", "Agile"),
    )


@pytest.mark.parametrize(("field", "values"), [
    ("power_delivery", ()),
    ("aerodynamics", ("Tow", "", "Low drag")),
    ("tyres_and_chassis", ("Agile", " agile ")),
    ("power_delivery", "Balanced"),
])
def test_missing_invalid_or_duplicate_observed_options_are_reported(field, values):
    kwargs = {
        "power_delivery": ("Balanced",),
        "aerodynamics": ("Tow",),
        "tyres_and_chassis": ("Agile",),
    }
    kwargs[field] = values

    with pytest.raises(ValueError, match=field):
        enumerate_setup_combinations(SetupOptions(**kwargs))


def test_coverage_counts_unique_observed_setups_without_assuming_measurements_complete():
    options = observed_options()
    matrix = enumerate_setup_combinations(options)
    coverage = setup_combination_coverage(options, (matrix[0], matrix[0], matrix[-1]))

    assert coverage.observed == (matrix[0], matrix[-1])
    assert coverage.unobserved == matrix[1:-1]
    assert len(coverage.observed) == 2
    assert len(coverage.unobserved) == 25


def test_coverage_rejects_a_configuration_outside_the_observed_matrix():
    with pytest.raises(ValueError, match="outside"):
        setup_combination_coverage(
            observed_options(), (SetupCombination("Attack", "Tow", "Unseen"),)
        )


@pytest.mark.parametrize(("label", "text", "value", "unit", "category"), [
    ("0-180 km/h", "4.400 s", Decimal("4.400"), "s", "acceleration"),
    ("Steady top speed", "353.6 km/h", Decimal("353.6"), "km/h", "cruise"),
    ("Clear-air charge use", "997 J/m", Decimal("997"), "J/m", "cruise"),
])
def test_parses_observed_controlled_test_values_without_losing_visible_precision(
    label, text, value, unit, category
):
    measurement = parse_controlled_measurement(
        label, text, role="fitted", development_preview=False
    )

    assert measurement.test_name == label
    assert measurement.raw_text == text
    assert measurement.value == value
    assert measurement.value.as_tuple() == value.as_tuple()
    assert measurement.unit == unit
    assert measurement.category == category
    assert measurement.role == "fitted"
    assert measurement.development_preview is False
    assert measurement.issue is None


@pytest.mark.parametrize(("text", "issue"), [
    (None, "unavailable"),
    ("", "unavailable"),
    ("\u2014", "unavailable"),
    ("N/A", "unavailable"),
    ("997", "unsupported_format"),
    ("1,000 J/m", "unsupported_format"),
    ("-1 J/m", "unsupported_format"),
    ("997 s", "unit_mismatch"),
])
def test_unknown_or_ambiguous_measurements_are_reported_without_a_value(text, issue):
    measurement = parse_controlled_measurement(
        "Clear-air charge use", text, role="candidate", development_preview=None
    )

    assert measurement.raw_text == text
    assert measurement.value is None
    assert measurement.unit is None
    assert measurement.issue == issue
    assert measurement.development_preview is None


def test_unknown_controlled_test_label_is_not_assigned_a_guessed_meaning():
    measurement = parse_controlled_measurement(
        "Tow test", "42 s", role="candidate", development_preview=False
    )

    assert measurement.test_name == "Tow test"
    assert measurement.category is None
    assert measurement.value is None
    assert measurement.issue == "unsupported_test"


def test_fitted_and_unfitted_development_preview_remain_distinct():
    fitted = parse_controlled_measurement(
        "Steady top speed", "353.6 km/h", role="fitted", development_preview=False
    )
    preview = parse_controlled_measurement(
        "Steady top speed", "360.0 km/h", role="candidate", development_preview=True
    )

    assert fitted.development_preview is False
    assert preview.development_preview is True
    assert fitted.value != preview.value
    assert fitted.role != preview.role


@pytest.mark.parametrize(("role", "preview"), [
    ("unknown", False), ("candidate", "false"), ("candidate", 0),
])
def test_rejects_invalid_measurement_provenance(role, preview):
    with pytest.raises(ValueError, match="role|preview"):
        parse_controlled_measurement(
            "0-180 km/h", "4.400 s", role=role, development_preview=preview
        )


class TableNode:
    def __init__(self, *, text="", visible=True, children=()):
        self.text = text
        self.visible = visible
        self.children = tuple(children)


class FakeLocator:
    def __init__(self, nodes):
        self.nodes = tuple(nodes)

    def count(self):
        return len(self.nodes)

    def nth(self, index):
        return FakeLocator((self.nodes[index],))

    def is_visible(self):
        assert len(self.nodes) == 1
        return self.nodes[0].visible

    def inner_text(self, *, timeout=None):
        assert len(self.nodes) == 1 and self.nodes[0].visible
        return self.nodes[0].text

    def locator(self, selector):
        assert len(self.nodes) == 1
        assert selector in ("tr", "th, td")
        return FakeLocator(self.nodes[0].children)


class FakeTablePage:
    def __init__(self, tables):
        self.tables = tables

    def get_by_role(self, role):
        assert role == "table"
        return FakeLocator(self.tables)


def table_row(*texts):
    return TableNode(children=[TableNode(text=text) for text in texts])


def setup_table(*rows):
    return TableNode(children=[
        table_row("Controlled measurement", "Fitted", "Candidate"), *rows
    ])


def test_reads_visible_comparison_cells_without_selecting_or_changing_setup():
    page = FakeTablePage((setup_table(
        table_row("0-180 km/h", "4.400 s", "4.250 s"),
        table_row("Steady top speed", "353.6 km/h", "360.0 km/h"),
        table_row("Clear-air charge use", "997 J/m", "1010 J/m"),
    ),))

    measurements = read_visible_controlled_tests(
        page, fitted_development_preview=False, candidate_development_preview=None
    )

    assert len(measurements) == 6
    assert measurements[0].value == Decimal("4.400")
    assert measurements[0].role == "fitted"
    assert measurements[0].development_preview is False
    assert measurements[1].value == Decimal("4.250")
    assert measurements[1].role == "candidate"
    assert measurements[1].development_preview is None


def test_hidden_measurement_value_remains_unknown_and_is_not_read():
    row = TableNode(children=(
        TableNode(text="0-180 km/h"),
        TableNode(text="hidden", visible=False),
        TableNode(text="4.250 s"),
    ))
    page = FakeTablePage((setup_table(row),))

    fitted, candidate = read_visible_controlled_tests(
        page, fitted_development_preview=None, candidate_development_preview=True
    )

    assert fitted.value is None and fitted.issue == "unavailable"
    assert candidate.value == Decimal("4.250")
    assert candidate.development_preview is True


def test_table_reader_rejects_missing_or_ambiguous_visible_tables():
    valid = setup_table(table_row("0-180 km/h", "4.400 s", "4.400 s"))
    hidden = TableNode(visible=False, children=valid.children)
    with pytest.raises(LookupError, match="visible"):
        read_visible_controlled_tests(
            FakeTablePage((hidden,)), fitted_development_preview=None,
            candidate_development_preview=None,
        )
    with pytest.raises(ValueError, match="multiple"):
        read_visible_controlled_tests(
            FakeTablePage((valid, valid)), fitted_development_preview=None,
            candidate_development_preview=None,
        )


def test_table_reader_rejects_malformed_or_hidden_labels():
    for row in (
        table_row("0-180 km/h", "4.400 s"),
        TableNode(children=(
            TableNode(text="0-180 km/h", visible=False),
            TableNode(text="4.400 s"), TableNode(text="4.250 s"),
        )),
    ):
        with pytest.raises(ValueError, match="row|label"):
            read_visible_controlled_tests(
                FakeTablePage((setup_table(row),)), fitted_development_preview=None,
                candidate_development_preview=None,
            )


def test_recording_visible_cells_preserves_provenance_and_reports_missing(tmp_path):
    from formula_e_agent.persistence.database import open_database
    from formula_e_agent.persistence.repository import (
        CarConfiguration, SetupEvaluation, load_setup_measurements,
        save_car_configuration, save_setup_evaluation,
    )

    connection = open_database(tmp_path / "measurements.sqlite3")
    try:
        for config in ("original", "candidate"):
            save_car_configuration(connection, CarConfiguration(
                config, "2026-11-26T00:00:00+00:00", {}, {}, "manual"
            ))
        save_setup_evaluation(connection, SetupEvaluation(
            "evaluation", "2026-11-26T00:00:00+00:00", "original",
            "running", 27, 1, False,
        ))
        observations = read_visible_controlled_tests(
            FakeTablePage((setup_table(table_row("0-180 km/h", "4.400 s", "N/A")),)),
            fitted_development_preview=False, candidate_development_preview=None,
        )

        result = record_controlled_tests(
            connection, evaluation_id="evaluation", fitted_configuration_id="original",
            candidate_configuration_id="candidate", observed_at="2026-11-26T00:01:00+00:00",
            measurements=observations,
        )

        assert result.recorded_count == 1
        assert result.unrecorded == (observations[1],)
        (saved,) = load_setup_measurements(connection, "evaluation")
        assert saved.raw_text == "4.400 s"
        assert saved.development_preview is False
        assert saved.configuration_id == "original"
        assert saved.setup_role == "fitted"
        assert saved.value == 4.4
    finally:
        connection.close()


def test_recording_missing_parent_is_reported_even_when_no_values_are_available(tmp_path):
    from formula_e_agent.persistence.database import open_database

    connection = open_database(tmp_path / "measurements.sqlite3")
    try:
        missing = parse_controlled_measurement(
            "0-180 km/h", None, role="fitted", development_preview=None
        )
        with pytest.raises(LookupError, match="missing"):
            record_controlled_tests(
                connection, evaluation_id="missing", fitted_configuration_id="missing",
                candidate_configuration_id="missing", observed_at="2026-11-26T00:01:00+00:00",
                measurements=(missing,),
            )
    finally:
        connection.close()


def test_recording_rejects_lossy_numbers_without_partial_writes(tmp_path):
    from formula_e_agent.persistence.database import open_database
    from formula_e_agent.persistence.repository import (
        CarConfiguration, SetupEvaluation, load_setup_measurements,
        save_car_configuration, save_setup_evaluation,
    )

    connection = open_database(tmp_path / "measurements.sqlite3")
    try:
        save_car_configuration(connection, CarConfiguration(
            "original", "2026-11-26T00:00:00+00:00", {}, {}, "baseline"
        ))
        save_setup_evaluation(connection, SetupEvaluation(
            "evaluation", "2026-11-26T00:00:00+00:00", "original",
            "running", 27, 1, False,
        ))
        observations = (
            parse_controlled_measurement(
                "0-180 km/h", "4.400 s", role="fitted", development_preview=False
            ),
            parse_controlled_measurement(
                "Steady top speed", "0.1234567890123456789 km/h",
                role="candidate", development_preview=False,
            ),
        )
        with pytest.raises(ValueError, match="without changing"):
            record_controlled_tests(
                connection, evaluation_id="evaluation", fitted_configuration_id="original",
                candidate_configuration_id="original", observed_at="2026-11-26T00:01:00+00:00",
                measurements=observations,
            )
        assert load_setup_measurements(connection, "evaluation") == ()
    finally:
        connection.close()


def test_visible_cells_can_be_recorded_and_compared_with_preview_excluded(tmp_path):
    from formula_e_agent.experiments.setup_recommender import compare_setups
    from formula_e_agent.persistence.database import open_database
    from formula_e_agent.persistence.repository import (
        CarConfiguration, SetupEvaluation, load_setup_measurements,
        save_car_configuration, save_setup_evaluation,
    )

    levels = {"Pace": 4, "Range": 4, "Regen": 3, "Slipstream": 2, "Resilience": 1}
    original = CarConfiguration(
        "original", "2026-11-26T00:00:00+00:00",
        {"development_levels": levels}, {}, "baseline",
    )
    candidate = CarConfiguration(
        "candidate", "2026-11-26T00:00:00+00:00",
        {"development_levels": levels}, {}, "experiment",
    )
    evaluation = SetupEvaluation(
        "evaluation", "2026-11-26T00:00:00+00:00", "original", "running", 27, 1, False
    )
    observations = read_visible_controlled_tests(
        FakeTablePage((setup_table(
            table_row("0-180 km/h", "4.400 s", "4.000 s"),
            table_row("Steady top speed", "353.6 km/h", "360.0 km/h"),
            table_row("Clear-air charge use", "997 J/m", "900 J/m"),
        ),)),
        fitted_development_preview=False, candidate_development_preview=True,
    )
    connection = open_database(tmp_path / "measurements.sqlite3")
    try:
        save_car_configuration(connection, original)
        save_car_configuration(connection, candidate)
        save_setup_evaluation(connection, evaluation)
        result = record_controlled_tests(
            connection, evaluation_id="evaluation", fitted_configuration_id="original",
            candidate_configuration_id="candidate", observed_at="2026-11-26T00:01:00+00:00",
            measurements=observations,
        )
        comparison = compare_setups(
            load_setup_measurements(connection, "evaluation"), evaluation=evaluation,
            original_configuration=original, configurations=(original, candidate),
        )
        assert result.recorded_count == 6 and result.unrecorded == ()
        assert [item.configuration_id for item in comparison.frontier] == ["original"]
        assert comparison.excluded[0].configuration_id == "candidate"
        assert len(comparison.ignored) == 3
    finally:
        connection.close()
