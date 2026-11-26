import pytest

from formula_e_agent.experiments.runner import (
    SetupCombination,
    SetupOptions,
    select_single_variable_experiments,
)


ORIGINAL = SetupCombination("Balanced", "Balanced", "Balanced")
OPTIONS = SetupOptions(
    ("Balanced", "Endurance", "Attack"),
    ("Balanced", "Tow"),
    ("Balanced", "Agile"),
)
POOR = SetupCombination("Attack", "Balanced", "Balanced")


def test_selects_only_one_changed_dimension_and_skips_marked_poor_setup():
    selection = select_single_variable_experiments(
        OPTIONS, ORIGINAL, poor_combinations=(POOR,)
    )
    assert {item.combination for item in selection.proposed} == {
        SetupCombination("Endurance", "Balanced", "Balanced"),
        SetupCombination("Balanced", "Tow", "Balanced"),
        SetupCombination("Balanced", "Balanced", "Agile"),
    }
    assert selection.skipped == (POOR,)


def test_retesting_poor_setup_requires_explicit_nonempty_reason():
    with pytest.raises(ValueError, match="reason"):
        select_single_variable_experiments(
            OPTIONS, ORIGINAL, poor_combinations=(POOR,), retest_reasons={POOR: " "}
        )
    selection = select_single_variable_experiments(
        OPTIONS, ORIGINAL, poor_combinations=(POOR,),
        retest_reasons={POOR: "repeat under a fixed driving policy"},
    )
    retest = next(item for item in selection.proposed if item.combination == POOR)
    assert retest.retest_reason == "repeat under a fixed driving policy"
    assert selection.skipped == ()


def test_rejects_retest_reasons_without_matching_poor_single_variable_setup():
    with pytest.raises(ValueError, match="poor"):
        select_single_variable_experiments(
            OPTIONS, ORIGINAL, retest_reasons={POOR: "repeat"}
        )
    with pytest.raises(ValueError, match="single-variable"):
        select_single_variable_experiments(
            OPTIONS, ORIGINAL,
            poor_combinations=(SetupCombination("Attack", "Tow", "Balanced"),),
        )
