import pytest

from formula_e_agent.experiments.runner import (
    SetupCombination,
    SetupOptions,
    SetupRestorationError,
    evaluate_setup_candidates,
    parse_controlled_measurement,
)


ORIGINAL = SetupCombination("Balanced", "Balanced", "Balanced")
CANDIDATE = SetupCombination("Endurance", "Tow", "Agile")
OPTIONS = SetupOptions(
    ("Balanced", "Endurance"), ("Balanced", "Tow"), ("Balanced", "Agile")
)


class FakeGarage:
    def __init__(self):
        self.fitted = ORIGINAL
        self.candidate = ORIGINAL
        self.calls = []
        self.failure = None
        self.unexpected_save = False
        self.restore_fails = False

    def read_fitted(self):
        self.calls.append("read_fitted")
        return self.fitted

    def preview(self, combination):
        self.calls.append(("preview", combination))
        self.candidate = combination
        if self.unexpected_save:
            self.fitted = combination

    def read_candidate(self):
        return self.candidate

    def apply_free_setup(self, combination):
        self.calls.append(("apply", combination))
        if combination == ORIGINAL and self.restore_fails:
            raise RuntimeError("restore failed")
        self.fitted = combination
        if combination != ORIGINAL and self.failure == "apply":
            raise RuntimeError("apply failed")

    def read_measurements(self):
        if self.failure == "read":
            raise RuntimeError("read failed")
        return (
            parse_controlled_measurement(
                "0-180 km/h", "4.400 s", role="candidate", development_preview=False
            ),
        )


def test_verified_preview_does_not_save_or_require_approval():
    garage = FakeGarage()
    result = evaluate_setup_candidates(garage, OPTIONS, (CANDIDATE,), mode="verified_preview")
    assert result.original == ORIGINAL
    assert result.observations[0].combination == CANDIDATE
    assert garage.fitted == ORIGINAL
    assert not any(isinstance(call, tuple) and call[0] == "apply" for call in garage.calls)


@pytest.mark.parametrize("response", [False, None, 1])
def test_temporary_saved_changes_require_explicit_affirmative_approval(response):
    garage = FakeGarage()
    with pytest.raises(PermissionError):
        evaluate_setup_candidates(
            garage, OPTIONS, (CANDIDATE,), mode="temporary_saved",
            approve=lambda original, candidates: response,
        )
    assert garage.fitted == ORIGINAL
    assert not any(isinstance(call, tuple) and call[0] == "apply" for call in garage.calls)


def test_temporary_changes_are_restored_and_visibly_verified():
    garage = FakeGarage()
    result = evaluate_setup_candidates(
        garage, OPTIONS, (CANDIDATE,), mode="temporary_saved",
        approve=lambda original, candidates: True,
    )
    assert garage.fitted == ORIGINAL
    assert result.restoration_verified is True
    assert result.observations[0].combination == CANDIDATE


def test_setup_changed_during_approval_is_not_overwritten():
    garage = FakeGarage()

    def approve(original, candidates):
        garage.fitted = CANDIDATE
        return True

    with pytest.raises(SetupRestorationError, match="changed"):
        evaluate_setup_candidates(
            garage, OPTIONS, (CANDIDATE,), mode="temporary_saved", approve=approve
        )
    assert garage.fitted == CANDIDATE
    assert not any(isinstance(call, tuple) and call[0] == "apply" for call in garage.calls)


def test_unexpected_setup_change_during_measurement_is_not_overwritten():
    garage = FakeGarage()
    changed = SetupCombination("Balanced", "Tow", "Agile")
    read = garage.read_measurements

    def owner_changed_setup():
        measurements = read()
        garage.fitted = changed
        return measurements

    garage.read_measurements = owner_changed_setup
    with pytest.raises(SetupRestorationError, match="changed"):
        evaluate_setup_candidates(
            garage, OPTIONS, (CANDIDATE,), mode="temporary_saved",
            approve=lambda original, candidates: True,
        )
    assert garage.fitted == changed
    assert ("apply", ORIGINAL) not in garage.calls


def test_unexpected_setup_change_when_measurement_fails_is_not_overwritten():
    garage = FakeGarage()
    changed = SetupCombination("Balanced", "Tow", "Agile")

    def failed_measurement():
        garage.fitted = changed
        raise RuntimeError("read failed")

    garage.read_measurements = failed_measurement
    with pytest.raises(SetupRestorationError, match="changed"):
        evaluate_setup_candidates(
            garage, OPTIONS, (CANDIDATE,), mode="temporary_saved",
            approve=lambda original, candidates: True,
        )
    assert garage.fitted == changed
    assert ("apply", ORIGINAL) not in garage.calls


@pytest.mark.parametrize("raise_during_apply", [True, False])
def test_unexpected_setup_change_during_apply_is_not_overwritten(raise_during_apply):
    garage = FakeGarage()
    changed = SetupCombination("Balanced", "Tow", "Agile")

    def unexpected_apply(combination):
        garage.calls.append(("apply", combination))
        if combination == CANDIDATE:
            garage.fitted = changed
            if raise_during_apply:
                raise RuntimeError("apply failed")
        else:
            garage.fitted = combination

    garage.apply_free_setup = unexpected_apply
    with pytest.raises(SetupRestorationError, match="changed") as error:
        evaluate_setup_candidates(
            garage, OPTIONS, (CANDIDATE,), mode="temporary_saved",
            approve=lambda original, candidates: True,
        )
    assert garage.fitted == changed
    assert ("apply", ORIGINAL) not in garage.calls
    assert isinstance(error.value.__context__, RuntimeError if raise_during_apply else ValueError)


def test_failed_apply_without_a_change_does_not_write_the_original_setup_again():
    garage = FakeGarage()

    def failed_apply(combination):
        garage.calls.append(("apply", combination))
        raise RuntimeError("apply failed before change")

    garage.apply_free_setup = failed_apply
    with pytest.raises(RuntimeError, match="before change"):
        evaluate_setup_candidates(
            garage, OPTIONS, (CANDIDATE,), mode="temporary_saved",
            approve=lambda original, candidates: True,
        )
    assert garage.fitted == ORIGINAL
    assert garage.calls.count(("apply", ORIGINAL)) == 0


def test_failed_later_apply_restores_the_original_from_the_previous_candidate():
    garage = FakeGarage()
    previous = SetupCombination("Endurance", "Balanced", "Balanced")
    apply = garage.apply_free_setup

    def failed_second_apply(combination):
        if combination == CANDIDATE:
            raise RuntimeError("second apply failed")
        apply(combination)

    garage.apply_free_setup = failed_second_apply
    with pytest.raises(RuntimeError, match="second apply failed"):
        evaluate_setup_candidates(
            garage, OPTIONS, (previous, CANDIDATE), mode="temporary_saved",
            approve=lambda original, candidates: True,
        )
    assert garage.fitted == ORIGINAL
    assert ("apply", ORIGINAL) in garage.calls


@pytest.mark.parametrize("failure", ["apply", "read"])
def test_restore_original_even_if_change_or_measurement_fails(failure):
    garage = FakeGarage()
    garage.failure = failure
    with pytest.raises(RuntimeError, match="failed"):
        evaluate_setup_candidates(
            garage, OPTIONS, (CANDIDATE,), mode="temporary_saved",
            approve=lambda original, candidates: True,
        )
    assert garage.fitted == ORIGINAL


def test_restoration_failure_is_explicit_and_never_reported_as_success():
    garage = FakeGarage()
    garage.restore_fails = True
    with pytest.raises(RuntimeError, match="restore failed"):
        evaluate_setup_candidates(
            garage, OPTIONS, (CANDIDATE,), mode="temporary_saved",
            approve=lambda original, candidates: True,
        )
    assert garage.fitted == CANDIDATE


def test_restoration_failure_retains_the_original_measurement_error():
    garage = FakeGarage()
    garage.failure = "read"
    garage.restore_fails = True
    with pytest.raises(RuntimeError, match="restore failed") as error:
        evaluate_setup_candidates(
            garage, OPTIONS, (CANDIDATE,), mode="temporary_saved",
            approve=lambda original, candidates: True,
        )
    assert isinstance(error.value.__context__, RuntimeError)
    assert str(error.value.__context__) == "read failed"
    assert garage.fitted == CANDIDATE


def test_cancellation_restores_the_original_setup():
    garage = FakeGarage()

    def cancelled():
        raise KeyboardInterrupt()

    garage.read_measurements = cancelled
    with pytest.raises(KeyboardInterrupt):
        evaluate_setup_candidates(
            garage, OPTIONS, (CANDIDATE,), mode="temporary_saved",
            approve=lambda original, candidates: True,
        )
    assert garage.fitted == ORIGINAL


def test_wrong_visible_candidate_is_not_recorded():
    garage = FakeGarage()
    garage.read_candidate = lambda: ORIGINAL
    with pytest.raises(ValueError, match="candidate"):
        evaluate_setup_candidates(garage, OPTIONS, (CANDIDATE,), mode="verified_preview")


def test_candidate_changed_during_measurement_is_not_recorded():
    garage = FakeGarage()
    read = garage.read_measurements

    def candidate_changed():
        measurements = read()
        garage.candidate = ORIGINAL
        return measurements

    garage.read_measurements = candidate_changed
    with pytest.raises(ValueError, match="candidate"):
        evaluate_setup_candidates(garage, OPTIONS, (CANDIDATE,), mode="verified_preview")


def test_unexpected_saved_change_during_preview_is_reported_without_more_changes():
    garage = FakeGarage()
    garage.unexpected_save = True
    with pytest.raises(SetupRestorationError, match="Preview"):
        evaluate_setup_candidates(garage, OPTIONS, (CANDIDATE,), mode="verified_preview")
    assert garage.fitted == CANDIDATE
    assert not any(isinstance(call, tuple) and call[0] == "apply" for call in garage.calls)


def test_outside_option_matrix_is_rejected_before_preview_or_apply():
    garage = FakeGarage()
    with pytest.raises(ValueError, match="outside"):
        evaluate_setup_candidates(
            garage, OPTIONS, (SetupCombination("Attack", "Tow", "Agile"),), mode="verified_preview"
        )
    assert not any(isinstance(call, tuple) for call in garage.calls)
