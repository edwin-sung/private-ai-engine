import pytest

from formula_e_agent.perception.game_state import GameScreen
from formula_e_agent.perception.hud import (
    parse_visible_hud,
    parse_visible_result,
    read_visible_hud,
    read_visible_result,
)


RESULT_TEXT = (
    "Run verified and saved.Battery empty in Calais"
    "Run telemetryThe pack drew 7478 kJ and regenerated 2824 kJ. "
    "Neither replaces collecting strips.Surge strips20 / 20Best chain15"
    "Hits taken1Regen38%Running time88.3 sExecution97%or press space to retry"
)

PENDING_PREFIX = (
    "Verifying... Your previous leaderboard result stays unchanged until acceptance."
)
EMPTY_CALIAS = "Battery empty in CalaisBattery empty (0%). The car rolled to a halt."
WRECKED_AT_SEA = (
    "WRECKED AT SEA, CALAIS TO DOVER"
    "Collision with floating cargo used your last hit. 0% charge remained."
)
WRECKED_IN_CALAIS = (
    "WRECKED IN CALAIS"
    "Collision with traffic cone used your last hit. 0% charge remained."
)


@pytest.mark.parametrize("prefix", [PENDING_PREFIX, "Run verified and saved."])
def test_observed_charge_empty_evidence_is_separate_from_verification_and_hits(prefix):
    result = parse_visible_result(
        prefix + EMPTY_CALIAS + "Run telemetryHits taken1"
    )
    assert result.observed_end_reason == "charge_empty"
    assert result.telemetry.hits_taken == 1
    assert result.verification == ("pending" if prefix == PENDING_PREFIX else "verified")


def test_observed_end_reason_accepts_visible_spacing_between_result_fields():
    result = parse_visible_result(
        PENDING_PREFIX + "\nBattery empty in Calais\nBattery empty (0%). The car rolled to a halt."
    )
    assert result.observed_end_reason == "charge_empty"


def test_observed_wrecked_result_is_a_hit_ending_not_charge_empty():
    result = parse_visible_result(
        "Run verified and saved.\nWRECKED AT SEA, CALAIS TO DOVER\n"
        "Collision with floating cargo used your last hit. 0% charge remained."
    )
    assert result.verification == "verified"
    assert result.observed_end_reason == "ended_after_hit"
    assert result.telemetry.hits_taken is None


@pytest.mark.parametrize("prefix", [PENDING_PREFIX, "Run verified and saved."])
def test_observed_traffic_cone_result_is_a_hit_ending_without_inventing_hit_count(prefix):
    result = parse_visible_result(prefix + "\n" + WRECKED_IN_CALAIS)
    assert result.observed_end_reason == "ended_after_hit"
    assert result.telemetry.hits_taken is None


@pytest.mark.parametrize("text", [
    "Previous result: " + EMPTY_CALIAS,
    PENDING_PREFIX + "Battery empty in Calais",
    PENDING_PREFIX + "Battery empty in DoverBattery empty (0%). The car rolled to a halt.",
    PENDING_PREFIX + EMPTY_CALIAS + EMPTY_CALIAS,
    "Run verified and saved.Verifying..." + EMPTY_CALIAS,
    PENDING_PREFIX + "Battery empty in CalaisBattery empty (10%). The car rolled to a halt.",
    "Run verified and saved.WRECKED AT SEA, CALAIS TO DOVER",
    "Run verified and saved." + WRECKED_AT_SEA + WRECKED_AT_SEA,
    "Previous result: " + WRECKED_AT_SEA,
    "Run verified and saved." + WRECKED_AT_SEA + EMPTY_CALIAS,
    "Run verified and saved." + EMPTY_CALIAS + WRECKED_AT_SEA,
    PENDING_PREFIX + WRECKED_IN_CALAIS + WRECKED_IN_CALAIS,
    PENDING_PREFIX + WRECKED_IN_CALAIS + WRECKED_AT_SEA,
    PENDING_PREFIX + WRECKED_AT_SEA + WRECKED_IN_CALAIS,
    PENDING_PREFIX + EMPTY_CALIAS + WRECKED_IN_CALAIS,
    PENDING_PREFIX + WRECKED_IN_CALAIS + EMPTY_CALIAS,
    PENDING_PREFIX + "WRECKED IN CALAISCollision with traffic cone used your last hit.",
    "Previous result: " + WRECKED_IN_CALAIS,
])
def test_unrecognized_or_ambiguous_end_evidence_is_unknown(text):
    assert parse_visible_result(text).observed_end_reason is None


def test_parses_observed_result_telemetry_and_verification():
    result = parse_visible_result(RESULT_TEXT)
    assert result.verification == "verified"
    assert result.telemetry.energy_drawn_kj == 7478
    assert result.telemetry.energy_regenerated_kj == 2824
    assert result.telemetry.strips_taken == 20
    assert result.telemetry.strips_seen == 20
    assert result.telemetry.best_chain == 15
    assert result.telemetry.hits_taken == 1
    assert result.telemetry.regen_percent == 38
    assert result.telemetry.running_time_seconds == 88.3
    assert result.telemetry.execution_percent == 97


def test_telemetry_retains_zeroes_and_pending_verification():
    result = parse_visible_result(
        "Verifying... Your previous leaderboard result stays unchanged until acceptance."
        "Run telemetryThe pack drew 0 kJ and regenerated 0 kJ."
        "Surge strips0 / 0Best chain0Hits taken0Regen0%Running time0 sExecution0%"
    )
    assert result.verification == "pending"
    assert result.telemetry.energy_drawn_kj == 0
    assert result.telemetry.energy_regenerated_kj == 0
    assert result.telemetry.strips_taken == 0
    assert result.telemetry.strips_seen == 0
    assert result.telemetry.hits_taken == 0


def test_missing_or_conflicting_result_data_is_not_fabricated():
    result = parse_visible_result(
        "Run verified and saved.Verifying... Run telemetry"
        "The pack drew 4 kJ and regenerated 2 kJ."
        "Surge strips21 / 20Best chain15Best chain16Hits takenunknown"
        "Regen38%Running timenot availableExecution97%"
    )
    assert result.verification == "unknown"
    assert result.telemetry.energy_drawn_kj == 4
    assert result.telemetry.strips_taken is None
    assert result.telemetry.strips_seen is None
    assert result.telemetry.best_chain is None
    assert result.telemetry.hits_taken is None
    assert result.telemetry.running_time_seconds is None
    assert result.telemetry.regen_percent == 38
    assert result.telemetry.execution_percent == 97


@pytest.mark.parametrize("text", [
    "No result",
    "Some old text says Run verified and saved.",
    "Run verified and saved.Run verified and saved.",
])
def test_unrecognized_or_ambiguous_verification_stays_unknown(text):
    result = parse_visible_result(text)
    assert result.verification == "unknown"
    assert result.telemetry.energy_drawn_kj is None


def test_duplicate_telemetry_sections_do_not_produce_results():
    result = parse_visible_result(RESULT_TEXT + "Run telemetryHits taken0")
    assert result.telemetry.hits_taken is None
    assert result.telemetry.energy_drawn_kj is None


@pytest.mark.parametrize("text", [
    "Run telemetryThe pack drew -1 kJ and regenerated 2 kJ.",
    "Run telemetryThe pack drew 1 kJ and regenerated NaN kJ.",
    "Run telemetryThe pack drew 1 kJ and regenerated 2 kJ."
    "The pack drew 1 kJ and regenerated 2 kJ.",
])
def test_ambiguous_or_malformed_pack_telemetry_is_unknown(text):
    telemetry = parse_visible_result(text).telemetry
    assert telemetry.energy_drawn_kj is None
    assert telemetry.energy_regenerated_kj is None


def test_malformed_and_duplicate_labels_do_not_supply_values():
    telemetry = parse_visible_result(
        "Run telemetrySurge strips1 / 2Surge strips1 / 2"
        "Best chain1.5Hits taken-1Regen1,00%Running timeNaN sExecution101%"
    ).telemetry
    assert telemetry.strips_taken is None
    assert telemetry.strips_seen is None
    assert telemetry.best_chain is None
    assert telemetry.hits_taken is None
    assert telemetry.regen_percent is None
    assert telemetry.running_time_seconds is None
    assert telemetry.execution_percent == 101


def test_parses_observed_hud_values_and_preserves_zero():
    hud = parse_visible_hud(
        "Race\nCHARGE 100% / 298 KW\nVELOCITY\n0 km/h\n"
        "RUN TIME\n0.00 s\nStart your run\n"
    )

    assert hud.charge_percent == 100
    assert hud.power_kw == 298
    assert hud.velocity_kmh == 0
    assert hud.run_time_seconds == 0
    assert hud.screen is GameScreen.UNKNOWN


def test_parses_observed_route_distance_and_target_without_guessing_remaining_distance():
    hud = parse_visible_hud(
        "Race\nCHARGE 100% / 298 KW\nVELOCITY\n0 km/h\n"
        "RUN TIME\n0.00 s\n0 km\nOF 1,480 KM\n"
    )
    assert hud.distance_km == 0
    assert hud.route_length_km == 1480


def test_route_distance_preserves_visible_decimal_reading():
    hud = parse_visible_hud(
        "Race\nCHARGE 2% / 298 KW\nVELOCITY\n300 km/h\n"
        "RUN TIME\n88.3 s\n1,195.321 km\nOF 1,480 KM\n"
    )
    assert hud.distance_km == pytest.approx(1195.321)
    assert hud.route_length_km == 1480


@pytest.mark.parametrize("route_text", [
    "unknown\nOF 1,480 KM",
    "0 km\nOF 0 KM",
    "0 km\nOF 1,480 KM\n12 km\nOF 1,480 KM",
    "0 km\nOF 1,480 KM\n0 km\nOF 1,500 KM",
])
def test_missing_invalid_or_conflicting_route_pairs_remain_unknown(route_text):
    hud = parse_visible_hud(
        f"Race\nCHARGE 100% / 298 KW\nVELOCITY\n0 km/h\nRUN TIME\n0 s\n{route_text}"
    )
    assert hud.distance_km is None
    assert hud.route_length_km is None


def test_distance_like_text_without_hud_context_is_not_a_route_observation():
    hud = parse_visible_hud("100 km\nOF 1,480 KM")
    assert hud.distance_km is None
    assert hud.route_length_km is None


def test_missing_invalid_or_conflicting_readings_are_unavailable():
    hud = parse_visible_hud(
        "CHARGE 101% / 298 KW\nVELOCITY\n200 km/h\n"
        "VELOCITY\n250 km/h\nRUN TIME\nnot available\n"
    )

    assert hud.charge_percent is None
    assert hud.power_kw == 298
    assert hud.velocity_kmh is None
    assert hud.run_time_seconds is None


def test_ambiguous_or_malformed_charge_rows_do_not_supply_a_value():
    hud = parse_visible_hud(
        "CHARGE 50% / 100 KW\nCHARGE unavailable\n"
        "VELOCITY\n1,200.5 km/h\nRUN TIME\n88.3 s\n"
    )

    assert hud.charge_percent is None
    assert hud.power_kw is None
    assert hud.velocity_kmh == 1200.5
    assert hud.run_time_seconds == 88.3


@pytest.mark.parametrize(
    "text",
    ["VELOCITY\n-1 km/h", "RUN TIME\nNaN s", "CHARGE 50% / -1 KW"],
)
def test_invalid_numbers_are_not_interpreted_as_zero(text):
    hud = parse_visible_hud(text)

    assert hud.velocity_kmh is None
    assert hud.run_time_seconds is None
    assert hud.power_kw is None


class FakeLocator:
    def __init__(self, *, text="", visible=False, children=()):
        self.text = text
        self.visible = visible
        self.children = children

    def inner_text(self, *, timeout=None):
        return self.text

    def is_visible(self):
        return self.visible

    def count(self):
        return len(self.children)

    def nth(self, index):
        return self.children[index]


class FakePage:
    def __init__(self, *, text="", pause=False, result=False, finish=False, chips=()):
        self.body = FakeLocator(text=text)
        self.overlays = {
            "#fc-pause": FakeLocator(visible=pause),
            "#fc-result": FakeLocator(visible=result),
            "#fc-finish": FakeLocator(visible=finish),
        }
        self.chips = FakeLocator(children=chips)

    def locator(self, selector):
        if selector == "body":
            return self.body
        if selector in self.overlays:
            return self.overlays[selector]
        assert selector == (
            ".is-surge, .is-draft, .is-downhill, .is-integrity, "
            ".is-armed, .is-coast, .is-finish"
        )
        return self.chips


def test_result_reader_uses_only_visible_result_overlay():
    page = FakePage(text=RESULT_TEXT)
    page.overlays["#fc-result"].text = PENDING_PREFIX + EMPTY_CALIAS
    assert read_visible_result(page) is None
    page.overlays["#fc-result"].visible = True
    result = read_visible_result(page)
    assert result.verification == "pending"
    assert result.observed_end_reason == "charge_empty"


def test_result_reader_propagates_visible_result_read_failures():
    page = FakePage(result=True)

    def unavailable(*, timeout=None):
        raise RuntimeError("result text unavailable")

    page.overlays["#fc-result"].inner_text = unavailable
    with pytest.raises(RuntimeError, match="result text unavailable"):
        read_visible_result(page)


def test_reads_only_visible_status_indicators():
    page = FakePage(
        text="CHARGE 50% / 100 KW",
        chips=(
            FakeLocator(text="DRAFTING", visible=True),
            FakeLocator(text="SPARE HIT", visible=False),
            FakeLocator(text="LOW CHARGE", visible=True),
        ),
    )

    hud = read_visible_hud(page)

    assert hud.visible_indicators == ("DRAFTING", "LOW CHARGE")
    assert hud.screen is GameScreen.UNKNOWN


def test_visible_indicator_with_unavailable_text_leaves_indicator_set_unknown():
    page = FakePage(chips=(
        FakeLocator(text="DRAFTING", visible=True),
        FakeLocator(text="   ", visible=True),
    ))

    assert read_visible_hud(page).visible_indicators is None


def test_hidden_blank_indicator_does_not_make_visible_indicators_unknown():
    page = FakePage(chips=(
        FakeLocator(text="", visible=False),
        FakeLocator(text="DRAFTING", visible=True),
    ))

    assert read_visible_hud(page).visible_indicators == ("DRAFTING",)


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ({"pause": True}, GameScreen.PAUSED),
        ({"result": True}, GameScreen.RESULT),
        ({"finish": True}, GameScreen.FINISH),
        ({"pause": True, "result": True}, GameScreen.RESULT),
        ({"pause": True, "finish": True}, GameScreen.FINISH),
        ({"result": True, "finish": True}, GameScreen.RESULT),
    ],
)
def test_visible_terminal_or_pause_overlays_take_precedence(flags, expected):
    hud = read_visible_hud(FakePage(**flags))

    assert hud.screen is expected


def test_unavailable_page_text_is_not_treated_as_an_empty_hud():
    page = FakePage()

    def unavailable(*, timeout=None):
        raise RuntimeError("visible text unavailable")

    page.body.inner_text = unavailable
    with pytest.raises(RuntimeError, match="visible text unavailable"):
        read_visible_hud(page)
