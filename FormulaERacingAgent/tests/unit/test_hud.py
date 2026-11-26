import pytest

from formula_e_agent.perception.game_state import GameScreen
from formula_e_agent.perception.hud import parse_visible_hud, read_visible_hud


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
