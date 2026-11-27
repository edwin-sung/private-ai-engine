import pytest

from formula_e_agent.perception.game_state import (
    GameScreen,
    catalogue_from_visible_text,
    detect_screen,
    observe_visible_page,
    unobserved_guide_mechanics,
)


STRIP_GUIDE = (
    "Recharge stripsDrive over surge strips to recharge. Hit them in a row to build a chain that boosts each charge."
    "Surge stripOnly collected on the ground. Jumping over one counts as a miss and breaks the chain."
)
TOW_GUIDE = (
    "SlipstreamFollow a car in your lane to catch a tow and use less charge at speed. DRAFTING shows while it works."
    "SlipstreamGet your nose onto the blue strip behind the car. In the last car length behind it there is no tow."
)


class FakeLocator:
    def __init__(self, text):
        self.text = text

    def inner_text(self, timeout=None):
        return self.text


class FakeSelect:
    def __init__(self, value=None, *, visible=True):
        self.value = value
        self.visible = visible

    def is_visible(self):
        return self.visible

    def locator(self, selector):
        assert self.visible
        assert selector == "option:checked"
        return self

    def count(self):
        return int(self.value is not None)

    def get_attribute(self, name):
        assert name == "label"
        return None

    def inner_text(self, timeout=None):
        return self.value


class FakePage:
    def title(self):
        return "Formula E"

    def locator(self, selector):
        if selector == ".fc-guide-screen":
            return FakeGuides([])
        assert selector == "body"
        return FakeLocator(
            "Garage\nPower delivery\nBalanced\nEndurance\n"
            "Aerodynamics\nLow drag\nTow\n"
            "Tyres and chassis\nAgile\nDurable\nPace"
        )

    def get_by_label(self, label, *, exact):
        assert exact
        return FakeSelect(visible=False)


def test_catalogue_extracts_only_visible_supported_game_facts():
    catalogue = catalogue_from_visible_text(
        """
        Formula E
        Quick start guide
        Milan to Cambridge: 1,480 km
        Dover stop: 1,240 km
        Start your run
        Garage
        Power delivery
        Balanced
        Aerodynamics
        Low drag
        Tyres and chassis
        Agile
        """
    )

    assert "Quick start guide" in catalogue.screens
    assert "Start your run" in catalogue.controls
    assert "Dover stop: 1,240 km" in catalogue.race_rules
    assert "Low drag" in catalogue.car_options
    assert catalogue.leaderboard_benchmarks is None


def test_catalogue_recognizes_visible_navigation_labels():
    catalogue = catalogue_from_visible_text(
        "Race\nGarage\nPerformance\nSetup\nAppearance\nRewards\n"
        "Leaderboard\nSeasons\nCrew\nDevice\nCatalog\nHelp"
    )

    assert set(catalogue.screens) == {
        "Race",
        "Garage",
        "Performance",
        "Setup",
        "Appearance",
        "Rewards",
        "Leaderboard",
        "Seasons",
        "Crew",
        "Device",
        "Catalog",
        "Help",
    }


def test_catalogue_records_observed_guide_controls_and_goal_only():
    catalogue = catalogue_from_visible_text(
        "Drive as far as you can from Milan to Cambridge. "
        "Your furthest run sets your leaderboard place.\n"
        "W or the Up arrow moves you up a lane, S or Down moves you down. "
        "On touch, use the lane buttons.\n"
        "Space or the Jump button leaps over an obstacle or a car. "
        "Space also starts a run.\n"
        "Alice Example's furthest run is 1,480 km\n"
    )

    assert catalogue.controls == (
        "W or Up: lane up; S or Down: lane down",
        "Space: jump or start a run",
    )
    assert catalogue.race_rules == (
        "Furthest run determines leaderboard place",
    )


def test_catalogue_does_not_infer_controls_from_partial_guide_text():
    catalogue = catalogue_from_visible_text(
        "W or the Up arrow\nSpace also starts a run.\n"
        "Alice Example's furthest run is 1,480 km\n"
    )

    assert catalogue.controls == ()
    assert catalogue.race_rules == ()


def test_guide_scoring_rule_is_not_reported_as_route_distance():
    class GuidePage(FakePage):
        def locator(self, selector):
            if selector != "body":
                return super().locator(selector)
            assert selector == "body"
            return FakeLocator(
                "Milan to Cambridge: 1,480 km\n"
                "Drive as far as you can from Milan to Cambridge. "
                "Your furthest run sets your leaderboard place."
            )

    observation = observe_visible_page(GuidePage())

    assert tuple(item.text for item in observation.route) == (
        "Milan to Cambridge: 1,480 km",
    )
    assert "Furthest run determines leaderboard place" in observation.catalogue.race_rules


class FakeGuide:
    def __init__(self, text, visible=True):
        self.text = text
        self.visible = visible

    def is_visible(self):
        return self.visible

    def inner_text(self, *, timeout=None):
        assert self.visible
        return self.text


class FakeGuides:
    def __init__(self, screens):
        self.screens = screens

    def count(self):
        return len(self.screens)

    def nth(self, index):
        return self.screens[index]


def test_catalogue_reads_only_visible_recognised_guide_mechanics():
    class GuidePage(FakePage):
        def locator(self, selector):
            if selector == ".fc-guide-screen":
                return FakeGuides([FakeGuide(STRIP_GUIDE), FakeGuide(TOW_GUIDE, visible=False)])
            return super().locator(selector)

    rules = observe_visible_page(GuidePage()).catalogue.race_rules
    assert "Surge strips recharge on the ground; jumping over one breaks the chain" in rules
    assert "Consecutive surge strips build a chain that boosts charge" in rules
    assert not any("tow" in rule.lower() for rule in rules)
    assert unobserved_guide_mechanics(observe_visible_page(GuidePage()).catalogue) == ("slipstream",)


def test_catalogue_reads_visible_tow_guide_and_rejects_altered_or_partial_text():
    class GuidePage(FakePage):
        def locator(self, selector):
            if selector == ".fc-guide-screen":
                return FakeGuides([
                    FakeGuide(TOW_GUIDE.replace("Slipstream", "Slipstream\n")),
                    FakeGuide(STRIP_GUIDE.replace("breaks the chain", "keeps the chain")),
                    FakeGuide("Only collected on the ground."),
                ])
            return super().locator(selector)

    rules = observe_visible_page(GuidePage()).catalogue.race_rules
    assert "A same-lane tow reduces charge use at speed while DRAFTING shows" in rules
    assert "No tow is available in the last car length behind a car" in rules
    assert not any("surge" in rule.lower() for rule in rules)


def test_visible_guide_read_errors_are_reported():
    class UnavailableGuide(FakeGuide):
        def inner_text(self, *, timeout=None):
            raise RuntimeError("guide unavailable")

    class GuidePage(FakePage):
        def locator(self, selector):
            if selector == ".fc-guide-screen":
                return FakeGuides([UnavailableGuide(STRIP_GUIDE)])
            return super().locator(selector)

    with pytest.raises(RuntimeError, match="guide unavailable"):
        observe_visible_page(GuidePage())


def test_catalogue_omits_unavailable_and_unrecognised_values():
    catalogue = catalogue_from_visible_text(
        "Formula E\nGarage\nDevelopment level: unavailable\n"
    )

    assert catalogue.screens == ("Garage",)
    assert catalogue.controls == ()
    assert catalogue.race_rules == ()
    assert catalogue.car_options == ()


def test_catalogue_does_not_copy_driver_names_or_unstructured_leaderboard_rows():
    catalogue = catalogue_from_visible_text(
        "Formula E\nAlice Example 1,480 km\n"
        "Dover stop: 1,240 km"
    )

    assert catalogue.race_rules == ("Dover stop: 1,240 km",)
    assert all("Alice" not in value for value in catalogue.race_rules)


def test_page_observation_records_only_displayed_setup_selections():
    class SetupPage(FakePage):
        def get_by_label(self, label, *, exact):
            assert exact
            return FakeSelect({
                "Power delivery": "Endurance",
                "Aerodynamics": "Tow",
                "Tyres and chassis": "Agile",
            }[label])

    observation = observe_visible_page(SetupPage())

    assert observation.components[0].name == "Pace"
    assert tuple((item.category, item.option) for item in observation.setup_options) == (
        ("Power delivery", "Endurance"),
        ("Aerodynamics", "Tow"),
        ("Tyres and chassis", "Agile"),
    )
    assert "Power delivery: Endurance" in observation.catalogue.car_options
    assert "Aerodynamics: Tow" in observation.catalogue.car_options
    assert "Tyres and chassis: Agile" in observation.catalogue.car_options
    assert "Balanced" not in observation.catalogue.car_options
    assert "Durable" not in observation.catalogue.car_options


def test_page_does_not_read_hidden_or_unrecognized_setup_selections():
    class SetupPage(FakePage):
        def get_by_label(self, label, *, exact):
            assert exact
            if label == "Power delivery":
                return FakeSelect("Attack", visible=False)
            if label == "Aerodynamics":
                return FakeSelect("Unknown option")
            return FakeSelect(None)

    observation = observe_visible_page(SetupPage())

    assert observation.setup_options == ()
    assert all(": " not in fact for fact in observation.catalogue.car_options)


def test_selected_option_uses_its_display_label_when_present():
    class LabelledSelect(FakeSelect):
        def get_attribute(self, name):
            assert name == "label"
            return "Endurance"

    class SetupPage(FakePage):
        def get_by_label(self, label, *, exact):
            assert exact
            if label == "Power delivery":
                return LabelledSelect("internal option text")
            return FakeSelect(visible=False)

    observation = observe_visible_page(SetupPage())

    assert tuple((item.category, item.option) for item in observation.setup_options) == (
        ("Power delivery", "Endurance"),
    )
    assert "internal option text" not in observation.catalogue.car_options


def test_race_start_is_not_mistaken_for_the_persistent_garage_tab():
    assert detect_screen(
        "Race\nGarage\nRewards\nLeaderboard\nSeasons\nCrew\n"
        "CHARGE 100% / 298 KW\nVELOCITY\n0 km/h\n"
        "RUN TIME\n0.00 s\nStart your run\nOF 1,480 KM"
    ) is GameScreen.HOME


def test_result_takes_precedence_over_the_race_start_and_garage_tabs():
    assert detect_screen(
        "Race\nGarage\nStart your run\nRun verified and saved"
    ) is GameScreen.RESULT


@pytest.mark.parametrize("text", [
    "Recharge strips increase the distance you can travel",
    "CHARGE 50% / 100 KW\nDistance\n100 km",
    "Race\nCHARGE 50% / 100 KW\nVELOCITY\n200 km/h\n"
    "RUN TIME\n30 s\nDistance\n100 km\nOF 1,480 KM",
])
def test_ambiguous_visible_text_does_not_establish_a_running_race(text):
    assert detect_screen(text) is GameScreen.UNKNOWN


def test_catalogue_reads_route_length_from_the_visible_race_hud():
    class RacePage(FakePage):
        def locator(self, selector):
            if selector != "body":
                return super().locator(selector)
            assert selector == "body"
            return FakeLocator(
                "Race\nGarage\nCHARGE 100% / 298 KW\nVELOCITY\n0 km/h\n"
                "RUN TIME\n0.00 s\nStart your run\n0 km\nOF 1,480 KM"
            )

    observation = observe_visible_page(RacePage())

    assert observation.catalogue.race_rules == ("Route length: 1,480 km",)
    assert tuple(item.text for item in observation.route) == (
        "Route length: 1,480 km",
    )


def test_catalogue_does_not_infer_route_length_from_an_unrelated_of_value():
    catalogue = catalogue_from_visible_text(
        "Race\nGarage\nAlice Example\nOF 1,480 KM"
    )

    assert catalogue.race_rules == ()


def test_catalogue_omits_ambiguous_hud_route_lengths():
    catalogue = catalogue_from_visible_text(
        "Race\nCHARGE 100% / 298 KW\nVELOCITY\nRUN TIME\n"
        "OF 1,480 KM\nOF 1,500 KM"
    )

    assert catalogue.race_rules == ()
