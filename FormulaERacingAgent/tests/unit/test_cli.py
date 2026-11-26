from contextlib import contextmanager
import json

import cv2
import numpy as np
import pytest

from formula_e_agent import __main__ as cli
from formula_e_agent.browser.session import AuthenticationRequiredError
from formula_e_agent.persistence.database import open_database
from formula_e_agent.persistence.repository import load_game_catalogue


class FakePage:
    def title(self):
        return "Formula E"

    def locator(self, selector):
        assert selector == "body"
        return self

    def inner_text(self, timeout=None):
        return "Formula E\nGarage\nStart your run"

    def get_by_label(self, label, *, exact):
        assert exact
        return self

    def is_visible(self):
        return False


class FakePlaywright:
    chromium = object()

    def __enter__(self):
        return self

    def __exit__(self, exception_type, exception, traceback):
        return False


def test_catalogue_command_prints_only_catalogue(monkeypatch, capsys, tmp_path):
    page = FakePage()
    database_path = tmp_path / "catalogue.sqlite3"
    monkeypatch.setattr(cli, "sync_playwright", FakePlaywright)
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)

    @contextmanager
    def fake_attach(browser_type):
        yield page

    monkeypatch.setattr(cli, "attach_to_game", fake_attach)

    assert cli.main(["catalogue"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["screens"] == ["Garage"]
    assert output["controls"] == ["Start your run"]
    assert output["unobserved_setup_categories"] == [
        "Power delivery",
        "Aerodynamics",
        "Tyres and chassis",
    ]
    connection = open_database(database_path)
    try:
        assert load_game_catalogue(
            connection,
            output["catalogue_id"],
        ).controls == ("Start your run",)
    finally:
        connection.close()


def test_catalogue_command_reports_auth_error_without_credentials(
    monkeypatch, capsys
):
    monkeypatch.setattr(cli, "sync_playwright", FakePlaywright)

    @contextmanager
    def fake_attach(browser_type):
        raise AuthenticationRequiredError("Complete sign-in yourself.")
        yield

    monkeypatch.setattr(cli, "attach_to_game", fake_attach)

    assert cli.main(["catalogue"]) == 2
    assert "Complete sign-in yourself." in capsys.readouterr().err


def test_catalogue_can_combine_owner_selected_screens(monkeypatch, capsys, tmp_path):
    class SelectedPage(FakePage):
        text = "Garage\nPower delivery\nBalanced"

        def inner_text(self, timeout=None):
            return self.text

    page = SelectedPage()
    database_path = tmp_path / "catalogue.sqlite3"
    monkeypatch.setattr(cli, "sync_playwright", FakePlaywright)
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)

    @contextmanager
    def fake_attach(browser_type):
        yield page

    monkeypatch.setattr(cli, "attach_to_game", fake_attach)

    assert cli.main(["catalogue"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["unobserved_categories"] == ["controls", "race_rules"]

    page.text = (
        "Race\nGarage\nStart your run\nDover stop: 1,240 km\n"
        "CHARGE 100% / 298 KW\nVELOCITY\nRUN TIME\nOF 1,480 KM\n"
        "W or the Up arrow moves you up a lane, S or Down moves you down. "
        "On touch, use the lane buttons.\n"
        "Drive as far as you can from Milan to Cambridge. "
        "Your furthest run sets your leaderboard place."
    )
    assert cli.main(["catalogue", "--append", first["catalogue_id"]]) == 0
    combined = json.loads(capsys.readouterr().out)

    assert set(combined["screens"]) == {"Race", "Garage"}
    assert combined["screens"].count("Garage") == 1
    assert combined["car_options"] == ["Power delivery", "Balanced"]
    assert combined["controls"] == [
        "Start your run",
        "W or Up: lane up; S or Down: lane down",
    ]
    assert combined["race_rules"] == [
        "Dover stop: 1,240 km",
        "Furthest run determines leaderboard place",
        "Route length: 1,480 km",
    ]
    assert combined["unobserved_categories"] == []
    assert combined["catalogue_id"] != first["catalogue_id"]
    connection = open_database(database_path)
    try:
        assert load_game_catalogue(connection, first["catalogue_id"]).screens == (
            "Garage",
        )
        stored = load_game_catalogue(connection, combined["catalogue_id"])
        assert set(stored.screens) == {"Race", "Garage"}
        assert stored.car_options == ("Power delivery", "Balanced")
        assert stored.controls == tuple(combined["controls"])
        assert stored.race_rules == tuple(combined["race_rules"])
    finally:
        connection.close()


def test_catalogue_reports_missing_previous_id_before_attaching(
    monkeypatch, capsys, tmp_path
):
    database_path = tmp_path / "catalogue.sqlite3"
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)

    def unexpected_playwright():
        pytest.fail("A missing catalogue must not attach to the game")

    monkeypatch.setattr(cli, "sync_playwright", unexpected_playwright)

    assert cli.main(["catalogue", "--append", "missing-id"]) != 0
    assert "missing-id" in capsys.readouterr().err


def test_catalogue_saves_selected_setup_and_reports_missing_categories(
    monkeypatch, capsys, tmp_path
):
    class Selection:
        def __init__(self, value):
            self.value = value

        def is_visible(self):
            return True

        def locator(self, selector):
            assert selector == "option:checked"
            return self

        def count(self):
            return int(self.value is not None)

        def get_attribute(self, name):
            assert name == "label"
            return None

        def inner_text(self, timeout=None):
            return self.value

    class SetupPage(FakePage):
        values = {
            "Power delivery": "Endurance",
            "Aerodynamics": "Tow",
            "Tyres and chassis": None,
        }

        def get_by_label(self, label, *, exact):
            assert exact
            return Selection(self.values[label])

    database_path = tmp_path / "catalogue.sqlite3"
    monkeypatch.setattr(cli, "sync_playwright", FakePlaywright)
    monkeypatch.setattr(cli, "default_database_path", lambda: database_path)
    page = SetupPage()

    @contextmanager
    def fake_attach(browser_type):
        yield page

    monkeypatch.setattr(cli, "attach_to_game", fake_attach)
    assert cli.main(["catalogue"]) == 0
    output = json.loads(capsys.readouterr().out)

    assert output["unobserved_setup_categories"] == ["Tyres and chassis"]
    page.values = {
        "Power delivery": None,
        "Aerodynamics": None,
        "Tyres and chassis": "Agile",
    }
    assert cli.main(["catalogue", "--append", output["catalogue_id"]]) == 0
    combined = json.loads(capsys.readouterr().out)
    assert combined["unobserved_setup_categories"] == []

    connection = open_database(database_path)
    try:
        catalogue = load_game_catalogue(connection, combined["catalogue_id"])
        assert "Power delivery: Endurance" in catalogue.car_options
        assert "Aerodynamics: Tow" in catalogue.car_options
        assert "Tyres and chassis: Agile" in catalogue.car_options
    finally:
        connection.close()


def test_inspect_frame_reports_experimental_candidates_without_browser_or_database(
    monkeypatch, capsys, tmp_path
):
    image = np.full((490, 1199, 3), 70, dtype=np.uint8)
    cv2.fillConvexPoly(
        image, np.array([[210, 266], [200, 286], [220, 286]], dtype=np.int32),
        (0, 130, 255),
    )
    cv2.rectangle(image, (800, 412), (864, 422), (90, 160, 50), -1)
    for dx, dy, end in ((0, 0, 15), (10, 4, 15), (20, 9, 10)):
        cv2.fillConvexPoly(
            image,
            np.array([
                [500 + dx, 350 + dy + 5], [500 + dx + end - 4, 350 + dy],
                [500 + dx + end, 350 + dy + 2], [500 + dx + 4, 350 + dy + 7],
            ], dtype=np.int32),
            (50, 200, 230),
        )
    encoded, buffer = cv2.imencode(".png", image)
    assert encoded
    path = tmp_path / "frame.png"
    path.write_bytes(buffer.tobytes())

    def unexpected_use(*args, **kwargs):
        pytest.fail("Offline frame inspection must not attach or open the database")

    monkeypatch.setattr(cli, "sync_playwright", unexpected_use)
    monkeypatch.setattr(cli, "open_database", unexpected_use)

    assert cli.main([
        "inspect-frame", str(path), "--lane-edges", "257", "320", "386", "455"
    ]) == 0
    output = json.loads(capsys.readouterr().out)

    assert output["image_size"] == {"width": 1199, "height": 490}
    assert output["lane_edges_px"] == [257, 320, 386, 455]
    assert [(item["kind"], item["lane"]) for item in output["candidates"]] == [
        ("possible_cone", 1),
        ("possible_surge_strip_segment", 3),
        ("possible_barrier", 2),
    ]
    assert output["capture_age_ms"] is None
    assert "other cars" in output["unimplemented_observations"]
    assert "complete barrier recognition" in output["unimplemented_observations"]
    assert "not" in output["warning"].lower()


@pytest.mark.parametrize("content", [None, b"", b"not an image"])
def test_inspect_frame_reports_unreadable_or_invalid_image(capsys, tmp_path, content):
    path = tmp_path / "frame.png"
    if content is not None:
        path.write_bytes(content)

    assert cli.main([
        "inspect-frame", str(path), "--lane-edges", "0", "1", "2", "3"
    ]) == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "frame" in output.err.lower()


def test_inspect_frame_rejects_invalid_lane_edges(capsys, tmp_path):
    encoded, buffer = cv2.imencode(".png", np.zeros((20, 20, 3), dtype=np.uint8))
    assert encoded
    path = tmp_path / "frame.png"
    path.write_bytes(buffer.tobytes())

    assert cli.main([
        "inspect-frame", str(path), "--lane-edges", "0", "10", "5", "20"
    ]) == 2
    assert "lane" in capsys.readouterr().err.lower()


def test_inspect_frame_empty_candidates_do_not_imply_a_clear_lane(capsys, tmp_path):
    encoded, buffer = cv2.imencode(".png", np.zeros((490, 1199, 3), dtype=np.uint8))
    assert encoded
    path = tmp_path / "frame.png"
    path.write_bytes(buffer.tobytes())

    assert cli.main([
        "inspect-frame", str(path), "--lane-edges", "257", "320", "386", "455"
    ]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["candidates"] == []
    assert "clear" in output["warning"].lower()
