from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"


@pytest.fixture(autouse=True)
def app_folder(monkeypatch):
    monkeypatch.syspath_prepend(str(APP))


def field(page, label):
    return next(box for box in page.number_input if box.label == label)


def test_situations_that_are_already_decided():
    page = AppTest.from_file(str(APP / "pages" / "2_Custom_Prediction.py"), default_timeout=60).run()
    assert not page.exception
    field(page, "Runs scored").set_value(180).run()
    assert page.metric[0].value == "100%"
    field(page, "Runs scored").set_value(100)
    field(page, "Wickets lost").set_value(10).run()
    assert page.metric[0].value == "0%"


def test_easier_chases_have_higher_chances():
    page = AppTest.from_file(str(APP / "pages" / "2_Custom_Prediction.py"), default_timeout=60).run()

    def chance(runs):
        field(page, "Runs scored").set_value(runs).run()
        return int(page.metric[0].value.rstrip("%"))

    assert chance(110) < chance(140) < chance(170)
