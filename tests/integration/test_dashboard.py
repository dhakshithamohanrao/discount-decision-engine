from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[2] / "app" / "dashboard.py")
PAGES = ["plan", "compare", "why", "test_design"]


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setenv("ENGINE_DEMO_CUSTOMERS", "20000")
    monkeypatch.setenv("ENGINE_DB", str(tmp_path / "plans.db"))
    monkeypatch.syspath_prepend(str(Path(APP).parent))
    test = AppTest.from_file(APP, default_timeout=120)
    return test.run()


def _text(app):
    return " ".join(e.value for e in [*app.markdown, *app.success, *app.warning, *app.caption])


def test_every_page_opens_and_names_its_data_layer(app):
    for page in PAGES:
        app.switch_page(f"app_pages/{page}.py").run()
        assert not app.exception, page
        assert "simulated" in _text(app).lower()


def test_every_page_opens_with_an_empty_plan(app):
    app.slider(key="budget").set_value(0).run()
    assert "Send nothing" in str(app.warning[0]) or "No customer" in app.warning[0].value
    for page in PAGES:
        app.switch_page(f"app_pages/{page}.py").run()
        assert not app.exception, page


def test_export_appears_only_after_approval(app):
    assert not app.get("download_button")
    app.button[0].click().run()
    assert app.error and not app.get("download_button")  # no name, no approval
    app.text_input[0].set_value("Kim Example")
    app.button[0].click().run()
    assert not app.exception
    assert "Kim Example" in _text(app)
    assert app.get("download_button")
    app.slider(key="budget").set_value(1_000).run()  # another plan needs its own approval
    assert not app.get("download_button")


def test_the_model_switch_changes_the_plan(app):
    before = app.metric[2].value
    app.segmented_control(key="approach").set_value("profit_trained").run()
    for page in ("plan", "why"):
        app.switch_page(f"app_pages/{page}.py").run()
        assert not app.exception, page
    app.switch_page("app_pages/plan.py").run()
    assert app.metric[2].value != before
