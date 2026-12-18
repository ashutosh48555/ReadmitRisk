import os

from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def page(name: str) -> AppTest:
    script = f"import sys; sys.path.insert(0, {ROOT!r}); import app; app.{name}()"
    return AppTest.from_string(script, default_timeout=60)


def test_one_patient_page_scores_a_patient():
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=60).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert any("chance of coming back" in m.value for m in at.markdown)
    assert at.checkbox, "the care checklist should be shown"


def test_discharge_list_ranks_the_sample():
    at = page("discharge_list").run()
    assert not at.exception
    table = at.dataframe[0].value
    assert len(table) == 25
    assert table["Risk"].is_monotonic_decreasing


def test_about_page_shows_test_results():
    at = page("about").run()
    assert not at.exception
    assert len(at.metric) == 3
