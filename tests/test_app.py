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
    assert any('class="steps"' in m.value for m in at.markdown), "care checklist missing"
    assert any("Out of 100 patients with this score" in m.value for m in at.markdown)


def test_discharge_list_ranks_the_sample():
    at = page("discharge_list").run()
    assert not at.exception
    table = at.dataframe[0].value
    assert len(table) == 25
    assert table["Risk"].is_monotonic_decreasing


def test_about_page_shows_test_results():
    at = page("about").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    for heading in ("Is it better than simple rules?", "Do the percentages mean what they say?",
                    "Who does it miss?", "Does it work as well for everyone?"):
        assert any(h.value == heading for h in at.subheader), heading
    assert "95% range" in text


def test_new_model_file_replaces_the_cached_model(monkeypatch):
    """A running app must not keep serving a model from before a redeploy."""
    import sys
    sys.path.insert(0, str(ROOT))
    import app

    calls = []
    monkeypatch.setattr(app.ReadmitModel, "load", classmethod(lambda cls: calls.append(1) or object()))
    times = iter([100.0, 100.0, 200.0])
    monkeypatch.setattr(app, "MODEL_PATH", type("P", (), {"stat": lambda self: type("S", (), {"st_mtime": next(times)})()})())
    app._load_model.clear()

    first = app.load_model()
    assert app.load_model() is first          # same file: cached
    assert app.load_model() is not first      # new file: reloaded
    assert len(calls) == 2
    app._load_model.clear()
