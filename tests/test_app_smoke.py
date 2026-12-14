from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def test_streamlit_app_boots_cleanly_on_dashboard():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception
    assert any("Dashboard" in h.value for h in at.header)


def test_streamlit_app_navigates_sections_and_runs_demo_optimization(tmp_path, monkeypatch):
    import services.history as history_service
    import services.pipeline as pipeline_service

    tmp_results = tmp_path / "results"
    monkeypatch.setattr(pipeline_service, "DEFAULT_RESULTS_DIR", tmp_results)
    monkeypatch.setattr(history_service, "DEFAULT_RESULTS_DIR", tmp_results)
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    # Navigate to Optimize section and click Run Multi-Objective Optimization on default demo protein
    at.sidebar.radio[0].set_value("Optimize (Input & Settings)").run()
    assert not at.exception
    run_buttons = [b for b in at.button if "Run Multi-Objective Optimization" in b.label]
    assert run_buttons
    run_buttons[0].click().run()
    assert not at.exception
    assert at.session_state["last_result"] is not None
    assert at.session_state["last_result"].ok

    for section in (
        "Optimization Results",
        "Candidate Comparison",
        "ML Status",
        "Benchmarking",
        "History",
        "Export",
    ):
        at.sidebar.radio[0].set_value(section).run()
        assert not at.exception, f"Section {section!r} raised exception: {at.exception}"
