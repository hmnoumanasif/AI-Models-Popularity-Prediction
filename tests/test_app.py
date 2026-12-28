"""Tests of the interface and of the data collection. No internet is needed."""
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from src import data_collection, pipeline
from src.ui.palette import TOKENS
from src.ui.plots import bar_chart

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["Overview", "ETL Pipeline", "Optimization", "Training", "Prediction", "About"]


class FakeHub:
    """Returns two overlapping rankings, like the real Hugging Face Hub."""
    def __init__(self, token=None, **kwargs):
        pass

    def list_models(self, sort, limit, full):
        start = 0 if sort == "downloads" else limit // 2
        return [SimpleNamespace(id=f"user/model-{i}") for i in range(start, start + limit)]


@pytest.mark.parametrize("limit", [100, 250, 1000])
def test_user_gets_exactly_the_number_of_models_asked_for(monkeypatch, limit):
    monkeypatch.setattr(data_collection, "HfApi", FakeHub)
    models = data_collection.collect_models(limit)
    assert len(models) == limit and models["model_id"].is_unique


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_every_page_opens_in_both_themes(page, theme):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.query_params["theme"] = theme
    app.session_state["page"] = page
    app.run()
    assert not app.exception and app.title[0].value == page
    assert [b.label for b in app.sidebar.button][:6] == PAGES
    assert not any("token" in box.label.lower() for box in app.text_input)      # no API key is asked for


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_bars_are_green(mode):
    assert bar_chart(["a"], [1], "x", mode).data[0].marker.color == TOKENS[mode]["accent"]


def test_mlflow_paths_follow_the_project_folder(tmp_path):
    database = tmp_path / "mlflow.db"
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE experiments (artifact_location TEXT)")
    connection.execute("CREATE TABLE runs (artifact_uri TEXT)")
    connection.execute("CREATE TABLE logged_models (artifact_location TEXT)")
    connection.execute("INSERT INTO experiments VALUES ('file:C:/Old Folder/mlruns/1')")
    connection.commit()
    connection.close()
    pipeline.fix_moved_mlflow_paths(database)
    connection = sqlite3.connect(database)
    saved = connection.execute("SELECT artifact_location FROM experiments").fetchone()[0]
    connection.close()
    assert saved == pipeline.ROOT.as_uri() + "/mlruns/1"
