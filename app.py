"""Streamlit app. Start it with:  streamlit run app.py"""
import logging
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src import pages
from src.data_collection import collect_models
from src.etl import PROCESSED_DIR, save_etl, transform_models
from src.ui import components as ui
from src.ui.styles import build_css

load_dotenv(Path(__file__).parent / ".env")      # optional HF_TOKEN
log = logging.getLogger(__name__)

APP_NAME = "AI Models Popularity Predictor"
FAVICON = Path(__file__).parent / "assets" / "favicon.png"
DATA_PATH = PROCESSED_DIR / "models_latest.csv"

st.set_page_config(page_title=APP_NAME, page_icon=str(FAVICON), layout="wide", initial_sidebar_state="expanded")

# Page name -> (function that draws it, one-line description)
PAGES = {
    "Overview": (pages.page_overview, "Key numbers and the main picture of the collected models."),
    "ETL Pipeline": (pages.page_etl, "How the data was collected, cleaned and saved."),
    "Optimization": (pages.page_optimization, "Find the best settings for the neural network."),
    "Training": (pages.page_training, "Train the final model and see how well it does."),
    "Prediction": (pages.page_prediction, "Classify models by current popularity and future potential."),
    "About": (pages.page_about, "What the project does, how to use it, and its limits."),
}


# ------------------------------------------------------------ state / callbacks
def open_page(name):
    st.session_state["page"] = name


def flip_theme():
    """The choice is also kept in the address (?theme=dark), so a reload keeps it."""
    st.session_state["theme"] = "light" if st.session_state["theme"] == "dark" else "dark"
    st.query_params["theme"] = st.session_state["theme"]


if "theme" not in st.session_state:
    st.session_state["theme"] = "dark" if st.query_params.get("theme") == "dark" else "light"
mode = st.session_state["theme"]
page = st.session_state.setdefault("page", "Overview")
st.session_state["_cards"] = 0          # numbers the cards of one page (see components.section)


# --------------------------------------------------------------------- data
def load_data():
    """The dataset of this session, or the last saved one."""
    if "dataset_frame" not in st.session_state:
        try:
            frame = pd.read_csv(DATA_PATH)
            frame["tags_text"] = frame["tags_text"].fillna("")
        except (OSError, ValueError, KeyError):
            return pd.DataFrame()
        st.session_state["dataset_frame"] = frame
    return st.session_state["dataset_frame"]


def fetch_data(limit):
    """Extract, transform and load `limit` models from the Hugging Face Hub."""
    raw = collect_models(limit)
    save_etl(raw, transform_models(raw))
    forget_loaded_data()


def forget_loaded_data():
    st.session_state.pop("dataset_frame", None)
    st.session_state.pop("latest_predictions", None)


st.markdown(build_css(mode), unsafe_allow_html=True)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown(ui.brand_html(), unsafe_allow_html=True)
    st.markdown(ui.label_html("Views"), unsafe_allow_html=True)
    with st.container(key="nav"):
        for name in PAGES:
            st.button(name, key=f"nav_{name}", type="primary" if name == page else "secondary",
                      width="stretch", on_click=open_page, args=(name,))

    st.markdown('<div class="side-rule"></div>' + ui.label_html("Data controls"), unsafe_allow_html=True)
    limit = st.number_input("Models to collect", min_value=100, max_value=10000, value=1000, step=100)
    fetch_clicked = st.button("Fetch live data", type="primary", width="stretch",
                              help="Download this many models from the Hugging Face Hub")
    if st.button("Reload saved data", width="stretch", help="Use the last saved file, no internet needed"):
        forget_loaded_data()
        st.rerun()

if fetch_clicked:
    pages.run_long_task(f"Collecting {int(limit):,} models from Hugging Face...", lambda: fetch_data(int(limit)),
                        "Data updated from Hugging Face. The number of models is shown above.")

# ------------------------------------------------------------------- header
data = load_data()
metrics = pages.load_json(pages.METRICS_PATH)
draw_page, description = PAGES[page]

with st.container(key="topbar"):
    left, right = st.columns([8, 1])
    left.markdown(f'<div class="eyebrow">Popularity Predictor / {page}</div>', unsafe_allow_html=True)
    switch_text = "Switch to light mode" if mode == "dark" else "Switch to dark mode"
    right.button(switch_text, key="theme_switch", on_click=flip_theme, help=switch_text)

st.title(page, anchor=False)
badges = [ui.pill_html("ok", "Model trained") if pages.model_ready() else ui.pill_html("bad", "Model not trained")]
if not data.empty:
    badges.append(ui.chip_html("Data from (UTC)", str(data["snapshot_at"].iloc[0])[:16].replace("T", " ")))
    badges.append(ui.chip_html("Models", f"{len(data):,}"))
ui.hero_details(description, badges)

if "flash" in st.session_state:
    kind, text = st.session_state.pop("flash")
    (st.success if kind == "success" else st.error)(text)

# ---------------------------------------------------------------- the page
draw_page(data, metrics, mode)
