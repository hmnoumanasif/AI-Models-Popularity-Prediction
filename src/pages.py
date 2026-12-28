"""The six pages of the app. Each page is one function: page(data, metrics, mode).

The pages only show things and call the functions of the machine-learning code
(src/pipeline.py). They do not contain any training or ETL logic themselves."""
import json
import logging

import pandas as pd
import streamlit as st

from src.etl import RAW_DIR
from src.pipeline import (ARTIFACTS, CLASS_NAMES, POTENTIAL_NAMES, class_distribution,
                          optimize_model, predict_dataframe, train_model)
from src.ui.components import facts, kpis, loader_html, section, subhead
from src.ui.plots import show_bars, show_confusion
from src.ui.tables import data_table

log = logging.getLogger(__name__)
CC = st.column_config

MODEL_PATH = ARTIFACTS / "popularity_classifier.pt"
PREPROCESSOR_PATH = ARTIFACTS / "preprocessor.joblib"
METRICS_PATH = ARTIFACTS / "metrics.json"
BEST_PARAMS_PATH = ARTIFACTS / "best_params.json"

PARAM_NAMES = {"hidden_1": "Neurons in hidden layer 1", "hidden_2": "Neurons in hidden layer 2",
               "dropout": "Dropout", "lr": "Learning rate", "batch_size": "Batch size",
               "epochs": "Maximum epochs", "patience": "Early-stopping patience"}
NO_DATA = "No dataset is loaded yet. Press **Fetch live data** in the sidebar."


# ----------------------------------------------------------------- helpers
def load_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def model_ready():
    return MODEL_PATH.exists() and PREPROCESSOR_PATH.exists()


def complete_rows(data):
    """Rows for the tables: only models whose author, task and library are all listed."""
    return data[(data[["author", "pipeline_tag", "library_name"]] != "unknown").all(axis=1)]


def percent(value):
    return f"{value:.1%}" if isinstance(value, (int, float)) else "n/a"


def known(series):
    """Only the filled values ("unknown" is what the ETL writes for a missing one)."""
    return series[series != "unknown"]


@st.cache_data(show_spinner=False)
def cached_class_distribution(data):
    """Rebuilt only when the loaded data changes, so the page does not repeat the work on every click."""
    return class_distribution(data)


def params_table(params):
    rows = [(label, f"{params[key]:.4g}") for key, label in PARAM_NAMES.items() if key in params]
    data_table(pd.DataFrame(rows, columns=["Hyperparameter", "Value"]))


def run_long_task(message, task, done_message):
    """Show the loader, run the task, then reload the page with a result message."""
    slot = st.empty()
    slot.markdown(loader_html(message), unsafe_allow_html=True)
    try:
        task()
        st.session_state["flash"] = ("success", done_message)
    except Exception as error:
        log.exception("Task failed: %s", message)
        st.session_state["flash"] = ("error", f"This step failed: {error}")
    slot.empty()
    st.rerun()


# ---------------------------------------------------------------- Overview
def page_overview(data, metrics, mode):
    if data.empty:
        st.info(NO_DATA)
        return
    authors, tasks, libraries = known(data["author"]), known(data["pipeline_tag"]), known(data["library_name"])
    current = metrics.get("current_popularity", {})
    potential = metrics.get("future_potential_proxy", {})
    kpis([("Models", f"{len(data):,}"), ("Authors", f"{authors.nunique():,}"),
          ("Tasks", f"{tasks.nunique():,}"), ("Libraries", f"{libraries.nunique():,}"),
          ("Median downloads (30d)", f"{data['downloads_30d'].median():,.0f}"),
          ("Median likes", f"{data['likes'].median():,.0f}"),
          ("Popularity accuracy", percent(current.get("accuracy"))),
          ("Potential accuracy", percent(potential.get("accuracy")))])

    most_downloaded = data.loc[data["downloads_30d"].idxmax()]
    most_liked = data.loc[data["likes"].idxmax()]
    sentences = [
        f"{most_downloaded['model_id']} has the most downloads: {most_downloaded['downloads_30d']:,.0f} in 30 days.",
        f"{most_liked['model_id']} has the most likes: {most_liked['likes']:,.0f}.",
    ]
    if not authors.empty:
        counts = authors.value_counts()
        sentences.insert(0, f"{counts.index[0]} has the most models in this dataset: "
                            f"{counts.iloc[0]} of {len(data):,} ({counts.iloc[0] / len(data):.0%}).")
    facts(sentences)

    left, right = st.columns(2)
    with left, section("Models by task", "What are most of these models used for?"):
        counts = tasks.value_counts().head(8)
        show_bars(counts.index, counts, "Number of models", mode)
    with right, section("Top authors", "Who publishes the most models?"):
        counts = authors.value_counts().head(8)
        show_bars(counts.index, counts, "Number of models", mode)

    subhead("Collected models", "100 models with full details. Click a column header to sort.")
    data_table(complete_rows(data)[["model_id", "author", "pipeline_tag", "library_name", "downloads_30d", "likes"]].head(100), {
        "model_id": "Model", "author": "Author", "pipeline_tag": "Task", "library_name": "Library",
        "downloads_30d": CC.NumberColumn("Downloads (30d)", format="localized"),
        "likes": CC.NumberColumn("Likes", format="localized")})


# ------------------------------------------------------------ ETL Pipeline
def page_etl(data, metrics, mode):
    if data.empty:
        st.info(NO_DATA)
    else:
        raw_files = sorted(RAW_DIR.glob("models_*.json"), reverse=True)
        kpis([("Rows loaded", f"{len(data):,}"), ("Columns", len(data.columns)),
              ("Duplicate models", f"{data['model_id'].duplicated().sum():,}"),
              ("Raw snapshots saved", len(raw_files))])

        subhead("Cleaned dataset", "100 models with full details, after the transform step")
        data_table(complete_rows(data)[["model_id", "model_age_days", "days_since_update", "pipeline_tag", "library_name",
                         "tags_text"]].head(100), {
            "model_id": "Model", "model_age_days": CC.NumberColumn("Age (days)", format="%.0f"),
            "days_since_update": CC.NumberColumn("Days since update", format="%.0f"),
            "pipeline_tag": "Task", "library_name": "Library", "tags_text": "Tags"})

        if raw_files:
            subhead("Raw snapshots", "Saved in data/raw, newest first")
            data_table(pd.DataFrame([{"File": f.name, "Size (KB)": round(f.stat().st_size / 1024)}
                                     for f in raw_files]))

    with section("The three ETL steps", "What happens when you press Fetch live data?"):
        st.markdown(
            "1. **Extract** - download public model information from the Hugging Face Hub, "
            "half from the most downloaded and half from the most liked models.\n"
            "2. **Transform** - fix the data types, clean the text, remove duplicates, and calculate "
            "the model age and the days since the last update.\n"
            "3. **Load** - save the raw data as JSON in `data/raw` and the clean table as "
            "`data/processed/models_latest.csv`.")


# ------------------------------------------------------------ Optimization
def page_optimization(data, metrics, mode):
    if data.empty:
        st.info(NO_DATA)
        return
    with section("Search for the best settings", "Optuna trains one temporary network per trial."):
        trials = st.number_input("Number of Optuna trials", min_value=1, max_value=10, value=10, step=1)
        st.caption("More trials take longer but try more combinations. The test data is never used here.")
        start = st.button("Run optimization", type="primary")
    if start:
        run_long_task(f"Running {int(trials)} Optuna trials. This can take a few minutes...",
                      lambda: optimize_model(data, int(trials)),
                      "Optimization finished. Next, open Training and train the final model.")

    result = load_json(BEST_PARAMS_PATH)
    if not result:
        st.info("No optimization has been run yet.")
        return
    kpis([("Trials completed", result.get("trials_completed", "n/a")),
          ("Best validation loss", f"{result['best_validation_loss']:.4f}")], columns=2)
    subhead("Best hyperparameters", "The combination with the lowest validation loss")
    params_table(result["best_params"])
    if result.get("trials"):
        subhead("All trials", "Every combination Optuna tried, best first")
        data_table(pd.DataFrame(result["trials"]).sort_values("val_loss"))


# ---------------------------------------------------------------- Training
def page_training(data, metrics, mode):
    if data.empty:
        st.info(NO_DATA)
        return
    best_params = load_json(BEST_PARAMS_PATH).get("best_params")
    with section("Train the final model", "Uses the best settings found on the Optimization page."):
        st.caption(f"The loaded dataset has {len(data):,} models. The run is recorded in MLflow.")
        start = st.button("Train final model", type="primary", disabled=not best_params)
    if not best_params:
        st.warning("Run **Optimization** first. Training needs its best settings.")
    if start:
        def task():
            train_model(data)
            st.session_state.pop("latest_predictions", None)
        run_long_task("Training the PyTorch model...", task, "Training finished. The new results are shown below.")

    if not metrics:
        st.info("No trained model yet.")
        return
    if best_params and best_params != metrics.get("best_params"):
        st.warning("Newer optimization settings are available. Train again to use them.")

    current, potential = metrics["current_popularity"], metrics["future_potential_proxy"]
    kpis([("Popularity accuracy", percent(current["accuracy"])), ("Popularity macro F1", percent(current["f1_macro"])),
          ("Potential accuracy", percent(potential["accuracy"])), ("Potential macro F1", percent(potential["f1_macro"]))])

    names = ["Accuracy", "Precision", "Recall", "Macro F1"]
    keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    left, right = st.columns(2)
    with left, section("Current popularity", "How good is this prediction on unseen test models?"):
        show_bars(names, [current[k] for k in keys], "Score", mode, percent=True)
    with right, section("Future potential", "How good is this prediction on unseen test models?"):
        show_bars(names, [potential[k] for k in keys], "Score", mode, percent=True)

    baseline = metrics.get("baselines", {})
    subhead("Compared with a simple guess", "The baseline always answers with the most common class")
    data_table(pd.DataFrame([
        {"Prediction": label, "Our model": percent(metrics[key]["accuracy"]),
         "Baseline": percent(baseline.get(key, {}).get("accuracy"))}
        for label, key in [("Current popularity", "current_popularity"),
                           ("Future potential", "future_potential_proxy")]]))

    with section("Class distribution", "How many training models are in each class?"):
        try:
            distribution = cached_class_distribution(data)
        except ValueError as error:
            st.info(str(error))
        else:
            left, right = st.columns(2)
            for column, title, key in [(left, "Current popularity", "current"),
                                       (right, "Future potential", "potential")]:
                frame = distribution[key]
                with column:
                    subhead(title)
                    data_table(pd.DataFrame({"Class": frame["Class"], "Models": frame["Models"],
                                             "Share": frame["Share"].map(percent)}))
                    show_bars(frame["Class"], frame["Models"], "Models", mode)
            st.markdown(
                "The three classes are almost equal, about one third each. The boundaries were set at the "
                "1/3 and 2/3 points of the training data, so the classes are balanced by design.\n\n"
                "A baseline that always guesses one class is therefore right about one time in three. "
                "This is why the baseline is low, and why a model must do better than one in three to be useful.\n\n"
                "Macro F1 gives every class the same weight. If a model ignores one class, its Macro F1 falls "
                "even when its plain accuracy looks fine.")

    with section("Confusion matrix", "Which classes does the model mix up on the test set?"):
        left, right = st.columns(2)
        with left:
            subhead("Current popularity")
            show_confusion(current["confusion_matrix"], CLASS_NAMES, mode)
        with right:
            subhead("Future potential")
            show_confusion(potential["confusion_matrix"], POTENTIAL_NAMES, mode)
        st.markdown(
             "Rows are the real class, columns are the class the network predicted. Correct answers are on the "
            "diagonal, from top left to bottom right.\n\n"
            "Many mistakes are between neighbouring classes. The middle class is the hardest to predict, "
            "because it sits between the two others and shares features with both.")

    with section("Why is popularity accuracy low?", "What the model can and cannot see"):
        st.markdown(
            "- The network sees only metadata: model age, days since update, author, task, library and tags.\n"
            "- It never sees downloads or likes, because the labels are built from those numbers.\n"
            "- Popularity also depends on things that are not in the data: marketing, timing, and whether a "
            "large company promotes a model.\n"
            "- The model still beats the simple guess. A result well above one in three, on models the network "
            "has never seen, shows that the metadata carries real information.")

    left, right = st.columns(2)
    with left:
        subhead("Data split")
        sizes = metrics.get("split_sizes", {})
        data_table(pd.DataFrame([{"Part": name.capitalize(), "Models": size} for name, size in sizes.items()]))
    with right:
        subhead("Saved files")
        files = {"Trained model": MODEL_PATH, "Preprocessor": PREPROCESSOR_PATH, "Test results": METRICS_PATH}
        data_table(pd.DataFrame([{"File": name, "Status": "Available" if path.exists() else "Missing"}
                                 for name, path in files.items()]))


# -------------------------------------------------------------- Prediction
def page_prediction(data, metrics, mode):
    if data.empty:
        st.info(NO_DATA)
        return
    if not model_ready():
        st.warning("There is no trained model yet. Run **Optimization**, then **Training**.")
        return

    with section("Choose models", "Which models do you want to classify?"):
        search = st.text_input("Find a model", placeholder="Search by model name or author")
        options = data["model_id"].tolist()
        if search:
            options = data.loc[data["model_id"].str.contains(search, case=False, regex=False), "model_id"].tolist()
        if not options:
            st.info("No model matches this search.")
        selected = st.multiselect("Models to classify", options, default=options[:10])
        start = st.button("Run prediction", type="primary", disabled=not selected)
    if start:
        try:
            subset = data[data["model_id"].isin(selected)].copy()
            with st.spinner("Classifying the selected models..."):
                st.session_state["latest_predictions"] = subset.merge(predict_dataframe(subset), on="model_id")
        except Exception as error:
            log.exception("Prediction failed")
            st.error(f"Prediction failed: {error}")

    result = st.session_state.get("latest_predictions")
    if result is None:
        return
    kpis([("Models classified", f"{len(result):,}"),
          ("Predicted popular", f"{(result['current_prediction'] == 'Popular').sum():,}"),
          ("Predicted high potential", f"{(result['potential_prediction'] == 'High Potential').sum():,}")], columns=3)
    subhead("Prediction results")
    columns = ["model_id", "current_prediction", "current_confidence", "potential_prediction", "potential_confidence"]
    table = result[columns].copy()
    for column in ["current_confidence", "potential_confidence"]:
        table[column] = table[column] * 100
    data_table(table, {
        "model_id": "Model", "current_prediction": "Current popularity",
        "current_confidence": CC.NumberColumn("Confidence", format="%.1f%%"),
        "potential_prediction": "Future potential",
        "potential_confidence": CC.NumberColumn("Confidence ", format="%.1f%%")})
    st.caption("Confidence is the highest class probability of the network. It does not guarantee a correct answer.")
    st.download_button("Download results (CSV)", result[columns].to_csv(index=False),
                       "ai_models_popularity_predictions.csv", "text/csv")


# ------------------------------------------------------------------- About
def page_about(data, metrics, mode):
    with section("What this project does"):
        st.markdown(
            "This app collects public information about AI models from the Hugging Face Hub and trains one "
            "PyTorch network that gives two answers for every model:\n\n"
            "- **Current popularity:** Unpopular, Moderately Popular or Popular\n"
            "- **Future potential:** Low, Moderate or High")
    with section("How to use it"):
        st.markdown(
            "1. Choose how many models to collect in the sidebar and press **Fetch live data**.\n"
            "2. Check the data on **Overview** and **ETL Pipeline**.\n"
            "3. Run **Optimization** to find the best settings.\n"
            "4. Run **Training** to build the final model and see its test results.\n"
            "5. Classify models on **Prediction**.")
    with section("Tools used"):
        data_table(pd.DataFrame([
            ("Hugging Face Hub", "Source of the model data"), ("Pandas and NumPy", "Cleaning and features"),
            ("scikit-learn", "Preprocessing and test scores"), ("PyTorch", "The neural network"),
            ("Optuna", "Search for the best hyperparameters"), ("MLflow", "Record of every training run"),
            ("Streamlit and Plotly", "This interface and its charts")], columns=["Tool", "Used for"]))
    with section("Limits to keep in mind"):
        st.markdown(
            "- Future potential is an estimate from one snapshot (popularity compared with model age). "
            "It is not a proven forecast. It is largely explained by model age: a random forest using only model age "
            "reaches about 84% on validation data, so treat this head as a demonstration, not a forecast.\n"
            "- Downloads and likes are used only to make the labels. They are never given to the network as "
            "input, because that would give away the answer.\n"
            "- The classes are relative to the collected data, so results change when the data changes.")
