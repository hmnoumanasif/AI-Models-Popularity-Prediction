# AI Models Popularity Prediction
**A Deep Learning Project** (Hugging Face Hub, PyTorch, Optuna, MLflow, Streamlit)

## 1. Project description

**What it does.** AI Models Popularity Prediction collects public model metadata from the Hugging Face Hub, cleans it (pandas), saves it as JSON
and CSV, and trains one PyTorch network with two outputs. A Streamlit app runs every step and shows the results.

| Output | Classes | Label built from |
|---|---|---|
| Current popularity | Unpopular, Moderately Popular  , Popular | Average of the download and like percentiles |
| Future potential | Low, Moderate, High Potential | (log downloads + log likes) / √(model age in days) | 

**Dataset (why it fits).** Real, public, frequently    changing and in need of cleaning.

| Source | Content | Key needed |
|---|---|---|
| Hugging Face Hub API (`list_models`) | Model id, author, downloads (30 days), likes, dates, task, library, tags | No (`HF_TOKEN` is optional) |

**Where the data is saved.** Raw snapshots go to `data/raw/models_<timestamp>.json` and the clean table to
`data/processed/models_latest.csv`. Training runs are recorded in `mlflow.db`, and the final model, preprocessor
and results are saved in `artifacts/`.

**App pages.**

| Page | What it does |
|---|---|
| Overview | Key numbers, models by task, top authors, table of models |
| ETL Pipeline | Cleaned data, raw snapshots and the ETL steps |
| Optimization | Optuna searches for the best hyperparameters |
| Training | Trains the final model; test scores, baseline, class distribution, confusion matrices |
| Prediction | Search and classify models, download the results as CSV |
| About | Purpose, usage, tools and limits |

## 2. How the pipeline works

```text
 Hugging Face Hub API
      |  1. EXTRACT    src/data_collection.py   downloads and likes rankings in turn, no repeats
      v
      |  2. TRANSFORM  src/etl.py               types, missing values, duplicates, model age, tags
      v
      |  3. LOAD       src/etl.py               raw JSON + clean CSV
      v
      |  4. PREPARE    src/pipeline.py          split first, then labels and preprocessing
      v
      |  5. OPTIMIZE   src/pipeline.py          Optuna, lowest validation loss
      v
      |  6. TRAIN      src/pipeline.py          final model, test evaluation, MLflow
      v
 PREDICT -> Streamlit pages (app.py, src/pages.py)
```

**Cleaning rules.**
- Missing or invalid downloads and likes become 0. Negative values are set to 0.
- A missing author, task or library becomes `unknown`.
- Tags are joined into one text field.
- Duplicate model ids are removed (first one kept).

**Modelling rules.**
- The data is split into train (64%), validation (16%) and test (20%) sets **before** anything is learned.
- Class boundaries and preprocessing are learned from the training data only.
- **Downloads and likes are never input features.** They are used only to make the labels.
- Inputs: model age, days since update, author, task, library and tags (TF-IDF, up to 300 terms).
- The network has two shared hidden layers and one output head for each task.
- Optuna runs 1 to 10 trials (up to 50 epochs, early stopping after 8 epochs without improvement).

## 3. Results

Saved run: 500 models (320 train, 80 validation, 100 test), trained on CPU.

| Output | Accuracy | Macro F1 | Baseline accuracy |
|---|---|---|---|
| Current popularity | 37% | 37% | 33% |
| Future potential | 85% | 83% | 43% |

The baseline always guesses the most common training class.

- **Current popularity is only slightly better than the baseline.** On 100 test models, a 4-point gap is too small
  to show that the metadata predicts popularity.
- **Future potential is largely explained by model age,** which is both an input and part of the label. The
  project notes report that a random forest using only age reaches about 84% on validation data.

Results change when new data is collected.

## 4. Folder structure

```text
app.py                      Streamlit app (layout, sidebar, theme switch)
main.py                     starts the app with Python
predict_from_mlflow.py      loads the latest final model from MLflow and predicts one row
src/
  data_collection.py        extract (Hugging Face Hub)
  etl.py                    transform and load
  dataset.py                features, labels, PyTorch Dataset
  model.py                  the PyTorch network
  device.py                 CPU or GPU selection
  pipeline.py               optimization, training, prediction, MLflow
  pages.py                  the six pages
  ui/                       styles.py, palette.py, plots.py, tables.py, components.py
tests/                      automated tests (no internet needed)
data/raw/                   raw downloads
data/processed/             cleaned CSV
artifacts/                  trained model, preprocessor, metrics, best settings
assets/                     favicon
.streamlit/config.toml      Streamlit base settings
```

## 5. Install and run (Windows PowerShell)

Use Python **3.10 or newer**. Open PowerShell in the folder that contains `app.py`.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```
If activating is blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
Linux/macOS: `python3 -m venv .venv` and `source .venv/bin/activate`.

### How to use the app
1. In the sidebar, choose how many models to collect (100 to 10,000) and press **Fetch live data**.
2. Check the data on **Overview** and **ETL Pipeline**.
3. Run **Optimization**.
4. Run **Training**.
5. Classify models on **Prediction**.

**Reload saved data** reads the last CSV without using the internet.

### Hugging Face token (optional)
1. Copy `.env.example` to a new file named `.env`.
2. Put a **Read** token after `HF_TOKEN=` (from https://huggingface.co/settings/tokens).
3. Restart the app.

Never upload `.env`. It is listed in `.gitignore`.

### Other commands
```powershell
python main.py                                        # start the app
python predict_from_mlflow.py                         # needs a finished training run and the CSV
mlflow ui --backend-store-uri sqlite:///mlflow.db     # view all runs
```

### Tests
```powershell
python -m pip install pytest
python -m pytest -q
```

## 6. Fault tolerance (what happens when something fails)

| Failure | Behaviour |
|---|---|
| No internet, API error or wrong token | Clear message; previously saved data is kept |
| No saved dataset | Pages ask you to press **Fetch live data** |
| Fewer than 30 models | Training stops with a message |
| No optimization result | The **Train final model** button is disabled |
| No trained model | Prediction page asks you to optimize and train first |
| New author, task or library at prediction time | Ignored by the encoder, no crash |
| No tags in the training data | The tag features are left out |
| Project folder moved or copied | Saved MLflow paths are updated to the new folder |

## 7. Extending the project

- **New feature:** create the column in `src/etl.py`, add it to `FEATURE_COLUMNS` in `src/dataset.py`, and add it to
  `make_preprocessor` in `src/pipeline.py`. Then optimize and train again.
- **New page:** write the function in `src/pages.py`, add it to `PAGES` in `app.py`, and update the page list in
  `tests/test_app.py`.

## 8. Streamlit Community Cloud
1. Upload the **contents of the project folder** to a GitHub repository (`app.py` at the top level, no `.env`).
2. https://share.streamlit.io > Create app > choose the repository, main file `app.py`, Python 3.12.
3. Optional: in **Advanced settings > Secrets** add `HF_TOKEN = "your-token"`.

The data and trained model are not committed (`.gitignore`), and the cloud file system is temporary. After a new
deployment, fetch data, optimize and train again.

## 9. Data source and honest limitations
- Data: **Hugging Face Hub** (https://huggingface.co).
- The sample is taken from the most downloaded and most liked models, so it does not represent the whole Hub.
- Classes are relative to the collected data. "Popular" means popular compared with the other collected models.
- Future potential comes from one snapshot. It is not a proven forecast.
- Confidence is the highest class probability. It does not guarantee a correct answer.
- Very small datasets give weaker results.
- Switch between light and dark mode with the button at the top right. The choice is kept in the address
  (`?theme=dark`).

## Contributors

- Muhammad Nouman Asif (@hmnoumanasif)
- Muhammad Nabeel Sohail (@muhammadnabeel-ai)
- Muhammad Sami Ullah (@su9447988-byte)
