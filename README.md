# AI Models Popularity Predictor

A Streamlit app that collects public model information from the Hugging Face Hub and trains one PyTorch network with two outputs:

1. **Current popularity:** Unpopular, Moderately Popular, Popular
2. **Future potential:** Low, Moderate, High

Data comes from the Hugging Face Hub API. Public data needs no API key, so `HF_TOKEN` in the `.env` file is optional and can stay empty. `.env.example` is the same file without a value, safe to upload to GitHub; never upload `.env` itself.

## Run

```
pip install -r requirements.txt
streamlit run app.py
```

## Pages

| Page | What it does |
| --- | --- |
| Overview | Key numbers, charts and the collected models |
| ETL Pipeline | Cleaned data, raw snapshots and the ETL steps |
| Optimization | Optuna searches for the best hyperparameters |
| Training | Trains the final model with those settings and shows the test results |
| Prediction | Classifies the selected models; results can be downloaded as CSV |
| About | Purpose, usage, tools and limits |

"Fetch live data" in the sidebar collects exactly the number of models entered above it. The switch at the top right changes between light and dark mode.

## How it works

- Data is split into train, validation and test sets first. Class boundaries and preprocessing are learned from the training data only.
- Downloads and likes are used only to make the labels. They are never input features.
- Optuna minimises the validation loss. The test set is used once, after the final training.
- Every optimization and training run is saved in `mlflow.db`. To view the runs: `mlflow ui --backend-store-uri sqlite:///mlflow.db`

## Limits

- Future potential is derived from downloads, likes and model age, so it is largely explained by age. A random forest using only model age reaches about 84% on validation data, so treat this head as a demonstration, not a forecast.
- Classes are relative to the collected data, so results change when the data changes. Very small datasets give weaker results.

## Structure

```
app.py                  layout, sidebar, theme switch
src/pages.py            the six pages
src/data_collection.py  extract (Hugging Face Hub)
src/etl.py              transform and load
src/dataset.py          features and labels
src/model.py            the PyTorch network
src/pipeline.py         optimization, training, prediction, MLflow
src/ui/                 colours, CSS, charts, tables, small HTML parts
tests/                  automatic tests (pip install pytest, then: python -m pytest)
```
