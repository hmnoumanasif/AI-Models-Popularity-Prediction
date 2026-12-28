"""Load the latest final model from MLflow and predict one row."""
import joblib
import mlflow
import pandas as pd
import torch

from src.dataset import get_feature_frame
from src.pipeline import CLASS_NAMES, POTENTIAL_NAMES, configure_mlflow

configure_mlflow()
runs = mlflow.search_runs(
    filter_string="tags.mlflow.runName = 'Final Optimized PyTorch Classifier' and status = 'FINISHED'",
    order_by=["start_time DESC"], max_results=1)
run_id = runs.iloc[0]["run_id"]

logged = mlflow.search_logged_models(
    filter_string=f"source_run_id = '{run_id}'", output_format="list")
model = mlflow.pytorch.load_model(logged[0].model_uri, map_location="cpu")
model.eval()
prep = joblib.load(mlflow.artifacts.download_artifacts(
    run_id=run_id, artifact_path="preprocessor.joblib"))

row = pd.read_csv("data/processed/models_latest.csv").head(1)
x = torch.as_tensor(prep.transform(get_feature_frame(row)), dtype=torch.float32)
with torch.no_grad():
    current, potential = model(x)

print("Run:", run_id)
print("Model:", row["model_id"].iloc[0])
print("Current popularity:", CLASS_NAMES[current.argmax(1).item()])
print("Future potential:", POTENTIAL_NAMES[potential.argmax(1).item()])