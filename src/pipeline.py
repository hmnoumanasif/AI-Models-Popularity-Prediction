"""Leakage-aware training, Optuna optimization, evaluation and inference."""
from pathlib import Path
import json
import random
import sqlite3
import joblib
import mlflow
import mlflow.pytorch
import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.dataset import (FEATURE_COLUMNS, get_feature_frame, popularity_signals, PopularityDataset,
                         percentile_against_training, fit_class_boundaries, apply_class_boundaries)
from src.device import device
from src.model import PopularityClassifier
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
CLASS_NAMES = ["Unpopular", "Moderately Popular", "Popular"]
POTENTIAL_NAMES = ["Low Potential", "Moderate Potential", "High Potential"]
RANDOM_STATE = 42


def set_seed(seed=RANDOM_STATE):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_preprocessor(include_tags=True):
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    # sparse_threshold=0 guarantees a dense matrix for the PyTorch network.
    transformers = [
        ("numeric", numeric, ["model_age_days", "days_since_update"]),
        ("categorical", categorical, ["author", "pipeline_tag", "library_name"]),
    ]
    if include_tags:
        transformers.append(("tags", TfidfVectorizer(max_features=300, ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b"), "tags_text"))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)


def _metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p), "recall_macro": float(r), "f1_macro": float(f),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    }


def _tensor(x):
    # Handles both dense arrays and sparse matrices defensively.
    if hasattr(x, "toarray"):
        x = x.toarray()
    return torch.as_tensor(np.asarray(x, dtype=np.float32), dtype=torch.float32, device=device)


def _train_once(X_train, y_train, X_val, y_val, hidden_1=128, hidden_2=64, dropout=0.25,
                lr=0.001, epochs=50, batch_size=64, patience=8, seed=RANDOM_STATE):
    set_seed(seed)
    model = PopularityClassifier(X_train.shape[1], int(hidden_1), int(hidden_2), float(dropout)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr))
    criterion = torch.nn.CrossEntropyLoss()
    best_loss, best_state, wait = float("inf"), None, 0
    val_x = _tensor(X_val)
    val_y1 = torch.as_tensor(y_val[:, 0], dtype=torch.long, device=device)
    val_y2 = torch.as_tensor(y_val[:, 1], dtype=torch.long, device=device)

    loader = DataLoader(PopularityDataset(X_train, y_train),
                        batch_size=int(batch_size), shuffle=True)

    for epoch in range(int(epochs)):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            y1, y2 = yb[:, 0], yb[:, 1]
            optimizer.zero_grad(set_to_none=True)
            out1, out2 = model(xb)
            loss = criterion(out1, y1) + criterion(out2, y2)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)

        model.eval()
        with torch.no_grad():
            out1, out2 = model(val_x)
            val_loss = (criterion(out1, val_y1) + criterion(out2, val_y2)).item()
        mlflow.log_metrics({"train_loss": total / len(loader.dataset),
                            "epoch_val_loss": val_loss}, step=epoch + 1)
        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= int(patience):
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, float(best_loss)


def prepare_data(df):
    """Split raw rows FIRST; learn label boundaries and preprocessing on train only."""
    if len(df) < 30:
        raise ValueError("Collect at least 30 models before training; more data is recommended.")
    raw = df.reset_index(drop=True).copy()
    features = get_feature_frame(raw)
    log_downloads, log_likes, potential_score = popularity_signals(raw)
    indices = np.arange(len(raw))
    train_idx, test_idx = train_test_split(indices, test_size=0.20, random_state=RANDOM_STATE)
    train_idx, val_idx = train_test_split(train_idx, test_size=0.20, random_state=RANDOM_STATE)

    # Preserve equal weighting of download and like percentiles, but calculate
    # every percentile against the training partition to avoid test-set leakage.
    download_percentiles = percentile_against_training(log_downloads, log_downloads.iloc[train_idx])
    like_percentiles = percentile_against_training(log_likes, log_likes.iloc[train_idx])
    current_score = pd.Series((download_percentiles + like_percentiles) / 2.0)
    current_bounds = fit_class_boundaries(current_score.iloc[train_idx])
    potential_bounds = fit_class_boundaries(potential_score.iloc[train_idx])
    y_all = np.column_stack([
        apply_class_boundaries(current_score, current_bounds),
        apply_class_boundaries(potential_score, potential_bounds)
    ])

    X_train, X_val, X_test = features.iloc[train_idx], features.iloc[val_idx], features.iloc[test_idx]
    y_train, y_val, y_test = y_all[train_idx], y_all[val_idx], y_all[test_idx]

    # An all-empty training tag column has no TF-IDF vocabulary; omit that branch safely.
    include_tags = X_train["tags_text"].fillna("").astype(str).str.strip().ne("").any()
    prep = make_preprocessor(include_tags=bool(include_tags))
    X_train_t = prep.fit_transform(X_train)
    X_val_t = prep.transform(X_val)
    X_test_t = prep.transform(X_test)
    # Keep matrices dense and float32 for consistent CPU/GPU tensor handling.
    X_train_t = np.asarray(X_train_t, dtype=np.float32)
    X_val_t = np.asarray(X_val_t, dtype=np.float32)
    X_test_t = np.asarray(X_test_t, dtype=np.float32)
    return prep, X_train_t, X_val_t, X_test_t, y_train, y_val, y_test, {
        "current_boundaries": current_bounds.tolist(),
        "potential_boundaries": potential_bounds.tolist(),
        "split_sizes": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)}
    }


def fix_moved_mlflow_paths(tracking_db):
    """MLflow stores full folder paths. If the project was moved or copied to another
    computer, point the saved paths to the current folder, otherwise new runs would be
    written into the old one."""
    if not tracking_db.exists():
        return
    new_root = ROOT.as_uri()
    connection = sqlite3.connect(tracking_db)
    try:
        for table, column in [("experiments", "artifact_location"), ("runs", "artifact_uri"),
                              ("logged_models", "artifact_location")]:
            rows = connection.execute(f"SELECT rowid, {column} FROM {table}").fetchall()
            for rowid, path in rows:
                if path and "/mlruns/" in path:
                    new_path = f"{new_root}/mlruns/{path.rsplit('/mlruns/', 1)[1]}"
                    if new_path != path:
                        connection.execute(f"UPDATE {table} SET {column} = ? WHERE rowid = ?", (new_path, rowid))
        connection.commit()
    except sqlite3.Error:
        connection.rollback()       # an older or newer database layout: leave it as it is
    finally:
        connection.close()


def configure_mlflow():
    tracking_db = (ROOT / "mlflow.db").resolve()
    fix_moved_mlflow_paths(tracking_db)
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.as_posix()}")
    mlflow.set_experiment("Hugging Face Popularity Classification")


def _load_best_params():
    path = ARTIFACTS / "best_params.json"
    if not path.exists():
        raise FileNotFoundError("Run Optuna optimization first. No best_params.json was found.")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    params = data.get("best_params", data)
    allowed = {"hidden_1", "hidden_2", "dropout", "lr", "epochs", "batch_size"}
    return {k: v for k, v in params.items() if k in allowed}


def optimize_model(df, n_trials=10):
    """Run temporary trial models, select hyperparameters by validation loss only."""
    if not 1 <= int(n_trials) <= 10:
        raise ValueError("Use between 1 and 10 Optuna trials.")
    prep, Xtr, Xv, _Xte, ytr, yv, _yte, split_info = prepare_data(df)

    def objective(trial):
        params = {
            "hidden_1": trial.suggest_categorical("hidden_1", [64, 128, 256]),
            "hidden_2": trial.suggest_categorical("hidden_2", [32, 64, 128]),
            "dropout": trial.suggest_float("dropout", 0.1, 0.5),
            "lr": trial.suggest_float("lr", 1e-5, 5e-3, log=True),
            "epochs": 50,
            "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64, 128]),
            "patience": 8
        }
        with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
            mlflow.log_params(params)
            _model, val_loss = _train_once(Xtr, ytr, Xv, yv, **params)
            mlflow.log_metric("val_loss", val_loss)
        return val_loss

    configure_mlflow()
    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    with mlflow.start_run(run_name="Optuna Hyperparameter Search"):
        mlflow.log_params({"optuna_trials": int(n_trials), "device": str(device), **split_info["split_sizes"]})
        study.optimize(objective, n_trials=int(n_trials))
        best_params = dict(study.best_params)
        best_params.update({"epochs": 50, "patience": 8})
        result = {
            "best_params": best_params,
            "best_validation_loss": float(study.best_value),
            "trials_completed": len(study.trials),
            "trials": [{"trial": t.number, **t.params, "val_loss": t.value} for t in study.trials],
            "note": "Optuna trials are temporary training runs. Run final training to create the saved prediction model."
        }
        for key, value in study.best_params.items():
            mlflow.log_param(f"best_{key}", value)
        mlflow.log_metric("best_validation_loss", float(study.best_value))
        with (ARTIFACTS / "best_params.json").open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        mlflow.log_artifact(str(ARTIFACTS / "best_params.json"))
    return result


def train_model(df, params=None):
    """Train a fresh final model; by default, consume Optuna's saved best parameters."""
    if params is None:
        params = _load_best_params()
    else:
        params = dict(params)
    params.setdefault("patience", 8)
    params.setdefault("epochs", 50)
    params.setdefault("batch_size", 64)
    params.setdefault("hidden_1", 128)
    params.setdefault("hidden_2", 64)
    params.setdefault("dropout", 0.25)
    params.setdefault("lr", 0.001)

    configure_mlflow()
    prep, Xtr, Xv, Xte, ytr, yv, yte, split_info = prepare_data(df)
    with mlflow.start_run(run_name="Final Optimized PyTorch Classifier"):
        mlflow.log_params({"device": str(device), "features": len(FEATURE_COLUMNS), **params})
        model, val_loss = _train_once(Xtr, ytr, Xv, yv, **params)
        model.eval()
        with torch.no_grad():
            out1, out2 = model(_tensor(Xte))
            predictions = np.column_stack([out1.argmax(1).cpu().numpy(), out2.argmax(1).cpu().numpy()])
        current = _metrics(yte[:, 0], predictions[:, 0])
        potential = _metrics(yte[:, 1], predictions[:, 1])

        # Majority-class baselines make the neural-network scores interpretable.
        current_majority = int(np.bincount(ytr[:, 0], minlength=3).argmax())
        potential_majority = int(np.bincount(ytr[:, 1], minlength=3).argmax())
        current_baseline = _metrics(yte[:, 0], np.full(len(yte), current_majority))
        potential_baseline = _metrics(yte[:, 1], np.full(len(yte), potential_majority))

        metrics = {
            "current_popularity": current,
            "future_potential_proxy": potential,
            "baselines": {"current_popularity": current_baseline, "future_potential_proxy": potential_baseline},
            "device": str(device), "validation_loss": val_loss,
            "best_params": params, "split_sizes": split_info["split_sizes"],
            "label_boundaries": {"current_popularity": split_info["current_boundaries"],
                                 "future_potential_proxy": split_info["potential_boundaries"]},
            "evaluation_note": "Test set was held out from Optuna tuning and final gradient updates. Labels use training-only class boundaries."
        }

        ARTIFACTS.mkdir(exist_ok=True)
        joblib.dump(prep, ARTIFACTS / "preprocessor.joblib")
        torch.save({
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "input_dim": int(Xtr.shape[1]), "params": params,
            "class_names": CLASS_NAMES, "potential_names": POTENTIAL_NAMES
        }, ARTIFACTS / "popularity_classifier.pt")
        with (ARTIFACTS / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        mlflow.log_metrics({
            "validation_loss": val_loss,
            "current_accuracy": current["accuracy"], "current_f1_macro": current["f1_macro"],
            "current_baseline_accuracy": current_baseline["accuracy"],
            "potential_accuracy": potential["accuracy"], "potential_f1_macro": potential["f1_macro"],
            "potential_baseline_accuracy": potential_baseline["accuracy"]
        })
        mlflow.log_artifact(str(ARTIFACTS / "metrics.json"))
        mlflow.log_artifact(str(ARTIFACTS / "preprocessor.joblib"))
        # Log the trained PyTorch model using traditional serialization.
        mlflow.pytorch.log_model(
            pytorch_model=model.cpu(),
            name="model",
            serialization_format="pickle"
        )
    return metrics


def optimize_and_train(df, n_trials=10):
    """The recommended end-to-end order: optimize first, then train final model."""
    optimization = optimize_model(df, n_trials=n_trials)
    final_metrics = train_model(df, params=optimization["best_params"])
    return {"optimization": optimization, "final_training": final_metrics}


def class_distribution(df):
    """How many TRAINING models fall in each class, for both labels.
    Reuses prepare_data, so the split and the class boundaries are exactly the ones used for training."""
    _, _, _, _, ytr, _, _, _ = prepare_data(df)
    result = {}
    for name, column, names in [("current", 0, CLASS_NAMES), ("potential", 1, POTENTIAL_NAMES)]:
        counts = np.bincount(ytr[:, column], minlength=3)
        result[name] = pd.DataFrame({"Class": names, "Models": counts,
                                     "Share": counts / counts.sum()})
    return result


def predict_dataframe(df):
    prep_path = ARTIFACTS / "preprocessor.joblib"
    model_path = ARTIFACTS / "popularity_classifier.pt"
    if not prep_path.exists() or not model_path.exists():
        raise FileNotFoundError("Run Optuna optimization and final training before generating predictions.")
    prep = joblib.load(prep_path)
    X = prep.transform(get_feature_frame(df))
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    params = checkpoint["params"]
    model = PopularityClassifier(
        input_dim=checkpoint["input_dim"], hidden_1=params["hidden_1"],
        hidden_2=params["hidden_2"], dropout=params["dropout"]
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        out1, out2 = model(_tensor(X))
        p1 = torch.softmax(out1, dim=1).cpu().numpy()
        p2 = torch.softmax(out2, dim=1).cpu().numpy()
    result = df[["model_id"]].copy()
    result["current_prediction"] = [CLASS_NAMES[i] for i in p1.argmax(1)]
    result["current_confidence"] = p1.max(1)
    result["potential_prediction"] = [POTENTIAL_NAMES[i] for i in p2.argmax(1)]
    result["potential_confidence"] = p2.max(1)
    return result
