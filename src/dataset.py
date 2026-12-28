"""Build leakage-aware popularity targets and metadata-only input features."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

class PopularityDataset(Dataset):
    """One item = one model's features and its two class labels."""

    def __init__(self, X, y):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]

FEATURE_COLUMNS = ["model_age_days", "days_since_update", "author", "pipeline_tag", "library_name", "tags_text"]
CURRENT_LABEL = "current_popularity"
POTENTIAL_LABEL = "future_potential_proxy"


def get_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return only inference-time metadata; engagement values are never features."""
    frame = df.copy()
    for col in FEATURE_COLUMNS:
        if col not in frame:
            frame[col] = "" if col in {"author", "pipeline_tag", "library_name", "tags_text"} else np.nan
    return frame[FEATURE_COLUMNS].copy()


def popularity_signals(df: pd.DataFrame):
    """Return log engagement signals and age-adjusted potential score."""
    downloads = pd.to_numeric(df.get("downloads_30d", 0), errors="coerce")
    likes = pd.to_numeric(df.get("likes", 0), errors="coerce")
    downloads = pd.Series(downloads, index=df.index).fillna(0).clip(lower=0)
    likes = pd.Series(likes, index=df.index).fillna(0).clip(lower=0)
    age = pd.to_numeric(df.get("model_age_days", 30), errors="coerce")
    age = pd.Series(age, index=df.index).fillna(30).clip(lower=1)
    log_downloads = np.log1p(downloads).astype(float)
    log_likes = np.log1p(likes).astype(float)
    potential_score = (log_downloads + log_likes) / np.sqrt(age)
    return log_downloads, log_likes, potential_score.astype(float)


def percentile_against_training(values: pd.Series, training_values: pd.Series) -> np.ndarray:
    """Map values to empirical percentiles using only the training reference values."""
    reference = np.sort(np.asarray(training_values, dtype=float))
    current = np.asarray(values, dtype=float)
    left = np.searchsorted(reference, current, side="left")
    right = np.searchsorted(reference, current, side="right")
    # Mid-rank percentile handles ties more gracefully than right-sided ranks.
    return ((left + right) / (2.0 * len(reference))).astype(float)


def fit_class_boundaries(train_scores: pd.Series) -> np.ndarray:
    """Return training-only 1/3 and 2/3 quantile boundaries."""
    values = np.asarray(train_scores, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 3:
        raise ValueError("At least three valid training rows are required to build classes.")
    return np.quantile(values, [1 / 3, 2 / 3])


def apply_class_boundaries(scores: pd.Series, boundaries: np.ndarray) -> np.ndarray:
    """Assign classes using boundaries learned exclusively from training data."""
    return np.digitize(np.asarray(scores, dtype=float), boundaries, right=True).astype(np.int64)
