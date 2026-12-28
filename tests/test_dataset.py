import numpy as np
import pandas as pd

from src.dataset import (
    get_feature_frame,
    popularity_signals,
    percentile_against_training,
    fit_class_boundaries,
    apply_class_boundaries,
)


def sample_frame(n=60):
    return pd.DataFrame({
        "model_id": [f"user/model-{i}" for i in range(n)],
        "downloads_30d": np.arange(n) * 10,
        "likes": np.arange(n) * 2,
        "model_age_days": np.arange(n) + 1,
        "days_since_update": [1] * n,
        "author": [f"author-{i % 4}" for i in range(n)],
        "pipeline_tag": ["text-generation"] * n,
        "library_name": ["transformers"] * n,
        "tags_text": ["text generation"] * n,
    })


def test_features_exclude_engagement_targets():
    frame = sample_frame()
    features = get_feature_frame(frame)
    assert "downloads_30d" not in features.columns
    assert "likes" not in features.columns
    assert features.shape[1] == 6


def test_class_boundaries_are_fitted_from_reference_training_values():
    frame = sample_frame()
    log_downloads, log_likes, potential = popularity_signals(frame)
    train = np.arange(45)
    d_pct = percentile_against_training(log_downloads, log_downloads.iloc[train])
    l_pct = percentile_against_training(log_likes, log_likes.iloc[train])
    current_score = (d_pct + l_pct) / 2
    current_bounds = fit_class_boundaries(pd.Series(current_score[train]))
    potential_bounds = fit_class_boundaries(potential.iloc[train])
    current_labels = apply_class_boundaries(pd.Series(current_score), current_bounds)
    potential_labels = apply_class_boundaries(potential, potential_bounds)
    assert set(current_labels[:45]) == {0, 1, 2}
    assert set(potential_labels[:45]).issubset({0, 1, 2})
    assert current_labels[45:].shape == (15,)
