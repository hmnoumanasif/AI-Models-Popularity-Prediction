"""Collect public model metadata from the Hugging Face Hub."""
from datetime import datetime, timezone
from itertools import zip_longest
import os
import pandas as pd
from huggingface_hub import HfApi

NO_CONNECTION_MESSAGE = ("Could not download model data from the Hugging Face Hub. Check your internet "
                         "connection. If you use HF_TOKEN, check that it is correct in the .env file.")


def pick_exactly(by_downloads: list, by_likes: list, limit: int) -> list:
    """Take models from both rankings in turn, without repeats, until we have `limit` models."""
    picked = {}
    for pair in zip_longest(by_downloads, by_likes):
        for row in pair:
            if row is not None and len(picked) < limit:
                picked.setdefault(row["model_id"], row)
    return list(picked.values())


def _model_row(model):
    """The model details the app needs, as one dictionary."""
    return {
        "model_id": getattr(model, "id", None),
        "author": getattr(model, "author", None),
        "downloads_30d": getattr(model, "downloads", None),
        "likes": getattr(model, "likes", None),
        "created_at": getattr(model, "created_at", None),
        "last_modified": getattr(model, "last_modified", None),
        "pipeline_tag": getattr(model, "pipeline_tag", None),
        "library_name": getattr(model, "library_name", None),
        "tags": getattr(model, "tags", None),
        "private": getattr(model, "private", None),
        "gated": getattr(model, "gated", None),
    }


def collect_models(limit: int = 1000, token: str | None = None) -> pd.DataFrame:
    token = token or os.getenv("HF_TOKEN") or None      # an empty value means: no token
    endpoint = os.getenv("HF_ENDPOINT") or "https://huggingface.co"   # the API address, from .env
    api = HfApi(endpoint=endpoint, token=token)
    rankings = {"downloads": [], "likes": []}
    try:
        # list_models() is called without the obsolete/unsupported `direction` argument.
        for sort_by, rows in rankings.items():
            for model in api.list_models(sort=sort_by, limit=limit, full=True):
                if getattr(model, "id", None):
                    rows.append(_model_row(model))
    except Exception as error:
        # One plain message in the app instead of a long technical error.
        raise RuntimeError(NO_CONNECTION_MESSAGE) from error

    # The two lists overlap, so joining them gave a different number than the user asked for.
    df = pd.DataFrame(pick_exactly(rankings["downloads"], rankings["likes"], limit))
    if df.empty:
        raise RuntimeError("The Hugging Face API returned no models. Try a larger limit or check connectivity.")
    df["snapshot_at"] = datetime.now(timezone.utc).isoformat()
    return df
