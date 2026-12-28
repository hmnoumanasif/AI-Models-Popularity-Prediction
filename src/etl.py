"""ETL transformation and local persistence."""
from pathlib import Path
import ast
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

def transform_models(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["downloads_30d", "likes"]:
        out[col] = pd.to_numeric(out.get(col), errors="coerce").fillna(0).clip(lower=0)
    for col in ["created_at", "last_modified"]:
        out[col] = pd.to_datetime(out.get(col), errors="coerce", utc=True)
    now = pd.Timestamp.now(tz="UTC")
    out["model_age_days"] = (now - out["created_at"]).dt.total_seconds().div(86400).clip(lower=0)
    out["days_since_update"] = (now - out["last_modified"]).dt.total_seconds().div(86400).clip(lower=0)
    for col in ["author", "pipeline_tag", "library_name"]:
        out[col] = out.get(col, pd.Series(index=out.index, dtype="object")).fillna("unknown").astype(str)
    def tags_to_text(value):
        if isinstance(value, list):
            return " ".join(str(x) for x in value)
        if pd.isna(value):
            return ""
        if isinstance(value, str):
            try:
                parsed = ast.literal_eval(value)
                if isinstance(parsed, list):
                    return " ".join(str(x) for x in parsed)
            except Exception:
                pass
            return value
        return str(value)
    out["tags_text"] = out.get("tags", pd.Series(index=out.index, dtype="object")).apply(tags_to_text)
    out["model_id"] = out["model_id"].astype(str)
    out = out.drop_duplicates("model_id").reset_index(drop=True)
    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    return out

def save_etl(raw: pd.DataFrame, transformed: pd.DataFrame):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%d_%H%M%S")
    raw.to_json(RAW_DIR / f"models_{stamp}.json", orient="records", indent=2, date_format="iso")
    transformed.to_csv(PROCESSED_DIR / "models_latest.csv", index=False)
    return PROCESSED_DIR / "models_latest.csv"
