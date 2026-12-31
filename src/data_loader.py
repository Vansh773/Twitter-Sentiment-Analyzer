"""
data_loader.py — Dataset loading, sampling, and train/val/test splitting.

Sentiment140 schema (no header row):
  col 0: target  (0 = negative, 4 = positive)
  col 1: id
  col 2: date
  col 3: flag
  col 4: user
  col 5: text
"""

import logging
import json
from pathlib import Path
from typing import Tuple, Optional

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    RAW_CSV, PROCESSED_CSV, SAMPLE_CSV, DATASET_COLS,
    LABEL_MAP, SAMPLE_SIZE, RANDOM_STATE, TEST_SIZE, VAL_SIZE,
    OUTPUTS_DIR,
)
from src.preprocessing import preprocess_series

log = logging.getLogger(__name__)


# ── Raw loader ────────────────────────────────────────────────────────────────

def load_raw(path: Path = RAW_CSV, sample: Optional[int] = SAMPLE_SIZE) -> pd.DataFrame:
    """
    Load the Sentiment140 CSV.

    Parameters
    ----------
    path   : path to the .csv file
    sample : number of rows to sample (None → full 1.6M dataset)

    Returns
    -------
    DataFrame with columns [target, id, date, flag, user, text]
    """
    if not path.exists():
        raise FileNotFoundError(
            f"\n[!] Dataset not found at: {path}\n"
            "    Download from: https://www.kaggle.com/datasets/kazanova/sentiment140\n"
            "    Extract and place 'training.1600000.processed.noemoticon.csv' in data/"
        )

    log.info(f"Loading raw CSV: {path}")
    df = pd.read_csv(
        path,
        encoding="latin-1",
        header=None,
        names=DATASET_COLS,
        dtype={"target": int, "text": str},
    )

    # Map target: 0 → 0 (negative), 4 → 1 (positive)
    # Cast to int first — CSV may read values as strings
    df["target"] = pd.to_numeric(df["target"], errors="coerce")
    df["label"] = df["target"].map(LABEL_MAP)
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)

    if sample:
        # Stratified sampling to maintain class balance
        df = df.groupby("label", group_keys=False).apply(
            lambda x: x.sample(min(len(x), sample // 2), random_state=RANDOM_STATE)
        ).reset_index(drop=True)
        log.info(f"Sampled {len(df):,} rows (stratified)")
    else:
        log.info(f"Loaded full dataset: {len(df):,} rows")

    return df


# ── Preprocessor ──────────────────────────────────────────────────────────────

def preprocess_and_cache(
    df: pd.DataFrame,
    force: bool = False,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """
    Run preprocessing pipeline and cache results.
    On subsequent runs, load from cache (skip reprocessing).

    Parameters
    ----------
    df     : raw DataFrame
    force  : if True, reprocess even if cache exists
    n_jobs : parallelism for preprocessing

    Returns
    -------
    DataFrame with 'clean_text' column added
    """
    if PROCESSED_CSV.exists() and not force:
        log.info(f"Loading cached processed data: {PROCESSED_CSV}")
        return pd.read_csv(PROCESSED_CSV)

    log.info("Running preprocessing pipeline…")
    df = df.copy()

    # Save label before parallel processing (Windows joblib can drop columns)
    # Defensive: re-derive label if missing (Windows CSV read edge case)
    if "label" not in df.columns:
        df["target"] = pd.to_numeric(df["target"], errors="coerce")
        df["label"] = df["target"].map(LABEL_MAP)
        df = df.dropna(subset=["label"])
        df["label"] = df["label"].astype(int)
    labels = df["label"].values
    raw_texts = df["text"].tolist()

    cleaned = preprocess_series(df["text"], n_jobs=1, verbose=True)
    df["clean_text"] = cleaned
    df["label"] = labels  # restore explicitly

    # Drop empty results
    df = df[df["clean_text"].str.strip().astype(bool)].reset_index(drop=True)

    PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
    df[["clean_text", "label", "text"]].to_csv(PROCESSED_CSV, index=False)
    log.info(f"Saved processed CSV → {PROCESSED_CSV}")

    return df

# ── Dataset stats ─────────────────────────────────────────────────────────────

def dataset_stats(df: pd.DataFrame) -> dict:
    """Compute and log dataset statistics."""
    stats = {
        "total_rows"        : len(df),
        "positive"          : int((df["label"] == 1).sum()),
        "negative"          : int((df["label"] == 0).sum()),
        "class_balance_pct" : round((df["label"] == 1).mean() * 100, 2),
        "avg_text_len"      : round(df["text"].str.len().mean(), 1),
        "avg_clean_len"     : round(df["clean_text"].str.len().mean(), 1) if "clean_text" in df else None,
        "empty_clean"       : int((df["clean_text"].str.strip() == "").sum()) if "clean_text" in df else None,
    }
    log.info("─── Dataset Statistics ───────────────────")
    for k, v in stats.items():
        log.info(f"  {k:<22}: {v}")
    log.info("──────────────────────────────────────────")
    return stats


# ── Splitter ──────────────────────────────────────────────────────────────────

def split_dataset(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    val_size:  float = VAL_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Stratified train / val / test split.

    Returns
    -------
    (train_df, val_df, test_df)
    """
    train_val, test = train_test_split(
        df, test_size=test_size, random_state=random_state,
        stratify=df["label"]
    )
    val_relative = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=val_relative, random_state=random_state,
        stratify=train_val["label"]
    )

    log.info(
        f"Split → Train: {len(train):,} | Val: {len(val):,} | Test: {len(test):,}"
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# ── Sample CSV (for dev/demo) ─────────────────────────────────────────────────

def make_sample_csv(df: pd.DataFrame, n: int = 5000) -> Path:
    """Save a tiny stratified sample for fast iteration."""
    sample = df.groupby("label", group_keys=False).apply(
        lambda x: x.sample(min(len(x), n // 2), random_state=RANDOM_STATE)
    ).reset_index(drop=True)
    SAMPLE_CSV.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(SAMPLE_CSV, index=False)
    log.info(f"Sample CSV saved → {SAMPLE_CSV}")
    return SAMPLE_CSV


# ── Save dataset statistics JSON ──────────────────────────────────────────────

def save_dataset_stats(stats: dict) -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUTS_DIR / "dataset_stats.json"
    with open(out, "w") as f:
        json.dump(stats, f, indent=2)
    log.info(f"Dataset stats saved → {out}")
