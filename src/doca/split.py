"""
Train/test split of the preprocessed DOCA articles, with folds of the train set for cross-validation

- Test: 15 % of the articles
- Train: the other articles, cut into 5 folds (``fold`` column) to compare settings by cross-validation.
- Whether an article goes to train or test only depends on its row in provided_DOCA.csv (we hash it). So the split
  is the same at every run, and changing our preprocessing does not move articles between train and test.
"""

from __future__ import annotations

import hashlib

import pandas as pd

from src.data_loading import DATA_DIR, PREPROCESSED_DIR, load_doca

# Saved by generate_doca_split (run in doca_training.ipynb), read by train.py and predict.py on the GPU machine.
SPLIT_PATH = DATA_DIR / "finetune" / "doca_split.csv"


def _read(path) -> pd.DataFrame:
    # Only empty cells are missing, as in load_doca.
    return pd.read_csv(path, index_col="row", keep_default_na=False, na_values=[""],
                       dtype={"year": "Int64", "month": "Int64", "day": "Int64"})


def _bucket(text: str) -> int:
    """Number in 0-9999 from a hash of the text: the same text always gets the same one."""

    return int(hashlib.md5(text.encode()).hexdigest(), 16) % 10_000


def generate_doca_split(n_folds: int = 5, test_pct: int = 15) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load doca_preprocessed_single_event.csv and split it into train, with a ``fold`` column (0 to n_folds - 1), and test.
    Both are also saved to SPLIT_PATH, in one file with a ``split`` column, for the GPU machine.

    Each article gets a number in 0-9999 from a hash of its row in provided_DOCA.csv: the last two digits pick the part,
    the others the fold.
    """

    df = _read(PREPROCESSED_DIR / "doca_preprocessed_single_event.csv")
    raw = load_doca()
    # Each row as one string, all columns as given
    text = raw.astype("string").fillna("").agg("|".join, axis=1)
    bucket = text.map(_bucket).reindex(df.index).astype(int)

    is_test = bucket % 100 < test_pct
    df["fold"] = bucket // 100 % n_folds
    train, test = df[~is_test], df[is_test].drop(columns="fold")
    # The GPU machine cannot run this function (no raw data): it reads this file instead (load_doca_split).
    pd.concat([train.assign(split="train"), test.assign(split="test")]).astype({"fold": "Int64"}).to_csv(SPLIT_PATH)
    return train, test


def load_doca_split() -> pd.DataFrame:
    """The split saved by generate_doca_split (SPLIT_PATH): train and test articles in one dataframe,
    with ``split`` ("train" or "test") and ``fold`` (train only)."""

    return _read(SPLIT_PATH).astype({"fold": "Int64"})
