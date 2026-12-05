"""
Train/test split of the preprocessed CCC events, with folds of the train set

- Test: 15 % of the events
- Train: the other events, cut into 5 folds (``fold`` column) to compare settings by cross-validation.
- Whether an event goes to train or test only depends on its row in CCC.csv (we hash it). So the split is the same
  at every run, and changing our preprocessing does not move events between train and test.
"""

from __future__ import annotations

import hashlib

import pandas as pd

from src.data_loading import DATA_DIR, PREPROCESSED_DIR, load_ccc

# Saved by generate_ccc_split (run in ccc_data_preprocessing.ipynb), read on the GPU machine.
SPLIT_PATH = DATA_DIR / "finetune" / "ccc_split.csv"


def _read(path) -> pd.DataFrame:
    # Only empty cells are missing, as in load_ccc.
    return pd.read_csv(path, index_col="row", keep_default_na=False, na_values=[""],
                       dtype={"year": "Int64", "month": "Int64", "day": "Int64"})


def _bucket(text: str) -> int:
    """Number in 0-9999 from a hash of the text: the same text always gets the same one."""

    return int(hashlib.md5(text.encode()).hexdigest(), 16) % 10_000


def generate_ccc_split(n_folds: int = 5, test_pct: int = 15) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load ccc_preprocessed.csv and split it into train, with a ``fold`` column (0 to n_folds - 1), and test.
    Both are also saved to SPLIT_PATH, in one file with a ``split`` column.

    Each event gets a number in 0-9999 from a hash of its row in CCC.csv: the last two digits pick the part,
    the others the fold.
    """

    df = _read(PREPROCESSED_DIR / "ccc_preprocessed.csv")
    raw = load_ccc()
    # Each row as one string, all columns as given
    text = raw.astype("string").fillna("").agg("|".join, axis=1)
    bucket = text.map(_bucket).reindex(df.index).astype(int)

    is_test = bucket % 100 < test_pct
    df["fold"] = bucket // 100 % n_folds
    train, test = df[~is_test], df[is_test].drop(columns="fold")
    pd.concat([train.assign(split="train"), test.assign(split="test")]).astype({"fold": "Int64"}).to_csv(SPLIT_PATH)
    return train, test


def load_ccc_split() -> pd.DataFrame:
    """The split saved by generate_ccc_split (SPLIT_PATH): train and test events in one dataframe,
    with ``split`` ("train" or "test") and ``fold`` (train only)."""

    return _read(SPLIT_PATH).astype({"fold": "Int64"})
