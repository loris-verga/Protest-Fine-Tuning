"""
Train/test split of the preprocessed DOCA articles and CCC events, with folds of the train set

- Test: 15 % of the rows
- Train: the other rows, cut into 5 folds (``fold`` column) to compare settings by cross-validation.
- Whether a row goes to train or test only depends on its row in the original file (we hash it). So the split is the
  same at every run, and changing our preprocessing does not move rows between train and test.
"""

import hashlib
from pathlib import Path

import pandas as pd

from src.data_loading import DATA_DIR, PREPROCESSED_DIR, load_ccc, load_doca

# Preprocessed file and loader of the original file (whose rows are hashed) of each dataset.
DATASETS = {
    "doca": ("doca_preprocessed_single_event.csv", load_doca),
    "ccc": ("ccc_preprocessed.csv", load_ccc),
}


def split_path(dataset: str) -> Path:
    """Saved by generate_split (run in the notebooks), read by train.py and predict.py on the GPU machine."""

    return DATA_DIR / "finetune" / f"{dataset}_split.csv"


def _read(path) -> pd.DataFrame:
    # Only empty cells are missing, as in load_doca and load_ccc.
    return pd.read_csv(path, index_col="row", keep_default_na=False, na_values=[""],
                       dtype={"year": "Int64", "month": "Int64", "day": "Int64", "fold": "Int64"})


def _bucket(text: str) -> int:
    """Number in 0-9999 from a hash of the text: the same text always gets the same one."""

    return int(hashlib.md5(text.encode()).hexdigest(), 16) % 10_000


def generate_split(dataset: str, n_folds: int = 5, test_pct: int = 15) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the preprocessed file of ``dataset`` ("doca" or "ccc") and split it into train, with a ``fold`` column
    (0 to n_folds - 1), and test. Both are also saved to split_path(dataset), in one file with a ``split`` column.

    Each row gets a number in 0-9999 from a hash of its row in the original file: the last two digits pick the part,
    the others the fold.
    """

    preprocessed, load_original = DATASETS[dataset]
    df = _read(PREPROCESSED_DIR / preprocessed)
    raw = load_original()
    # Each row as one string, all columns as given
    text = raw.astype("string").fillna("").agg("|".join, axis=1)
    bucket = text.map(_bucket).reindex(df.index).astype(int)

    is_test = bucket % 100 < test_pct
    df["fold"] = bucket // 100 % n_folds
    train, test = df[~is_test], df[is_test].drop(columns="fold")
    # The GPU machine cannot run this function (no raw data): it reads this file instead (load_split).
    out = pd.concat([train.assign(split="train"), test.assign(split="test")]).astype({"fold": "Int64"})
    out.to_csv(split_path(dataset))
    return train, test


def load_split(dataset: str) -> pd.DataFrame:
    """The split saved by generate_split: train and test rows of ``dataset`` in one dataframe,
    with ``split`` ("train" or "test") and ``fold`` (train only)."""

    return _read(split_path(dataset))
