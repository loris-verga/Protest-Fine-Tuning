"""
Train/test split of the preprocessed DOCA articles, with folds of the train set for cross-validation

- Test: 15 % of the articles
- Train: the other articles, cut into 5 folds (``fold`` column) to compare settings by cross-validation.
- Articles on the same event stay in the same part and fold (``article_groups``), so the model is never
  tested on an event it has seen in training.
- The part of an article is fixed by a hash of its content, not by a random draw: it is the same at every run,
  and adding or removing articles does not move the others.
"""

from __future__ import annotations

import hashlib

import pandas as pd

from src.data_loading import DATA_DIR, PREPROCESSED_DIR, load_doca
from src.doca.preprocessing.doca_preprocessing import add_normalized_where, split_date

# Saved by doca_training.ipynb, read by train.py and predict.py on the GPU machine.
SPLIT_PATH = DATA_DIR / "finetune" / "doca_split.csv"


def _read(path) -> pd.DataFrame:
    # Only empty cells are missing, as in load_doca.
    return pd.read_csv(path, index_col="row", keep_default_na=False, na_values=[""],
                       dtype={"year": "Int64", "month": "Int64", "day": "Int64"})


def article_groups(df: pd.DataFrame) -> pd.Series:
    """Group id of each row, so that a group is never split between train and test (or between folds).

    Two articles on the same event have the same answer : one in train would give
    the model the answer of the other in test. Rows share a group when they have:
    - the same text (one article coded as several events);
    - the same year, month, day and city (most likely the same event); a row with a missing part links nothing.
    Links chain (A and B same date and city, B and C same text), so groups are the connected rows.
    """

    key = [df[col] for col in ["year", "month", "day", "city"]]
    # Start from the first row of each article, then spread the smallest id along shared keys until nothing changes.
    group = pd.Series(df.index, index=df.index).groupby(df["texte"]).transform("min")
    while True:
        new = group.groupby(key).transform("min").fillna(group).astype(int)
        new = new.groupby(df["texte"]).transform("min")
        if new.equals(group):
            return group
        group = new


def _bucket(text: str) -> int:
    """Number in 0-9999 from a hash of the text: the same text always gets the same one."""

    return int(hashlib.md5(text.encode()).hexdigest(), 16) % 10_000


def generate_doca_split(n_folds: int = 5, test_pct: int = 15) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load doca_preprocessed_single_event.csv and split it into train, with a ``fold`` column (0 to n_folds - 1), and test.

    Articles are split by group (``article_groups``), not one by one: all the rows of a group go to the same part
    and the same fold, so no event is in both train and test.
    Each group gets a number in 0-9999 from a hash of its content: the last two digits pick the part
    (below ``test_pct``: test, so about test_pct % of the groups), the digits above pick the fold.
    The part of an article only depends on the content of its group, so removing or adding articles never moves the others.
    """

    df = _read(PREPROCESSED_DIR / "doca_preprocessed_single_event.csv")
    # Groups are built on all rows of provided_DOCA.csv, as given: they also link articles with several events,
    # which will join their part when we use them, and they do not depend on our preprocessing choices.
    raw = load_doca()
    groups = article_groups(add_normalized_where(split_date(raw)))
    # Each row as one string, all columns as given; a group is identified by the smallest one, so its rows stay together.
    text = raw.astype("string").fillna("").agg("|".join, axis=1)
    bucket = text.groupby(groups).transform("min").map(_bucket).reindex(df.index).astype(int)

    test = bucket % 100 < test_pct
    df["fold"] = bucket // 100 % n_folds
    return df[~test], df[test].drop(columns="fold")


def load_doca_split() -> pd.DataFrame:
    """The split saved by doca_training.ipynb (SPLIT_PATH): train and test articles in one dataframe,
    with ``split`` ("train" or "test") and ``fold`` (train only). Needs no raw data, unlike generate_doca_split."""

    return _read(SPLIT_PATH).astype({"fold": "Int64"})
