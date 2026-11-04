"""
Train/test split of the preprocessed DOCA articles, with folds of the train set for cross-validation
"""

from __future__ import annotations

import hashlib

import pandas as pd

from src.data_loading import PREPROCESSED_DIR, load_doca
from src.doca.preprocessing.doca_preprocessing_helper import add_normalized_where, split_date


def article_groups(df: pd.DataFrame) -> pd.Series:
    """Group id of each row: the rows of one article, and articles with an event on the same date and city, share it."""

    # Same date and city is often the same event in two articles (index 101/682, Mills College).
    # groupby skips rows with a missing part: they link nothing.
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


def load_doca_split(n_folds: int = 5, test_pct: int = 15) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load doca_preprocessed.csv and split it into train, with a ``fold`` column (0 to n_folds - 1), and test.

    The part of an article only depends on the content of its group, so removing or adding articles never moves the others.
    Keep ``test_pct`` once experiments have started: changing it moves articles between train and test.
    """

    # Only empty cells are missing, as in load_doca.
    df = pd.read_csv(PREPROCESSED_DIR / "doca_preprocessed.csv", index_col="row", keep_default_na=False,
                     na_values=[""], dtype={"year": "Int64", "month": "Int64", "day": "Int64"})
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
