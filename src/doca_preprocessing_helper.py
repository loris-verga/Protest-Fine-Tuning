"""
Helper functions to preprocess the DOCA dataframe
"""

from __future__ import annotations

import pandas as pd


def split_date(df: pd.DataFrame, col: str = "date_evenement") -> pd.DataFrame:
    """Replace ``col`` ("YYYY-MM-DD", "YYYY-MM", "YYYY" or NA) by year, month, day."""

    # Closed sets of allowed values; missing parts stay NaN.
    MONTH_DTYPE = pd.CategoricalDtype(categories=range(1, 13))
    DAY_DTYPE = pd.CategoricalDtype(categories=range(1, 32))

    dates = df[col].dropna()
    bad = dates[~dates.str.fullmatch(r"\d{4}(-\d{2}){0,2}")]
    if not bad.empty:
        raise ValueError(f"{col}: unexpected date format {bad.unique().tolist()}")

    # Shorter dates give fewer parts; reindex fills the missing ones with NaN.
    parts = df[col].str.split("-", expand=True).reindex(columns=range(3))
    parts = parts.apply(pd.to_numeric).astype("Int64")

    out = pd.DataFrame({
        "year": parts[0],
        "month": parts[1].astype(MONTH_DTYPE),
        "day": parts[2].astype(DAY_DTYPE),
    })
    if out["month"].isna().gt(parts[1].isna()).any() or out["day"].isna().gt(parts[2].isna()).any():
        raise ValueError(f"{col}: month or day out of range")

    return pd.concat([out, df.drop(columns=col)], axis=1)


def single_event_articles(df: pd.DataFrame, text_col: str = "texte") -> pd.DataFrame:
    """Keep articles coded as exactly one event (one row per article text)."""

    # Identical rows are the same event coded twice.
    df = df.drop_duplicates()
    # keep=False flags every row whose text appears more than once.
    return df[~df.duplicated(text_col, keep=False)]
